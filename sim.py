"""
sim.py - the MuJoCo Go2 simulator side: runs the walking policy, the test objects/people and the
simulated sensors, and talks to demo.py over UDP.

Run (from ~/go2_rl_gym, simulator environment):
    mjpython deploy/deploy_mujoco/sim.py --response-log ~/Documents/Robot/Datascript/logs/sim_response.csv
    python deploy/deploy_mujoco/sim.py check --terrain flat.xml --dir resources/robots/go2   # no robot
    python deploy/deploy_mujoco/sim.py demo                                                  # objects only

Original description of the simulator runner:

sim.py - the Go2 walking policy in MuJoCo, driven by commands
received over UDP (from the gesture program or `python command_link.py demo`)
instead of a gamepad / fixed forward command.

Put this file in go2_rl_gym/deploy/deploy_mujoco/ (it finds command_link.py in ~/Documents/Robot/Datascript) and run
from the go2_rl_gym folder:

    export PYTHONPATH=$PWD:$PYTHONPATH
    mjpython deploy/deploy_mujoco/sim.py

It is a trimmed copy of deploy_go2.py: the walking policy, observation and PD
control are unchanged; the joystick, video and plotting parts are removed.
The robot starts with ZERO command and only moves when commands arrive.
If the command messages stop for longer than 0.5 s the robot halts; after
--link-lie-after seconds (default 15) it lies down and stays down until the
gesture program reports a new STAND command.

TEST OBJECTS: crates, a wall and a walking person are added to the scene (sim.py; switch
off with --no-objects). A ring (--zone-radius, 1.5 m) and a strip (--obstacle-dist, 1.5 m) follow the
robot and turn red when a person / obstacle triggers safety rule G3 / G4; the flags are sent to the
gesture program on UDP port 5006.

POSTURE (experimental): when the gesture program sends posture "lying" the Go2
is lowered to the ground with a smooth joint-angle transition (3 s) and the
walking policy is paused; "standing" raises it again and hands control back to
the policy. The lying pose is approximate. Use --no-posture to switch this off.

"""
#
# sim.py - the Go2 walking policy in MuJoCo, driven by commands
# received over UDP (from the gesture program or `python command_link.py demo`)
# instead of a gamepad / fixed forward command.
#
# Put this file in go2_rl_gym/deploy/deploy_mujoco/ (it finds command_link.py in ~/Documents/Robot/Datascript) and run
# from the go2_rl_gym folder:
#
#     export PYTHONPATH=$PWD:$PYTHONPATH
#     mjpython deploy/deploy_mujoco/sim.py
#
# It is a trimmed copy of deploy_go2.py: the walking policy, observation and PD
# control are unchanged; the joystick, video and plotting parts are removed.
# The robot starts with ZERO command and only moves when commands arrive.
# If the command messages stop for longer than 0.5 s the robot halts; after
# --link-lie-after seconds (default 15) it lies down and stays down until the
# gesture program reports a new STAND command.
#
# TEST OBJECTS: crates, a wall and a walking person are added to the scene (sim.py; switch
# off with --no-objects). A ring (--zone-radius, 1.5 m) and a strip (--obstacle-dist, 1.5 m) follow the
# robot and turn red when a person / obstacle triggers safety rule G3 / G4; the flags are sent to the
# gesture program on UDP port 5006.
#
# POSTURE (experimental): when the gesture program sends posture "lying" the Go2
# is lowered to the ground with a smooth joint-angle transition (3 s) and the
# walking policy is paused; "standing" raises it again and hands control back to
# the policy. The lying pose is approximate. Use --no-posture to switch this off.
#

import sys
from pathlib import Path
import os
PATH_PARENT = Path(__file__).parent
sys.path.append(str(PATH_PARENT))
# command_link.py lives with the gesture program; find it there (or set GESTURE_DIR)
for _p in (os.environ.get("GESTURE_DIR", ""), os.path.expanduser("~/Documents/Robot/Datascript")):
    if _p and (Path(_p) / "command_link.py").exists():
        sys.path.insert(0, _p)
        break
from command_link import (CommandReceiver, LinkWatchdog, ResponseTracker, SensorSender, ramp,
                          HOST, PORT, SENSOR_PORT)

import csv
import time
import numpy as np
from argparse import ArgumentParser



import math
import numpy as np


####################################################################################################
# TEST OBJECTS AND PEOPLE
####################################################################################################

#
# sim.py - test objects and people for the MuJoCo Go2 simulation, and the
# "sensing" that turns them into the safety flags (rules G3 and G4) by itself.
#
# What it adds to the scene (nothing in your Go2 files is edited; a small scene file that
# INCLUDES your terrain file is written next to it):
#     crate_a, crate_b   orange boxes (solid)
#     wall               a long thin box (solid)
#     person_1           a person made of capsules; patrols across the robot's lane
#     zone_ring          flat disc of radius --zone-radius (1.5 m) that follows the robot:
#                        green normally, RED when a person is inside it       (rule G3)
#     path_corridor      flat strip in front of the robot, --obstacle-dist long (1.5 m):
#                        blue normally, RED when an obstacle is in it         (rule G4)
# People are not solid (they cannot knock the robot over); crates and the wall are.
#
# Sensing (simulated geometry, not a real sensor):
#     person_in_zone    nearest person closer than zone_radius (leaves at +0.1 m: no flicker)
#     obstacle_in_path  any part of a crate / the wall inside the corridor ahead of the robot
#                       (ahead 0..obstacle_dist m, +-0.4 m sideways)
# The flags are sent to the gesture program (UDP, port 5006) which feeds them to the same
# safety rules as the keyboard flags.
#
# Scenes the gesture program can request (used by the evidence protocol):
#     world            default: objects at fixed places in the world, the person patrols
#     park             everything far away (10 m) and following the robot - nothing triggers
#     person_near      a person 1.0 m from the robot, front-left (inside the zone)
#     obstacle_ahead   a crate 1.0 m straight ahead of the robot (inside the corridor)
#
# Check your setup (no robot needed):
#     python sim.py check --terrain flat.xml --dir <go2_rl_gym>/resources/robots/go2
#

import math
import sys
from pathlib import Path

import numpy as np

ZONE_RADIUS = 1.5
OBSTACLE_DIST = 1.5
PATH_HALF_WIDTH = 0.40
HYSTERESIS = 0.10

# default layout: the robot starts at the origin facing +x
# the operator stands away from the patrolling person's lane (x = 2), so walking up to them does not also bring
# the robot into the patrol (rule G3); at the start the robot has to turn left to see them
DEFAULTS = {"crate_a": (3.0, 0.0), "crate_b": (-2.5, 1.8), "wall": (6.5, 0.0), "person_1": (2.0, 3.2), "operator": (-0.5, 3.2)}
OPERATOR_FOV = math.radians(70.0)     # the robot "sees" the operator within +-70 degrees of its heading
OPERATOR_RANGE = 20.0     # the simulated "camera" sees the operator this far (a real camera: about 3-4 m)
PATROL = [(2.0, 3.2), (2.0, -3.2)]
PATROL_SPEED = 0.5
PARK_OFFSETS = {"crate_a": (8.0, -8.0), "crate_b": (-8.0, -8.0), "wall": (-9.0, 8.0), "person_1": (8.0, 8.0), "operator": (-8.0, 8.0)}
SCENES = ("world", "park", "person_near", "obstacle_ahead")


# ------------------------------------------------------------------ geometry
def yaw_from_quat(q):
    w, x, y, z = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw):
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def nearest_distance(robot_xy, points_xy):
    """Distance from the robot to the nearest of the points (None if there are none)."""
    if not points_xy:
        return None
    return min(math.hypot(px - robot_xy[0], py - robot_xy[1]) for px, py in points_xy)


def box_points(cx, cy, yaw, hx, hy, step=0.1):
    """Grid of points covering a box (centre, yaw, half sizes) in world coordinates."""
    xs = np.linspace(-hx, hx, max(2, int(2 * hx / step) + 1))
    ys = np.linspace(-hy, hy, max(2, int(2 * hy / step) + 1))
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * x - s * y, cy + s * x + c * y) for x in xs for y in ys]


def obstacle_ahead(robot_xy, robot_yaw, obstacles, lookahead=OBSTACLE_DIST, half_width=PATH_HALF_WIDTH):
    """obstacles = [(cx, cy, yaw, hx, hy), ...]. Returns the distance ahead (m) of the nearest
    part of an obstacle inside the corridor, or None if the corridor is clear."""
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    best = None
    for (cx, cy, yaw, hx, hy) in obstacles:
        for px, py in box_points(cx, cy, yaw, hx, hy):
            dx, dy = px - robot_xy[0], py - robot_xy[1]
            ahead = dx * c + dy * s
            lateral = -dx * s + dy * c
            if 0.0 < ahead <= lookahead and abs(lateral) <= half_width:
                best = ahead if best is None else min(best, ahead)
    return best


SCAN_ANGLES = tuple(math.radians(a) for a in range(-90, 91, 15))   # simulated range sensor, left = positive
SCAN_RANGE = 3.0
ROBOT_RADIUS = 0.30            # obstacles are grown by this much, so a free ray means the BODY fits through


def ray_box(ox, oy, dx, dy, cx, cy, yaw, hx, hy):
    """Distance along the ray (unit direction dx, dy) from (ox, oy) to a rotated box, or None."""
    c, s_ = math.cos(yaw), math.sin(yaw)
    px, py = ox - cx, oy - cy
    lx, ly = px * c + py * s_, -px * s_ + py * c        # ray origin in the box frame
    ldx, ldy = dx * c + dy * s_, -dx * s_ + dy * c
    tmin, tmax = -math.inf, math.inf
    for o, d, h in ((lx, ldx, hx), (ly, ldy, hy)):
        if abs(d) < 1e-12:
            if abs(o) > h:
                return None
            continue
        t1, t2 = (-h - o) / d, (h - o) / d
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmax < max(tmin, 0.0):
        return None
    return max(tmin, 0.0)


def scan_free(robot_xy, robot_yaw, obstacles, angles=SCAN_ANGLES, max_range=SCAN_RANGE, inflate=ROBOT_RADIUS):
    """Simulated range sensor: [(angle, free distance m), ...] relative to the robot heading (left = +).
    obstacles = [(cx, cy, yaw, hx, hy), ...]. The free distance is how far the robot's body can go that way."""
    out = []
    for a in angles:
        dx, dy = math.cos(robot_yaw + a), math.sin(robot_yaw + a)
        best = max_range
        for (cx, cy, yaw, hx, hy) in obstacles:
            t = ray_box(robot_xy[0], robot_xy[1], dx, dy, cx, cy, yaw, hx + inflate, hy + inflate)
            if t is not None and t < best:
                best = t
        out.append((round(a, 3), round(best, 3)))
    return out


# ------------------------------------------------------------------ scene file
def _person_xml(name, x, y, rgba_shirt="0.2 0.45 0.85 1"):
    return f"""
    <body name="{name}" mocap="true" pos="{x} {y} 0">
      <geom name="{name}_legL" type="capsule" fromto="0 -0.10 0.08 0 -0.10 0.85" size="0.075" rgba="0.15 0.15 0.25 1" contype="0" conaffinity="0"/>
      <geom name="{name}_legR" type="capsule" fromto="0 0.10 0.08 0 0.10 0.85" size="0.075" rgba="0.15 0.15 0.25 1" contype="0" conaffinity="0"/>
      <geom name="{name}_torso" type="capsule" fromto="0 0 0.92 0 0 1.38" size="0.17" rgba="{rgba_shirt}" contype="0" conaffinity="0"/>
      <geom name="{name}_armL" type="capsule" fromto="0 -0.22 1.36 0 -0.27 0.95" size="0.05" rgba="{rgba_shirt}" contype="0" conaffinity="0"/>
      <geom name="{name}_armR" type="capsule" fromto="0 0.22 1.36 0 0.27 0.95" size="0.05" rgba="{rgba_shirt}" contype="0" conaffinity="0"/>
      <geom name="{name}_head" type="sphere" pos="0 0 1.58" size="0.115" rgba="0.95 0.8 0.65 1" contype="0" conaffinity="0"/>
    </body>"""


def scene_xml(terrain_file, zone_radius=ZONE_RADIUS, lookahead=OBSTACLE_DIST, half_width=PATH_HALF_WIDTH):
    d = DEFAULTS
    return f"""<mujoco model="go2_gesture_scene">
  <include file="{terrain_file}"/>
  <worldbody>
    <body name="crate_a" mocap="true" pos="{d['crate_a'][0]} {d['crate_a'][1]} 0.2">
      <geom name="crate_a_geom" type="box" size="0.2 0.2 0.2" rgba="0.92 0.5 0.1 1"/>
    </body>
    <body name="crate_b" mocap="true" pos="{d['crate_b'][0]} {d['crate_b'][1]} 0.2">
      <geom name="crate_b_geom" type="box" size="0.2 0.2 0.2" rgba="0.85 0.35 0.1 1"/>
    </body>
    <body name="wall" mocap="true" pos="{d['wall'][0]} {d['wall'][1]} 0.3">
      <geom name="wall_geom" type="box" size="0.08 2.0 0.3" rgba="0.55 0.55 0.6 1"/>
    </body>{_person_xml("person_1", *d['person_1'])}{_person_xml("operator", *d['operator'], rgba_shirt="0.15 0.7 0.3 1")}
    <body name="zone_ring" mocap="true" pos="0 0 0.006">
      <geom name="zone_ring_geom" type="cylinder" size="{zone_radius} 0.004" rgba="0.1 0.8 0.2 0.22" contype="0" conaffinity="0"/>
    </body>
    <body name="path_corridor" mocap="true" pos="{lookahead / 2} 0 0.01">
      <geom name="path_corridor_geom" type="box" size="{lookahead / 2} {half_width} 0.004" rgba="0.2 0.6 0.9 0.22" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def build_scene_file(terrain_path, zone_radius=ZONE_RADIUS, lookahead=OBSTACLE_DIST, half_width=PATH_HALF_WIDTH):
    """Write the scene file next to the terrain file and return its path."""
    terrain_path = Path(terrain_path)
    out = terrain_path.parent / "gesture_scene.xml"
    out.write_text(scene_xml(terrain_path.name, zone_radius, lookahead, half_width))
    return out


# ------------------------------------------------------------------ the world
class SceneWorld:
    """Moves the objects, draws the zone and the corridor, and senses the two hazards."""

    def __init__(self, m, zone_radius=ZONE_RADIUS, lookahead=OBSTACLE_DIST, half_width=PATH_HALF_WIDTH,
                 patrol=True, operator_range=OPERATOR_RANGE):
        import mujoco
        self.operator_range = operator_range
        self.mj, self.m = mujoco, m
        self.zone_radius, self.lookahead, self.half_width = zone_radius, lookahead, half_width
        self.patrol_on = patrol
        self.bid, self.mid = {}, {}
        for name in ("crate_a", "crate_b", "wall", "person_1", "operator", "zone_ring", "path_corridor"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if b < 0:
                raise RuntimeError(f"body {name!r} not found - is the gesture scene file loaded?")
            self.bid[name] = b
            self.mid[name] = int(m.body_mocapid[b])
        self.gid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n + "_geom")
                    for n in ("zone_ring", "path_corridor", "crate_a", "crate_b", "wall")}
        self.half = {n: (float(m.geom_size[self.gid[n]][0]), float(m.geom_size[self.gid[n]][1]))
                     for n in ("crate_a", "crate_b", "wall")}
        self.scene = None
        self.seg = 1
        self.last_t = None
        self.in_zone = False
        self.flags = {"person_in_zone": False, "person_dist": -1.0, "obstacle_in_path": False, "obstacle_dist": -1.0,
                      "operator_visible": False, "operator_bearing": 0.0, "operator_dist": -1.0}

    # ---- small helpers
    def _set(self, d, name, x, y, yaw=0.0, z=None):
        i = self.mid[name]
        d.mocap_pos[i][0], d.mocap_pos[i][1] = x, y
        if z is not None:
            d.mocap_pos[i][2] = z
        d.mocap_quat[i][:] = quat_from_yaw(yaw)

    def _pos(self, d, name):
        return float(d.mocap_pos[self.mid[name]][0]), float(d.mocap_pos[self.mid[name]][1])

    def _park(self, d, rxy):
        for name, (ox, oy) in PARK_OFFSETS.items():
            self._set(d, name, rxy[0] + ox, rxy[1] + oy)

    def _reset_world(self, d):
        for name, (x, y) in DEFAULTS.items():
            self._set(d, name, x, y)
        self.seg = 1
        self.last_t = None

    def _apply(self, d, scene, rxy, yaw):
        if scene == "park":
            self._park(d, rxy)
        elif scene == "person_near":
            self._park(d, rxy)
            a = yaw + 0.7
            px, py = rxy[0] + math.cos(a), rxy[1] + math.sin(a)
            self._set(d, "person_1", px, py, math.atan2(rxy[1] - py, rxy[0] - px))
        elif scene == "obstacle_ahead":
            self._park(d, rxy)
            self._set(d, "crate_a", rxy[0] + math.cos(yaw), rxy[1] + math.sin(yaw), yaw)
        else:
            self._reset_world(d)

    def _patrol(self, d):
        t = float(d.time)
        dt = 0.0 if self.last_t is None else min(0.1, max(0.0, t - self.last_t))
        self.last_t = t
        if not self.patrol_on or dt <= 0.0:
            return
        i = self.mid["person_1"]
        px, py = float(d.mocap_pos[i][0]), float(d.mocap_pos[i][1])
        tx, ty = PATROL[self.seg]
        dist = math.hypot(tx - px, ty - py)
        step = PATROL_SPEED * dt
        if dist <= step:
            px, py = tx, ty
            self.seg = 1 - self.seg
        else:
            px, py = px + (tx - px) / dist * step, py + (ty - py) / dist * step
        self._set(d, "person_1", px, py, math.atan2(ty - py, tx - px))

    # ---- called once per control step
    def update(self, d, scene="world"):
        scene = scene if scene in SCENES else "world"
        rxy = (float(d.qpos[0]), float(d.qpos[1]))
        yaw = yaw_from_quat(d.qpos[3:7])
        if scene != self.scene:
            self._apply(d, scene, rxy, yaw)
            self.scene = scene
        if scene == "park":
            self._park(d, rxy)
        elif scene == "world":
            self._patrol(d)
        # person in the protective zone (with a little hysteresis)
        pd = nearest_distance(rxy, [self._pos(d, "person_1")])
        limit = self.zone_radius + (HYSTERESIS if self.in_zone else 0.0)
        self.in_zone = pd is not None and pd < limit
        # obstacle in the corridor ahead
        obstacles = []
        for n in ("crate_a", "crate_b", "wall"):
            i = self.mid[n]
            obstacles.append((float(d.mocap_pos[i][0]), float(d.mocap_pos[i][1]),
                              yaw_from_quat(d.mocap_quat[i]), *self.half[n]))
        od = obstacle_ahead(rxy, yaw, obstacles, self.lookahead, self.half_width)
        self.flags = {"person_in_zone": bool(self.in_zone), "person_dist": round(pd, 3) if pd is not None else -1.0,
                      "obstacle_in_path": od is not None, "obstacle_dist": round(od, 3) if od is not None else -1.0,
                      "scan": scan_free(rxy, yaw, obstacles)}
        # the operator (the person the COME gesture calls): bearing is positive to the left of the robot
        ox, oy = self._pos(d, "operator")
        dx, dy = ox - rxy[0], oy - rxy[1]
        od_m = math.hypot(dx, dy)
        bearing = (math.atan2(dy, dx) - yaw + math.pi) % (2 * math.pi) - math.pi
        seen = scene == "world" and od_m <= self.operator_range and abs(bearing) <= OPERATOR_FOV
        self.flags.update({"operator_visible": bool(seen), "operator_bearing": round(bearing, 3),
                           "operator_dist": round(od_m, 3)})
        # every person as a body the robot must not walk into (bearing / distance from the robot centre); the
        # robot's G3 / "person in the way" rules use it. Parked figures (other scenes) are far away anyway.
        people = []
        for pname in ("person_1", "operator"):
            px, py = self._pos(d, pname)
            ddx, ddy = px - rxy[0], py - rxy[1]
            people.append({"id": pname, "dist": round(math.hypot(ddx, ddy), 3),
                           "bearing": round((math.atan2(ddy, ddx) - yaw + math.pi) % (2 * math.pi) - math.pi, 3)})
        self.flags["people"] = people
        # draw the zone ring and the corridor, red when triggered
        self._set(d, "zone_ring", rxy[0], rxy[1], 0.0)
        cx, cy = rxy[0] + math.cos(yaw) * self.lookahead / 2, rxy[1] + math.sin(yaw) * self.lookahead / 2
        self._set(d, "path_corridor", cx, cy, yaw)
        self.m.geom_rgba[self.gid["zone_ring"]][:] = (0.9, 0.1, 0.1, 0.38) if self.in_zone else (0.1, 0.8, 0.2, 0.22)
        self.m.geom_rgba[self.gid["path_corridor"]][:] = ((0.9, 0.1, 0.1, 0.38) if od is not None
                                                          else (0.2, 0.6, 0.9, 0.22))
        return self.flags


# ------------------------------------------------------------------ self check
def _check(argv):
    import argparse
    import mujoco
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", default="flat.xml")
    ap.add_argument("--dir", default=".", help="folder that contains the terrain file")
    a = ap.parse_args(argv)
    terrain = Path(a.dir) / a.terrain
    scene = build_scene_file(terrain)
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    w = SceneWorld(m)
    for sc in SCENES:
        mujoco.mj_forward(m, d)
        print(f"{sc:15s} ->", w.update(d, sc))
    print("scene file OK:", scene)


def _demo(argv):
    """Look at the scene (robot not simulated): the person patrols, the zone ring follows the robot."""
    import argparse
    import time
    import mujoco
    import mujoco.viewer
    ap = argparse.ArgumentParser()
    ap.add_argument("--terrain", default="flat.xml")
    ap.add_argument("--dir", default=".")
    a = ap.parse_args(argv)
    scene = build_scene_file(Path(a.dir) / a.terrain)
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    w = SceneWorld(m)
    with mujoco.viewer.launch_passive(m, d) as v:
        t0 = time.time()
        while v.is_running():
            d.time = time.time() - t0
            mujoco.mj_forward(m, d)
            w.update(d, "world")
            v.sync()
            time.sleep(0.02)


def get_gravity_orientation(quaternion):
    qw, qx, qy, qz = quaternion[0], quaternion[1], quaternion[2], quaternion[3]
    g = np.zeros(3)
    g[0] = 2 * (-qz * qx + qw * qy)
    g[1] = -2 * (qz * qy + qw * qx)
    g[2] = 1 - 2 * (qw * qw + qz * qz)
    return g


def quat_rotate_inverse(q, v):
    q = np.array(q, np.float32)
    v = np.array(v, np.float32)
    q_w = q[0]
    q_vec = q[1:]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = np.cross(q_vec, v) * q_w * 2.0
    c = q_vec * np.dot(q_vec, v) * 2.0
    return a - b + c


def pd_control(target_q, q, kp, target_dq, dq, kd):
    return (target_q - q) * kp + (target_dq - dq) * kd


if __name__ == "__main__":
    import mujoco.viewer
    import mujoco
    import torch
    import yaml
    from utils import MujocoRenderUtils
    from legged_gym import LEGGED_GYM_ROOT_DIR
    if len(sys.argv) > 1 and sys.argv[1] in ("check", "demo"):
        _cmd, sys.argv = sys.argv[1], sys.argv[:1] + sys.argv[2:]
        (_check if _cmd == "check" else _demo)(sys.argv[1:])
        raise SystemExit(0)
    parser = ArgumentParser()
    parser.add_argument("--terrain", default="flat.xml",
                        help="file in resources/robots/go2/ (flat.xml, stairs.xml, ...)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--fast", action="store_true",
                        help="do not slow the simulation to real time")
    parser.add_argument("--no-posture", action="store_true",
                        help="ignore lie-down / stand-up requests")
    parser.add_argument("--link-lie-after", type=float, default=15.0,
                        help="lie down if no command message arrives for this many seconds "
                             "(0 = off; use a few minutes for a real deployment)")
    parser.add_argument("--no-objects", action="store_true",
                        help="plain terrain: no test objects, people or simulated sensors")
    parser.add_argument("--zone-radius", type=float, default=ZONE_RADIUS,
                        help="protective zone around the robot (m): a person inside it triggers rule G3")
    parser.add_argument("--obstacle-dist", type=float, default=OBSTACLE_DIST,
                        help="how far ahead (m) an obstacle counts as 'in the path' (rule G4)")
    parser.add_argument("--no-patrol", action="store_true", help="the person stands still")
    parser.add_argument("--operator-range", type=float, default=OPERATOR_RANGE,
                        help="how far (m) the robot can see the green operator figure (COME); a real camera "
                             "finds a face up to about 3-4 m")
    parser.add_argument("--sensor-port", type=int, default=SENSOR_PORT)
    parser.add_argument("--test-posture", action="store_true",
                        help="no window, no gesture program: stand, lie down, stand up, print the body's roll / "
                             "pitch / height and say whether it tipped over (a 25 s self-test)")
    parser.add_argument("--response-log", default="logs/sim_response.csv",
                        help="file for the command-to-motion response times (evidence); '' = off")
    args = parser.parse_args()
    config_file = "go2.yaml"

    with open(f"{LEGGED_GYM_ROOT_DIR}/deploy/deploy_mujoco/configs/{config_file}", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        policy_path = config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", LEGGED_GYM_ROOT_DIR)
        xml_path = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/{args.terrain}"

        simulation_duration = config["simulation_duration"]
        simulation_dt = config["simulation_dt"]
        control_decimation = config["control_decimation"]

        kps = np.array(config["kps"], dtype=np.float32)
        kds = np.array(config["kds"], dtype=np.float32)
        default_angles = np.array(config["default_angles"], dtype=np.float32)

        lin_vel_scale = config["lin_vel_scale"]
        ang_vel_scale = config["ang_vel_scale"]
        dof_pos_scale = config["dof_pos_scale"]
        dof_vel_scale = config["dof_vel_scale"]
        action_scale = config["action_scale"]
        cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)

        num_actions = config["num_actions"]
        num_obs = config["num_obs"]

        idx_model2mj = idx_mj2model = list(range(num_actions))
        if 'mujoco_joint_names' in config and 'model_joint_names' in config:
            mujoco_joint_names = config["mujoco_joint_names"]
            model_joint_names = config["model_joint_names"]
            idx_model2mj = [model_joint_names.index(j) for j in mujoco_joint_names]
            idx_mj2model = [mujoco_joint_names.index(j) for j in model_joint_names]

    cmd = np.zeros(3, dtype=np.float32)  # start standing: zero command
    receiver = CommandReceiver(HOST, 0 if args.test_posture else args.port)   # the self-test listens nowhere real
    linkwd = LinkWatchdog(args.link_lie_after)
    control_dt = simulation_dt * control_decimation
    print(f"Listening for commands on udp://{HOST}:{args.port}")
    print(f"Terrain: {xml_path}")

    # --- response-time log (how fast the robot follows a command change)
    tracker = ResponseTracker()
    resp_writer = resp_file = None
    if args.response_log:
        rp = Path(args.response_log)
        rp.parent.mkdir(parents=True, exist_ok=True)
        new_resp = not rp.exists()
        resp_file = open(rp, "a", newline="")
        resp_writer = csv.DictWriter(resp_file, fieldnames=[
            "time", "event", "label", "reached", "latency_wall_s", "latency_sim_s",
            "target_vx", "target_wz"])
        if new_resp:
            resp_writer.writeheader()
        print(f"Response times are logged to {rp}")

    # --- posture transition (lie down / stand up) ---
    # joint order: FL, FR, RL, RR, each [hip, thigh, calf] (same as default_angles)
    # Lying down / standing up go through a crouch, only after the robot has come to rest (a robot still walking,
    # or with its legs mid-step, could roll over when the legs fold), with Unitree's stand-down gains (kp 60, kd 5).
    CROUCH = np.array([0.05, 1.10, -2.20, -0.05, 1.10, -2.20, 0.05, 1.20, -2.20, -0.05, 1.20, -2.20],
                      dtype=np.float32)
    LIE_POSE = np.array([0.05, 1.36, -2.65, -0.05, 1.36, -2.65, 0.05, 1.36, -2.65, -0.05, 1.36, -2.65],
                        dtype=np.float32)
    HOLD_KPS = np.full(12, 60.0, dtype=np.float32)   # stiffer gains while changing posture
    HOLD_KDS = np.full(12, 5.0, dtype=np.float32)
    TAU_MAX = np.array([23.7, 23.7, 45.4] * 4, dtype=np.float32)    # Go2 torque limits (Nm)
    STAGE_S = 1.5                # each of the two stages of a posture change
    SETTLE_MAX_S = 2.5           # wait at most this long for the robot to stop before lying down
    posture_state = "standing"   # standing | settling | lowering | lying | rising
    transition = None            # {"t0", "q0", "q1", "rest": [next keyframes]}
    settle = {"t0": 0.0, "still": None}
    use_kps, use_kds = kps, kds

    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    counter = 0

    world = sensor_tx = None
    m = None
    if not args.no_objects:
        try:
            scene_file = build_scene_file(xml_path, args.zone_radius, args.obstacle_dist)
            m = mujoco.MjModel.from_xml_path(str(scene_file))
            d = mujoco.MjData(m)
            world = SceneWorld(m, args.zone_radius, args.obstacle_dist, patrol=not args.no_patrol,
                               operator_range=args.operator_range)
            sensor_tx = SensorSender(HOST, args.sensor_port)
            print(f"Test objects ON: protective zone {args.zone_radius} m, obstacle look-ahead "
                  f"{args.obstacle_dist} m (flags go to the gesture program on udp://{HOST}:{args.sensor_port})")
        except Exception as exc:     # never stop the demo because of the extras
            print(f"WARNING: could not load the test objects ({exc}); continuing without them.")
            world = sensor_tx = None
            m = None
    if m is None:
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
    if sensor_tx is None:
        sensor_tx = SensorSender(HOST, args.sensor_port)   # robot feedback is sent even without test objects
    # start STANDING on the ground: the model's own start pose is 0.445 m in the air with straight legs, and the
    # robot had to unfold them while falling (it could land badly and roll over)
    d.qpos[7:19] = default_angles
    d.qpos[2] = 0.33
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    meas = {"vx": 0.0, "vy": 0.0, "wz": 0.0}               # smoothed measured body-frame velocity
    m.opt.timestep = simulation_dt
    policy = torch.jit.load(policy_path)

    mujoco_render_utils = MujocoRenderUtils(50, m.opt.timestep)
    last_print = time.time()

    class _NoViewer:                       # --test-posture: no window
        class cam:
            type = trackbodyid = distance = elevation = azimuth = 0
        def __init__(self):
            self.until = 25.0
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def is_running(self):
            return d.time < self.until
        def sync(self):
            pass
    test = {"script": [(0.0, "standing"), (4.0, "lying"), (13.0, "standing")], "worst": 0.0, "last": -1.0}
    if args.test_posture:
        args.fast = True
        print("POSTURE SELF-TEST: stand 4 s, lie down, stand up at 13 s (simulated time)")
    with (_NoViewer() if args.test_posture else mujoco.viewer.launch_passive(m, d)) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = 1
        viewer.cam.distance = 2.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 60.0

        start = time.time()
        wall0, sim0 = time.time(), d.time
        last_print, last_sim = time.time(), d.time
        while viewer.is_running() and time.time() - start < simulation_duration:
            step_start = time.time()

            if counter % control_decimation == 0:
                target = receiver.poll()
                want = linkwd.posture(receiver, time.time())
                if args.test_posture:
                    target = (0.0, 0.0, 0.0)
                    want = [w for t_, w in test["script"] if d.time >= t_][-1]
                if not args.no_posture:
                    if want == "lying" and posture_state in ("standing", "rising"):
                        if posture_state == "standing":
                            posture_state = "settling"     # first come to rest, walking policy still on
                            settle = {"t0": d.time, "still": None}
                        else:
                            transition = {"t0": d.time, "q0": d.qpos[7:19].copy().astype(np.float32), "q1": CROUCH,
                                          "rest": [LIE_POSE]}
                            posture_state = "lowering"
                    elif want == "standing" and posture_state == "settling":
                        posture_state = "standing"
                    elif want == "standing" and posture_state in ("lying", "lowering"):
                        transition = {"t0": d.time, "q0": d.qpos[7:19].copy().astype(np.float32), "q1": CROUCH,
                                      "rest": [default_angles]}
                        posture_state = "rising"
                if posture_state == "settling":
                    still = abs(meas["vx"]) < 0.05 and abs(meas["vy"]) < 0.05 and abs(meas["wz"]) < 0.1
                    settle["still"] = (settle["still"] or d.time) if still else None
                    if ((settle["still"] is not None and d.time - settle["still"] >= 0.4)
                            or d.time - settle["t0"] >= SETTLE_MAX_S):
                        transition = {"t0": d.time, "q0": d.qpos[7:19].copy().astype(np.float32), "q1": CROUCH,
                                      "rest": [LIE_POSE]}
                        posture_state = "lowering"
                if posture_state != "standing":
                    target = (0.0, 0.0, 0.0)
                lvb = quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])
                lab = quat_rotate_inverse(d.qpos[3:7], d.qvel[3:6])
                for k, v in (("vx", lvb[0]), ("vy", lvb[1]), ("wz", lab[2])):
                    meas[k] += 0.3 * (float(v) - meas[k])
                if world is not None:
                    world.update(d, receiver.scene)
                if (counter // control_decimation) % 2 == 0:              # about 25 Hz
                    msg = dict(world.flags) if world is not None else {}
                    msg["robot"] = {"vx": round(meas["vx"], 3), "vy": round(meas["vy"], 3),
                                    "wz": round(meas["wz"], 3), "height": round(float(d.qpos[2]), 3),
                                    "posture": "lowering" if posture_state == "settling" else posture_state,
                                    "label": receiver.label,
                                    "cmd_vx": round(float(cmd[0]), 3), "cmd_wz": round(float(cmd[2]), 3),
                                    "sim_time": round(float(d.time), 3),
                                    # heading and the viewer camera's direction: demo.py turns "point / swipe
                                    # right" into "move to the RIGHT OF THE SCREEN", whatever way the robot faces
                                    "yaw": round(yaw_from_quat(d.qpos[3:7]), 4),
                                    "view_az": round(float(viewer.cam.azimuth), 2)}
                    sensor_tx.send(msg)
                if resp_writer is not None and posture_state == "standing":
                    lv = quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])
                    la = quat_rotate_inverse(d.qpos[3:7], d.qvel[3:6])
                    for row in tracker.update(target, float(lv[0]), float(la[2]),
                                              time.time(), d.time, receiver.label):
                        resp_writer.writerow(row)
                        resp_file.flush()
                cmd[:] = ramp(tuple(cmd), target, control_dt)

            tau = pd_control(target_dof_pos, d.qpos[7:], use_kps, np.zeros_like(use_kds),
                             d.qvel[6:], use_kds)
            if posture_state not in ("standing", "settling"):
                tau = np.clip(tau, -TAU_MAX, TAU_MAX)
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            mujoco_render_utils.update(cmd, d)

            counter += 1
            if counter % control_decimation == 0 and posture_state in ("lowering", "rising"):
                a = min(1.0, (d.time - transition["t0"]) / STAGE_S)
                a = a * a * (3.0 - 2.0 * a)   # smooth start and end
                target_dof_pos = ((1.0 - a) * transition["q0"] + a * transition["q1"]).astype(np.float32)
                if d.time - transition["t0"] >= STAGE_S and transition["rest"]:
                    transition = {"t0": d.time, "q0": transition["q1"], "q1": transition["rest"][0],
                                  "rest": transition["rest"][1:]}
                elif d.time - transition["t0"] >= STAGE_S:
                    if posture_state == "lowering":
                        posture_state = "lying"
                    else:
                        posture_state = "standing"
                        action[:] = 0.0       # hand control back to the policy from the default pose
                        cmd[:] = 0.0
                        target_dof_pos = default_angles.copy()
            elif counter % control_decimation == 0 and posture_state == "lying":
                target_dof_pos = LIE_POSE.copy()
            elif counter % control_decimation == 0:
                qj = d.qpos[7:]
                dqj = d.qvel[6:]
                quat = d.qpos[3:7]
                lin_vel = d.qvel[:3]
                ang_vel = d.qvel[3:6]

                qj = (qj - default_angles) * dof_pos_scale
                dqj = dqj * dof_vel_scale
                gravity_orientation = get_gravity_orientation(quat)
                lin_vel = lin_vel * lin_vel_scale
                ang_vel = ang_vel * ang_vel_scale

                obs[:3] = ang_vel
                obs[3:6] = gravity_orientation
                obs[6:9] = cmd * cmd_scale
                obs[9: 9 + num_actions] = qj[idx_mj2model]
                obs[9 + num_actions: 9 + 2 * num_actions] = dqj[idx_mj2model]
                obs[9 + 2 * num_actions: 9 + 3 * num_actions] = action[idx_mj2model]
                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                result = policy(obs_tensor)
                if isinstance(result, tuple):
                    action, (weights, latent) = result  # mixture-of-experts policy
                    action = action.detach().numpy().squeeze()[idx_model2mj]
                else:
                    action = result.detach().cpu().numpy().squeeze()[idx_model2mj]
                target_dof_pos = action * action_scale + default_angles

            if counter % control_decimation == 0:
                use_kps, use_kds = ((kps, kds) if posture_state in ("standing", "settling")
                                    else (HOLD_KPS, HOLD_KDS))
                if args.test_posture and d.time - test["last"] >= 0.5:
                    test["last"] = d.time
                    g = get_gravity_orientation(d.qpos[3:7])
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))
                    test["worst"] = max(test["worst"], tilt)
                    print(f"  t={d.time:5.1f}s  {posture_state:>9}  body tilt {tilt:5.1f} deg  "
                          f"height {d.qpos[2]:.3f} m")

                # draw / sync the window at 50 Hz (not every 2 ms physics step: that is
                # what made the simulation run far slower than real time)
                if not args.test_posture:
                    mujoco_render_utils.update_external_rendering(viewer, ctype='viewer')
                viewer.sync()

                now_wall = time.time()
                if now_wall - last_print > 1.0:
                    speed = (d.time - last_sim) / max(1e-6, now_wall - last_print)
                    local_vel = quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])
                    local_ang = quat_rotate_inverse(d.qpos[3:7], d.qvel[3:6])
                    link = "LINK LOST" if linkwd.link_age(receiver, now_wall) > 0.5 else "link ok  "
                    sens = ""
                    if world is not None:
                        f = world.flags
                        sens = (f"| person {f['person_dist']:.1f}m{' ZONE' if f['person_in_zone'] else ''} "
                                f"obst {f['obstacle_dist']:.1f}m{' PATH' if f['obstacle_in_path'] else ''} ")
                    print(f"[{receiver.label:>16}] {link} {posture_state:>9} cmd vx={cmd[0]:+.2f} "
                          f"wz={cmd[2]:+.2f} | actual vx={local_vel[0]:+.2f} wz={local_ang[2]:+.2f} "
                          f"{sens}| sim speed {speed:.2f}x real time   ", end="\r")
                    last_print, last_sim = now_wall, d.time

                if not args.fast:  # keep the simulation clock locked to the wall clock
                    ahead = (wall0 + (d.time - sim0)) - time.time()
                    if ahead > 0:
                        time.sleep(ahead)
    if args.test_posture:
        print(f"RESULT: largest body tilt {test['worst']:.1f} deg -> "
              + ("OK, it never tipped over" if test["worst"] < 45 else "TIPPED OVER"))
