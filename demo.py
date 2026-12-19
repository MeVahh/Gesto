"""

demo.py - webcam -> gesture model -> confidence tiers -> safety
checks -> velocity commands sent to the MuJoCo Go2 (sim.py).

Run (gesture_env), after starting the simulator in its own Terminal:
    python demo.py

Files needed in the same folder: collect.py record, gesture_common.py,
decision_layer.py, command_link.py, gesture_mlp.pt, gesture_meta.json.

Attention: a command is only accepted while you look at the camera (rule G2, from
the face landmarker; STOP is always accepted). The panel shows the live head and eye
numbers. Options: --no-attention, --yaw-max, --pitch-max, --eye-max, --no-eyes.

Valid operator (G2): exactly one person must be in the working distance band
(--min-dist / --max-dist; the distance is estimated from the face and can be
calibrated with --distance-scale). With --activation, an operator session must be
started by showing BOTH hands with three fingers (the same gesture ends it).

Watchdog (G9): if no operator (or no camera frame) is seen for --watchdog-halt
seconds the robot halts; after --watchdog-lie seconds it lies down and the
session ends. On the simulator side, --link-lie-after does the same if the
command messages stop.

A one-hand gesture works while the other hand rests in view as long as that hand
is classified as 'none'; two different gestures at once give no command.

Keys (simulated surroundings and emergency stop):
    p  person inside the protective zone   (rule G3)
    o  obstacle in the path                (rule G4)
    b  gesture aimed at someone else       (rule G2)
    l  robot fault / low battery           (rule G6)
    x  emergency stop (2 s)                a  switch the attention requirement on/off    q / ESC  quit

EVIDENCE MODE (weekly goal): run a scripted, ground-truth-labelled trial protocol
    python demo.py --protocol --condition C --participant p01
  The screen tells you what to do (SPACE starts each block, r repeats a trial); every trial
  is written to logs/trials_<condition>_<participant>.csv, per-frame processing times to
  logs/frames_<condition>_<participant>.csv. Conditions: A direct mapping, B threshold+tiers,
  C full system. Analyse with check.py trials (blocks are described below).

Notes
  * Motions are HOLD-TO-MOVE: the Go2 keeps moving while the gesture is shown and
    stops shortly after you lower your hand (or when a safety flag is switched on).
  * STAND / LIE DOWN change the posture state and are sent to the simulator,
    which lowers / raises the Go2 (experimental; see sim.py).
  * Every decision is appended to logs/events.csv (for the evaluation metrics).

"""


####################################################################################################
# DECISION LAYER: hand shapes -> command -> confidence tier -> safety rules -> state machine
####################################################################################################

#
# decision_layer.py - the decision part of the thesis pipeline, with no camera or
# model in it (so it can be tested on its own):
#
#     hand shapes -> command  ->  confidence tier  ->  safety checks  ->  execute
#
# Tiers (decided once the same command has been held steady for `stable` frames):
#     HIGH    confidence >= tau_high   -> run the safety checks, execute if they pass
#     MEDIUM  tau_low <= conf < tau_high -> ask the operator to repeat the gesture
#     LOW     confidence < tau_low      -> ignore
#
# MEDIUM works like this: the robot asks for confirmation and WAITS `confirm_window`
# seconds. When the wait ends it looks at the gesture AGAIN: if the operator is
# still showing the same command, steadily, with confidence of at least
# `confirm_min`, the safety checks are run again and the command is executed. If
# the gesture is gone, has changed, or is not clear enough, the request expires.
# Nothing has to be released and shown again. A command is acted on once per
# presentation: the hand must be released before the same gesture counts again.
#
# Motions are HOLD-TO-MOVE: after a motion command is accepted the robot keeps
# moving for as long as the same gesture is still recognised (confidence at least
# tau_low). It stops `hold_grace` seconds after the gesture is released or
# changes, immediately if a safety condition appears, or on STOP / e-stop.
#
# ATTENTION (rule G2): a command is only accepted while the operator is looking at
# the camera (STOP is always accepted). A motion in progress is stopped if the
# operator looks away for longer than `attention_grace` seconds. The controller
# feeds this from the face landmarker through Decider.set_attention().
#
# VALID OPERATOR (rule G2). A command is only accepted when there is exactly ONE
# person in the working distance band (the face tracker counts faces and estimates
# distance), that person is looking at the camera and, if `session_required` is on,
# has started a session with the activation gesture (both hands with three fingers;
# the same gesture ends the session). STOP is always accepted. This is "who is the
# current operator", not "who is allowed": anyone can start a session.
#
# WATCHDOG (rule G9). If no operator is seen (or the camera frames stop) for
# `watchdog_halt` seconds the robot halts and any pending request is dropped; after
# `watchdog_lie` seconds it lies down, the session ends, and it stays down until a
# STAND command is given. Use ~15 s for the lab and a few minutes for deployment.
#
# Safety checks here are simulated by flags the user toggles with the keyboard
# (person in the protective zone, obstacle, gesture aimed at someone else, robot
# fault). There is no real person/obstacle sensing yet.
#

import math
import random

MOTIONS = {  # command -> (vx m/s, vy m/s, wz rad/s), held while the gesture is shown
    "FORWARD":    (0.30, 0.0, 0.0),
    "TURN LEFT":  (0.0, 0.0, 0.5),     # positive wz = counter-clockwise = left
    "TURN RIGHT": (0.0, 0.0, -0.5),
    "COME":       (0.30, 0.0, 0.0),    # stand-in: walk forward; no standoff sensing yet
    # pointing sideways: held while the finger points that way (positive vy = left)
    "MOVE LEFT":  (0.0, 0.20, 0.0),
    "MOVE RIGHT": (0.0, -0.20, 0.0),
    # moving-hand gestures: a fixed short movement that finishes by itself
    "STEP LEFT":  (0.0, 0.20, 0.0),
    "STEP RIGHT": (0.0, -0.20, 0.0),
    "SPIN LEFT":  (0.0, 0.0, 0.8),     # about 180 degrees in 3.9 s
    "SPIN RIGHT": (0.0, 0.0, -0.8),
    "GO THERE":   (0.0, 0.0, 0.0),     # guided: the velocity is computed every frame toward the pointed place
}
LATERAL = ("MOVE LEFT", "MOVE RIGHT", "STEP LEFT", "STEP RIGHT")   # their direction depends on the point of view
TIMED = {"STEP LEFT": 1.0, "STEP RIGHT": 1.0, "SPIN LEFT": 3.9, "SPIN RIGHT": 3.9}   # seconds
LINEAR = ("FORWARD", "COME", "GO THERE")
# COME is guided: the robot turns toward the operator, walks, and stops at a standoff distance
COME_STANDOFF = 1.0       # m from the operator where the robot stops ("arrived")
COME_TURN_FIRST = 0.35    # rad (about 20 degrees): turn on the spot until the operator is this close to ahead
COME_SEARCH_S = 25.0      # s at most that the robot turns to look for an operator it cannot see (it stops
                          # earlier once it has turned a full circle without finding them)
COME_ALIGN = 0.08         # rad (about 5 degrees): on arrival the robot turns on the spot until it faces the operator
PERSON_STOP = 0.85        # m (robot centre to person centre): never move toward a person closer than this
PERSON_HALF = 0.30        # m: half the width of a person, for "is the person in the direction of travel?"
ROBOT_HALF_WIDTH = 0.25   # m
SIDE_STOP = 0.45          # m: a sideways / diagonal move stops when the free space that way drops below this
                          # (the range sensor already grows obstacles by the robot's radius, 0.30 m)
POSTURE_FLIP_S = 4.0      # s: no stand-up right after lying down (or the reverse) - P4
GOTO_ARRIVE = 0.25        # m: GO THERE counts as arrived this close to the pointed place
GOTO_FRESH = 0.8          # s: a pointed place older than this is not used
COME_BLIND_S = 3.0
COME_MEMORY_S = 10.0      # s the robot keeps going to where it last saw the operator (e.g. while going around a crate)
NAV_CLEAR = 1.0           # m of free space a direction needs before the robot drives that way
NAV_STUCK_S = 15.0        # s without getting closer to the goal -> give up ("no free path")
NAV_PASS_M = 0.8          # IR-only detour: walk this far beside the obstacle before turning back to the goal


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi        # s of plain walking when no robot camera / simulator can locate the operator
# STOP has two natural forms: the open palm ("halt") and the closed fist ("freeze"). Both are harmless
# if shown by accident. There is no BACKWARD: the Go2 cannot see behind itself.
SHAPE_TO_COMMAND = {"fist": "STOP", "open": "STOP", "one": "FORWARD", "two": "COME",
                    # one finger pointing sideways / down (read from the finger geometry, see pointing_from_points)
                    "point_left": "MOVE LEFT", "point_right": "MOVE RIGHT", "point_down": "LIE DOWN",
                    # pointing at a place on the floor (robot camera only, see the POINT TO PLACE section)
                    "point_goto": "GO THERE"}
# LIVE vocabulary (not in scripted trials, whose protocol and earlier results use the table above): there is no
# FORWARD gesture any more - the robot walks with COME (beckon), GO THERE (pointing) and the sideways / turn
# gestures - and one finger pointing UP means STAND ("up", like the crane HOIST signal; the pointing family is
# then: up = stand, down = lie down, left / right = move sideways).
LIVE_SHAPE_OVERRIDES = {"one": "STAND", "fist": None}
# hand shapes whose command was REPLACED by a better gesture (22 Nov): live they mean nothing at all and are treated
# like a resting hand - two fingers (COME: now the beckon), three fingers (TURN: now the finger circle; both hands
# three = operator session: now the WAVE). The scripted trial protocol keeps them, so earlier results stay comparable.
LIVE_DROPPED_SHAPES = ("two", "three")
DROPPED_SHAPES = set()                  # filled with LIVE_DROPPED_SHAPES in live use
# hand shapes that mean STOP (also: never masked while the robot moves, and they win over a two-hand conflict).
# Live use: only the open palm - a fist is no longer STOP (a finger pointed at the camera while drawing the turn
# circle looks like a fist and stopped every turn at once). Two fists still mean LIE DOWN.
STOP_SHAPES = ["open", "fist"]
LIVE_STOP_SHAPES = ["open"]
# live: drawing a circle TURNS the robot (latched, until STOP) instead of a fixed half-turn - the turn gesture of the
# hexapod elicitation study (Walczak et al. 2025: "drawing circles in the air with pointing finger"); counter-
# clockwise (as you see it) = turn left, clockwise = turn right. (Three fingers no longer turn: LIVE_DROPPED_SHAPES.)
LIVE_DYNAMIC_OVERRIDES = {"circle_ccw": "TURN LEFT", "circle_cw": "TURN RIGHT",
                          # a wave (while looking at the robot) starts / ends an operator session (22 Nov): the
                          # attention signal of Monajjemi et al. 2015 and Liu & Sziranyi 2021, gated by gaze like
                          # the Xbox "intention to interact" study. Ignored unless operator sessions are switched on.
                          "wave": "OPERATOR"}
# moving-hand gestures (see DynamicTracker) -> command
# moving gestures of the learned motion model (collect.py train-beckon) -> command
LEARNED_TO_COMMAND = {"beckon": "COME", "raise": "STAND", "lower": "LIE DOWN"}
DYNAMIC_TO_COMMAND = {"swipe_up": "STAND", "swipe_down": "LIE DOWN", "swipe_left": "STEP LEFT",
                      "swipe_right": "STEP RIGHT", "circle_ccw": "SPIN LEFT", "circle_cw": "SPIN RIGHT",
                      "wave": "GREET"}


def command_from_hands(hands):
    """hands: {'Left'/'Right': (shape, confidence)} using the operator's REAL hand.
    Returns (command or None, confidence).

    A hand whose shape is 'none' is ignored, so a one-hand gesture works while
    the other hand rests in view. Two active hands:
        open + open -> STAND (while the robot is moving the Decider reads it as STOP: people
                       naturally raise both palms to say "stop!")      fist + fist -> LIE DOWN
        three + three -> OPERATOR (start / end a session)
        any other pair (conflict) -> no command"""
    active = {name: sc for name, sc in hands.items() if sc[0] != "none" and sc[0] not in DROPPED_SHAPES}
    if len(active) == 1:
        (name, (shape, conf)), = active.items()
        if shape == "three":
            return ("TURN LEFT" if name == "Left" else "TURN RIGHT"), conf
        return SHAPE_TO_COMMAND.get(shape), conf
    if len(active) == 2:
        (s1, c1), (s2, c2) = active.values()
        if s1 == s2 == "open":
            return "STAND", min(c1, c2)
        if s1 == s2 == "fist":
            return "LIE DOWN", min(c1, c2)
        if s1 == s2 == "three":
            return "OPERATOR", min(c1, c2)   # start / end an operator session
        # SAFETY: a conflicting pair in which one hand shows a STOP shape (open palm / fist) is a STOP - e.g. the
        # turning hand is still up while the other hand says "stop". STOP always wins over a conflict.
        stops = [c for s_, c in ((s1, c1), (s2, c2)) if s_ in STOP_SHAPES]
        if stops:
            return "STOP", max(stops)
    return None, 0.0


def is_conflict(hands):
    """True when two hands show gestures that do not form a command."""
    active = [s for s, _ in hands.values() if s != "none" and s not in DROPPED_SHAPES]
    if len(active) == 2 and any(a in STOP_SHAPES for a in active):
        return False                    # one hand says STOP: that is a command, not a conflict
    return len(active) == 2 and not (active[0] == active[1] and active[0] in ("open", "fist", "three"))


class World:
    """Simulated surroundings, toggled from the keyboard."""
    def __init__(self):
        self.person_in_zone = False     # rule G3
        self.obstacle_in_path = False   # rule G4
        self.bystander = False          # rule G2 (gesture not addressed to the robot)
        self.fault = False              # rule G6 (battery / motor fault)
        self.fault_reason = ""          # text for G6 when set by the program (e.g. surroundings camera lost)
        self.sim_person = False         # G3 from the simulated sensors (set every frame by the controller)
        self.sim_obstacle = False       # G4 from the simulated sensors
        self.scan, self.scan_t = None, -1e9   # [(angle, free m)], left = +: simulated range sensor (for detours)
        self.people, self.people_t = [], -1e9  # [{"id", "bearing", "dist"}]: people around the robot (simulator)

    @property
    def person(self):
        """A person is in the protective zone (keyboard / protocol flag OR simulated sensor)."""
        return self.person_in_zone or self.sim_person

    @property
    def obstacle(self):
        return self.obstacle_in_path or self.sim_obstacle


class Decider:
    def __init__(self, tau_high=0.95, tau_low=0.70, stable=5, confirm_window=3.0,
                 release_frames=8, min_interval=2.0, hold_grace=0.4, max_hold=0.0,
                 confirm_min=None, attention_required=True, attention_grace=0.4,
                 operator_checks=False, min_dist=0.3, max_dist=3.0, operator_grace=0.4,
                 watchdog_halt=1.0, watchdog_lie=15.0, session_required=False,
                 context_checks=True, state_checks=True, max_frame_age=0.30, input_timeout=0.5,
                 toggle=False, max_run=30.0, standoff=COME_STANDOFF, search_s=COME_SEARCH_S):
        # context_checks: G2 (operator / attention / session), G3, G4, G6 and the bystander flag.
        # state_checks:   G8 (robot state, one command at a time, minimum interval).
        # Experimental conditions: A = (tau 0, both False), B = (tiers, context off), C = all on.
        self.context_checks, self.state_checks = context_checks, state_checks
        # frame timestamps (state_checks): a frame older than max_frame_age is stale and is not used;
        # no fresh frame for input_timeout seconds halts the robot until a fresh neutral hand is seen
        self.max_frame_age, self.input_timeout = max_frame_age, input_timeout
        self.tau_high, self.tau_low, self.stable = tau_high, tau_low, stable
        self.confirm_window = confirm_window
        # confidence needed when the wait ends (default: the lower threshold)
        self.confirm_min = tau_low if confirm_min is None else confirm_min
        self.release_frames = release_frames
        self.min_interval = min_interval
        self.hold_grace = hold_grace      # seconds a motion survives a brief loss of the gesture
        self.max_hold = max_hold          # 0 = no limit
        self.world = World()
        self.attention_required = attention_required   # rule G2: the operator must look at the camera
        # S1 protective stop (fixed safety, every condition): while a person is inside the protective zone the robot
        # does not move at all - no movement in ANY direction (also not away), no posture change - until the person
        # has left AND a new command is given. Switched on by the program for live use and replays (not in the
        # scripted trials, whose hazard scenarios measure what the baselines do without it)
        self.protective_stop = False
        # posture changes (STAND / LIE DOWN) change the whole robot: they need the operator to look at it even
        # when the general look-at-camera rule is switched off (people look at a dog they tell to lie down)
        self.posture_attention = True
        self.attention_grace = attention_grace         # a glance away shorter than this is tolerated
        self.last_attentive = -1e9
        self._now = 0.0
        # --- valid operator (G2), fed by set_faces()
        self.operator_checks = operator_checks    # True when the face tracker is running
        self.min_dist, self.max_dist = min_dist, max_dist
        self.operator_grace = operator_grace
        self.faces_total, self.n_in_band, self.nearest = 0, 0, None
        self.last_valid_operator = -1e9
        self.session_required = session_required
        self.session_hint = "show both hands with three fingers to start"   # live: the wave (see main)
        self.none_below = 0.0          # condition H only: a prediction below this is no gesture (HyperPalm's "None")
        self.session_active = False
        # --- watchdog (G9)
        self.wd_halt, self.wd_lie = watchdog_halt, watchdog_lie
        self.perception_ok = True
        self.last_present = None
        self._present_now = True
        self._wd_halted = self._wd_lied = False
        # --- identifiers sent to the simulator so it never stands up by itself
        self.stand_count = 0
        self.session_id = random.getrandbits(31)
        self.posture = "standing"
        self.motion = None        # {"cmd", "vel", "start", "last_seen"}
        # toggle mode: a motion gesture starts the movement and it goes on by itself until STOP, a new
        # movement command, a safety abort, lost input or the run-time cap. Hold mode: it lasts while the gesture is shown.
        self.toggle, self.max_run = toggle, max_run
        self.standoff, self.search_s = standoff, search_s
        self.align_tol = COME_ALIGN      # a clip-playing robot (Yanshee) gets a wider tolerance (see main)
        # position estimate (dead reckoning from the commanded movement; there is no odometry on the Yanshee)
        self.pose = [0.0, 0.0, 0.0]         # x, y (m), yaw (rad) in the frame where the program started
        self.dr = {"speed": 0.30, "turn": 0.5, "quantised": False}
        self._dr_t = None
        self.goal_candidate = None  # {"fwd","left","t"}: the place the operator points at, robot frame
        self.target = None          # {"visible","bearing","dist","t"}: where the operator is, seen from the robot
        self.target_source = False  # True once a robot camera / simulator reports it
        self.pending = None       # {"cmd", "t"}
        self.last_accept = -1e9
        self.estop_until = -1e9
        self.cmd_run = 0
        self.prev_cmd = None
        self.none_run = 0
        self.latched = None
        # --- explicit controller state: NEUTRAL (ready) / ACTIVE (moving) / STOPPED (halted, needs a neutral hand)
        self.state, self.state_since, self.state_reason = "NEUTRAL", 0.0, "start"
        self.transitions = []     # {"time","from","to","reason"}; the caller drains it
        self.last_fresh = None    # time of the last fresh (not stale) camera frame
        self._moving = False
        # multi-person mode (live use): several people may be in view; one of them is the operator (chosen and
        # followed by OperatorTracker in demo.py) and only that person's hands count. Off = the original rule
        # "exactly one person in the working band" (scripted trials, unit tests).
        self.multi_person = False
        # plausibility rules P1-P5 (_implausible): live use; off in the scripted trials and unit tests
        self.plausibility = False
        self.watchdog_on = True        # G9 halt / lie down when the operator or camera is lost (off in R / A / H)
        self.posture_t = -1e9          # when the posture last changed (P4)
        # point of view for left / right (MOVE / STEP): "robot" = the robot's own left / right; "facing" = the robot
        # faces the operator (robot camera), so the operator's right is the robot's left; "screen" = the simulator
        # view: right means the right of the screen, whatever way the robot faces (needs set_view every frame)
        self.view_mode = "robot"
        self.view = None              # {"right": world angle of screen-right (rad), "yaw": robot yaw, "t"}
        self.lateral_swap = False     # the "Swap left/right" button, if left / right still come out mirrored
        # STOP acts from this confidence. Default = tau_low (the 3-tier policy); --stop-min lowers it, because a
        # false stop is harmless and a missed one is not
        self.tau_stop = tau_low
        self.stale = False        # the latest frame was stale or the input timed out
        self._timed_out = False
        self.frame_age = 0.0


    # ----------------------------------------------------------- state machine
    def _set_state(self, new, now, reason):
        if new != self.state:
            self.transitions.append({"time": now, "from": self.state, "to": new, "reason": reason})
            self.state, self.state_since, self.state_reason = new, now, reason

    def drain_transitions(self):
        out, self.transitions = self.transitions, []
        return out

    def _release_check(self, now):
        """STOPPED -> NEUTRAL: the hand is back in the neutral position (no gesture for
        release_frames fresh frames), nothing is holding the robot halted."""
        if (self.state == "STOPPED" and self.motion is None and self.none_run >= self.release_frames
                and now >= self.estop_until and not self._timed_out and not self._wd_halted):
            self._set_state("NEUTRAL", now, "neutral hand shown")

    def _sync_state(self, now, events):
        """NEUTRAL/STOPPED -> ACTIVE when a motion starts; ACTIVE or NEUTRAL -> STOPPED on a stop."""
        if self.motion is not None:
            self._set_state("ACTIVE", now, f'{self.motion["cmd"]} accepted')
            return
        why = None
        for e in events:
            if e["decision"] == "EXECUTE" and e["command"] == "STOP":
                why = "STOP accepted"
            elif e["decision"] in ("STOPPED", "ABORT", "WATCHDOG", "ESTOP"):
                why = f'{e["decision"].lower()}: {e["reason"]}'
        if why is None and self.state == "ACTIVE":
            why = "motion ended"
        if why is not None:
            self._set_state("STOPPED", now, why)

    # ------------------------------------------------------ missing / late input
    def _input_guard(self, now, events):
        """No fresh frame for input_timeout seconds: halt, forget any pending request and
        require a fresh neutral hand before anything can move again."""
        if not self.state_checks or self.last_fresh is None or self._timed_out:
            return
        gap = now - self.last_fresh
        if gap > self.input_timeout:
            self._timed_out = self.stale = True
            self.motion = None
            self.pending = None
            self.cmd_run = 0
            self.none_run = 0
            events.append(self._ev(now, "INPUT", 0.0, "STOPPED",
                                   f"no fresh camera frame for {gap:.2f} s: robot halted"))

    def tick(self, now):
        """Call when no frame arrived (camera failure) so the timeouts still run."""
        events = []
        self._now = now
        events += self._watchdog(now)
        self._input_guard(now, events)
        self._sync_state(now, events)
        return events

    def input_ok(self, now):
        """False while the input is stale / timed out: nothing may be sent but zero velocity."""
        if not self.state_checks or self.last_fresh is None:
            return True
        return not self._timed_out and (now - self.last_fresh) <= self.input_timeout

    # ------------------------------------------------------------------ events
    def _ev(self, now, cmd, conf, decision, reason=""):
        return {"time": now, "command": cmd, "confidence": round(float(conf), 3),
                "decision": decision, "reason": reason}

    # --------------------------------------------------------------- attention
    def set_attention(self, looking, now):
        """Call once per frame: True when the operator is looking at the camera."""
        if looking:
            self.last_attentive = now

    def attentive(self):
        return (not self.attention_required) or (self._now - self.last_attentive <= self.attention_grace)

    # ------------------------------------------------------ operator (rule G2)
    def set_faces(self, distances, now, perception_ok=True, operator_found=None):
        """Call once per frame with the distance (m) of every face seen
        (None = unknown distance); perception_ok=False when no camera frame arrived.
        operator_found: in multi-person mode, whether the chosen operator is in view (OperatorTracker); then other
        people in the band do not block commands."""
        self.perception_ok = perception_ok
        if not perception_ok:
            self.faces_total, self.n_in_band, self.nearest = 0, 0, None
            self._present_now = False
            return
        known = [x for x in distances if x is not None]
        self.faces_total = len(distances)
        self.nearest = min(known) if known else None
        self.n_in_band = sum(1 for x in distances if x is None or self.min_dist <= x <= self.max_dist)
        if (operator_found if (self.multi_person and operator_found is not None) else self.n_in_band == 1):
            self.last_valid_operator = now
        self._present_now = (self.n_in_band >= 1) or not self.operator_checks
        if self._present_now:
            self.last_present = now

    def set_view(self, view_az_deg, yaw, now):
        """Simulator viewer: camera azimuth (degrees, MuJoCo convention) and the robot's yaw (rad)."""
        self.view = {"right": math.radians(view_az_deg) - math.pi / 2, "yaw": float(yaw), "t": now}

    def _swapped(self, cmd):
        if not self.lateral_swap:
            return cmd
        return cmd.replace("LEFT", "#").replace("RIGHT", "LEFT").replace("#", "RIGHT")

    def _lateral_world(self, cmd, now):
        """World direction (rad) a MOVE / STEP command should go in the 'screen' view, or None."""
        cmd = self._swapped(cmd)
        v = self.view
        if self.view_mode != "screen" or v is None or now - v["t"] > 1.0:
            return None
        return v["right"] + (math.pi if cmd.endswith("LEFT") else 0.0)

    def _lateral_vel(self, cmd, now, world_dir=None):
        """Velocity of a sideways command for the current point of view."""
        if world_dir is None:
            cmd = self._swapped(cmd)          # (a stored world_dir is already swapped)
        speed = abs(MOTIONS[cmd][1])
        if self.view_mode == "facing":
            return (0.0, -MOTIONS[cmd][1], 0.0)          # the operator's right is the robot's left
        wd = world_dir if world_dir is not None else self._lateral_world(cmd, now)
        if wd is None or self.view is None:
            return MOTIONS[cmd]
        b = _wrap(wd - self.view["yaw"])                  # that world direction, in the robot's frame
        if math.cos(b) < 0.0:
            # it would be partly BACKWARDS, where the robot's sensors cannot see: go straight sideways instead
            # (still toward the screen's side), never backwards
            return (0.0, math.copysign(speed, math.sin(b)), 0.0) if abs(math.sin(b)) > 0.2 else (0.0, 0.0, 0.0)
        return (speed * math.cos(b), speed * math.sin(b), 0.0)

    def set_goal_candidate(self, fwd, left, now):
        """The floor point the operator is pointing at, in the robot frame (m forward / left)."""
        self.goal_candidate = {"fwd": float(fwd), "left": float(left), "t": now}

    def _dead_reckon(self, now):
        """Advance the position estimate by the movement that was commanded since the last call."""
        if self._dr_t is None:
            self._dr_t = now
            return
        dt = min(0.3, max(0.0, now - self._dr_t))
        self._dr_t = now
        if self.motion is None or dt <= 0 or not self.input_ok(now):
            return
        vx, vy, wz = self.motion["vel"]
        if self.dr["quantised"]:       # a robot that plays clips: forward wins over turning, fixed speeds
            if vx > 0.01:
                vx, vy, wz = self.dr["speed"], 0.0, 0.0
            elif abs(wz) > 0.01:
                vx, vy, wz = 0.0, 0.0, math.copysign(self.dr["turn"], wz)
            elif abs(vy) > 0.01:
                vx, vy, wz = 0.0, math.copysign(self.dr["speed"], vy), 0.0
        else:
            vx, vy = vx * self.dr["speed"] / 0.30, vy * self.dr["speed"] / 0.30
            wz = wz * self.dr["turn"] / 0.5
        x, y, yaw = self.pose
        self.pose = [x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt,
                     y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt, yaw + wz * dt]

    def _goto_step(self, now):
        m = self.motion
        gx, gy = m["goal"]
        dx, dy = gx - self.pose[0], gy - self.pose[1]
        d = math.hypot(dx, dy)
        if d <= GOTO_ARRIVE:
            return (0.0, 0.0, 0.0), "arrived at the place you pointed to"
        b = _wrap(math.atan2(dy, dx) - self.pose[2])
        return self._nav(now, b, d, 0.0)

    def _detours(self, cmd):
        """True when an obstacle ahead makes the robot go AROUND it instead of stopping: only for the guided
        commands, only in latched mode (the scripted trials use hold mode and keep the plain G4 stop), and for COME
        only when something can locate the operator."""
        if not self.toggle:
            return False
        return cmd == "GO THERE" or (cmd == "COME" and self.target_source)

    def _nav(self, now, b, d, standoff):
        """Drive toward a goal at bearing b, distance d (robot frame), going AROUND obstacles.
        Rule G4 still holds: the robot never drives forward with an obstacle in the corridor ahead; the detour
        only changes which way it turns. Returns (vel, end_reason)."""
        m, w = self.motion, self.world
        if d < m.get("best_d", 1e9) - 0.10:
            m["best_d"], m["best_t"] = d, now
        m.setdefault("best_t", now)
        if now - m["best_t"] > NAV_STUCK_S:
            return (0.0, 0.0, 0.0), "no free path found"
        scan = w.scan if (w.scan and now - w.scan_t <= 0.6) else None
        if scan:                                            # range sensor: pick the free direction nearest the goal
            need = min(NAV_CLEAR, max(0.3, d - standoff))
            sa = [af[0] for af in scan]
            sf = [af[1] for af in scan]

            def free_at(rel):                              # free distance that way (interpolated between rays)
                if rel < sa[0] - 1e-6 or rel > sa[-1] + 1e-6:
                    return 0.0
                return float(np.interp(rel, sa, sf))

            def progress(rel):
                """How much closer to the goal the robot can get by driving that way (stopping 0.3 m short of
                anything). Directions into an obstacle score low, directions away from the goal score low."""
                return min(free_at(rel) - 0.3, d) * math.cos(_wrap(rel - b))

            if abs(b) > sa[-1]:                            # goal outside the sensor: turn toward it first
                m["nav_head"], m["detour"], m["nav_world"] = None, False, None
                return self._approach(b, d, standoff), ""
            yaw = self.pose[2]
            cands = list(np.linspace(sa[0], sa[-1], 49))
            best = max(cands, key=progress)
            if progress(best) <= 0.05:                     # boxed in: turn toward the goal side and look again
                m["nav_world"] = None
                return (0.0, 0.0, 0.5 if b >= 0 else -0.5), ""
            # keep the heading chosen before (WORLD frame) while it is still nearly as good: otherwise the robot
            # swings between passing left and passing right of the same obstacle and never moves
            cur = m.get("nav_world")
            if cur is not None:
                cur_rel = _wrap(cur - yaw)
                if progress(cur_rel) < max(0.3, 0.5 * progress(best)):
                    cur = None
            if cur is None:
                cur = yaw + best
            m["nav_world"] = cur
            a = _wrap(cur - yaw)
            m["nav_head"], m["detour"] = a, abs(_wrap(a - b)) > 0.2
            vel = self._approach(a, d, standoff)
            if vel[0] > 0 and (w.obstacle or free_at(0.0) < 0.35):
                vel = (0.0, 0.0, 0.5 if a >= 0 else -0.5)
            return vel, ""
        # only a forward obstacle sensor (Yanshee IR): turn away until clear, walk past, turn back
        av = m.get("avoid")
        yaw = self.pose[2]
        if av is not None:
            av["turned"] += abs(_wrap(yaw - av["last_yaw"]))
            av["last_yaw"] = yaw
        if w.obstacle:
            if av is None or av["phase"] == "pass":
                side = m.get("avoid_side") or (1.0 if b >= 0 else -1.0)
                m["avoid_side"] = side
                av = m["avoid"] = {"phase": "turn", "side": side, "turned": 0.0, "last_yaw": yaw}
            av["phase"] = "turn"
            m["detour"] = True
            if av["turned"] > 3.3:
                return (0.0, 0.0, 0.0), "no free path found"
            return (0.0, 0.0, 0.5 * av["side"]), ""
        if av is not None and av["phase"] == "turn":       # clear now: a little more so the body clears too
            av.update(phase="extra", extra_from=av["turned"])
        if av is not None and av["phase"] == "extra":
            if av["turned"] - av["extra_from"] < 0.35:
                return (0.0, 0.0, 0.5 * av["side"]), ""
            av.update(phase="pass", x0=self.pose[0], y0=self.pose[1])
        if av is not None and av["phase"] == "pass":
            if math.hypot(self.pose[0] - av["x0"], self.pose[1] - av["y0"]) < NAV_PASS_M:
                return (0.2, 0.0, 0.0), ""
            m["avoid"], m["detour"] = None, False
        return self._approach(b, d, standoff), ""

    @staticmethod
    def _approach(b, d, standoff):
        if abs(b) > COME_TURN_FIRST:                    # turn on the spot until the goal is roughly ahead
            wz = max(0.25, min(0.6, 1.2 * abs(b)))
            return (0.0, 0.0, wz if b > 0 else -wz)
        vx = max(0.12, min(0.35, 0.5 * (d - standoff)))
        wz = max(-0.5, min(0.5, 1.5 * b))
        if abs(b) > 0.03 and abs(wz) < 0.15:
            wz = math.copysign(0.15, b)              # small turn rates are not followed well by the walking policy
        return (vx, 0.0, wz)

    def set_target(self, visible, bearing, dist, now):
        """Where the operator is, seen from the robot (bearing in rad, positive = to the left; dist in m).
        Call every frame while a robot camera or the simulator can report it."""
        self.target_source = True
        self.target = {"visible": bool(visible), "bearing": float(bearing or 0.0),
                       "dist": float(dist if dist is not None else -1.0), "t": now}

    def _come_step(self, now):
        """One step of the COME behaviour. Returns (vel, end_reason); end_reason '' = keep going."""
        m = self.motion
        if not self.target_source:                       # nothing can locate the operator: walk forward a little
            return (0.30, 0.0, 0.0), ("no robot camera to find the operator: walked forward only"
                                       if now - m["start"] > COME_BLIND_S else "")
        t = self.target
        x, y, yaw = self.pose
        if t and t["visible"] and now - t["t"] <= 0.6 and t["dist"] > 0:
            m["lost_since"], m["last_bearing"] = None, t["bearing"]
            b, d = t["bearing"], t["dist"]
            # remember where the operator stands, so a detour that turns away from them can come back
            m["goal"] = (x + d * math.cos(yaw + b), y + d * math.sin(yaw + b))
            m["search_turned"], m["search_yaw"] = 0.0, None
            if d <= self.standoff or m.get("align_from") is not None:
                # arrived: turn on the spot to face the operator, then stop (at most 4 s of turning)
                m.setdefault("align_from", now)
                if abs(b) > self.align_tol and now - m["align_from"] < 4.0:
                    wz = max(0.25, min(0.5, 1.5 * abs(b)))
                    return (0.0, 0.0, wz if b > 0 else -wz), ""
                return (0.0, 0.0, 0.0), "arrived: operator is within %.1f m" % self.standoff
            return self._nav(now, b, d, self.standoff)
        if m.get("lost_since") is None:
            m["lost_since"] = now
        if m.get("goal") is not None and now - m["lost_since"] <= COME_MEMORY_S:
            gx, gy = m["goal"]
            d = math.hypot(gx - x, gy - y)
            if d > self.standoff + 0.3:                 # go to where they were last seen
                m["last_bearing"] = _wrap(math.atan2(gy - y, gx - x) - yaw)
                return self._nav(now, m["last_bearing"], d, self.standoff)
        # search: turn on the spot (toward where they were last seen) until a full circle has been turned
        if m.get("search_yaw") is not None:
            m["search_turned"] = m.get("search_turned", 0.0) + abs(_wrap(yaw - m["search_yaw"]))
        m["search_yaw"] = yaw
        if m.get("search_turned", 0.0) > 2 * math.pi + 0.3:
            return (0.0, 0.0, 0.0), "operator lost: turned a full circle without seeing the operator"
        if now - m["lost_since"] > self.search_s + (COME_MEMORY_S if m.get("goal") is not None else 0.0):
            return (0.0, 0.0, 0.0), "operator lost: cannot see the operator"
        side = 1.0 if m.get("last_bearing", 1.0) >= 0 else -1.0
        return (0.0, 0.0, 0.5 * side), ""                # search: turn toward where the operator was last seen

    def _operator_problem(self):
        """Why there is no single valid operator right now ('' = fine). A short
        dropout (e.g. a hand covering the face) is tolerated."""
        if not self.operator_checks:
            return ""
        if self._now - self.last_valid_operator <= self.operator_grace:
            return ""
        if self.faces_total == 0:
            return "G2 no operator in view"
        if self.n_in_band == 0:
            where = f" ({self.nearest:.1f} m)" if self.nearest is not None else ""
            return "G2 operator outside the working distance band" + where
        if self.multi_person:
            return "G2 operator not in view (other people are ignored)"
        return "G2 more than one person in view"

    def _gate(self, cmd):
        """G2: session, single operator in the band, attention. STOP is always allowed."""
        if cmd == "STOP" or not self.context_checks:
            return ""
        if cmd != "OPERATOR" and self.session_required and not self.session_active:
            return "G2 no authorized operator: " + self.session_hint
        problem = self._operator_problem()
        if problem:
            return problem
        if not self.attentive():
            return "G2 operator is not looking at the camera"
        if (cmd in ("STAND", "LIE DOWN") and self.posture_attention
                and self._now - self.last_attentive > self.attention_grace):
            return "G2 look at the robot to change its posture"
        return ""

    def lost_seconds(self, now):
        if self._present_now or self.last_present is None:
            return 0.0
        return now - self.last_present

    # -------------------------------------------------------- watchdog (G9)
    def _watchdog(self, now):
        events = []
        if not self.watchdog_on:
            return events
        if self.last_present is None:
            self.last_present = now
        if self._present_now:
            self._wd_halted = self._wd_lied = False
            return events
        lost_for = now - self.last_present
        cause = "camera frames lost" if not self.perception_ok else "operator lost"
        if lost_for > self.wd_halt and not self._wd_halted:
            self._wd_halted = True
            self.motion = None
            self.pending = None
            events.append(self._ev(now, "WATCHDOG", 0.0, "WATCHDOG",
                                   f"{cause} for {lost_for:.1f} s: robot halted"))
        if lost_for > self.wd_lie and not self._wd_lied:
            self._wd_lied = True
            self.session_active = False
            if self.posture == "standing":
                self.posture = "lying"
            events.append(self._ev(now, "WATCHDOG", 0.0, "WATCHDOG",
                                   f"{cause} for {lost_for:.1f} s: lying down, session ended"))
        return events

    # ----------------------------------------------------------- safety checks
    def _check(self, cmd, now):
        """Return (ok, reason). STOP is always allowed."""
        if cmd == "STOP":
            return True, ""
        w = self.world
        if self.protective_stop and w.person:
            return False, "S1 protective stop: a person is inside the protective zone"
        if self.context_checks:
            gate = self._gate(cmd)
            if gate:
                return False, gate
            if w.bystander:
                return False, "G2 gesture not addressed to the robot"
            if w.fault:
                return False, w.fault_reason or "G6 robot fault / low battery"
            if w.person:
                return False, "G3 person inside the protective zone"
            if cmd in LINEAR and w.obstacle and not self._detours(cmd):
                return False, "G4 obstacle in the path"     # a guided COME / GO THERE plans a detour instead
            if cmd in MOTIONS and cmd not in ("COME", "GO THERE") and self._person_in_way(
                    self._lateral_vel(cmd, now) if cmd in LATERAL else MOTIONS[cmd], now):
                return False, "G3 a person is in the way"
            if cmd in MOTIONS and self._blocked_toward(self._lateral_vel(cmd, now) if cmd in LATERAL
                                                       else MOTIONS[cmd], now):
                return False, "G4 obstacle (or no sensor view) in the direction of travel"
        if cmd == "GO THERE":
            g = self.goal_candidate
            if g is None or now - g["t"] > GOTO_FRESH:
                return False, "G5 no pointed place: point at the floor and hold still"
        if self.plausibility:
            why = self._implausible(cmd, now)
            if why:
                return False, why
        if self.state_checks:
            if self.state == "STOPPED":
                return False, "G11 robot is stopped: show a neutral hand first"
            if self.posture == "lying" and cmd not in ("STAND", "OPERATOR"):
                return False, "G8 robot is lying down: only STAND is valid"
            if cmd == "LIE DOWN" and self.motion is not None:
                return False, "G8 robot is moving"
            if cmd in MOTIONS and self.motion is not None:
                if not self.toggle:
                    return False, "G8 robot is busy with another command"
                if self.motion["cmd"] == cmd:
                    return False, "G8 already doing this (show STOP to end it)"
            if cmd != "OPERATOR" and now - self.last_accept < self.min_interval:
                return False, "G8 too soon after the last command"
        return True, ""

    def _execute(self, cmd, now):
        if cmd == "STOP":
            self.motion = None
            self.pending = None
            return
        if cmd not in ("OPERATOR", "GREET"):   # a session or a greeting is not a robot movement
            self.last_accept = now
        if cmd in MOTIONS:
            self.motion = {"cmd": cmd, "vel": MOTIONS[cmd], "start": now, "last_seen": now}
            if cmd in LATERAL:
                self.motion["world_dir"] = self._lateral_world(cmd, now)   # keep the screen direction fixed
                self.motion["vel"] = self._lateral_vel(cmd, now, self.motion["world_dir"])
            if cmd == "COME":
                self.motion["vel"], _ = self._come_step(now)
            elif cmd == "GO THERE":
                g, (x, y, yaw) = self.goal_candidate, self.pose
                self.motion["goal"] = (x + g["fwd"] * math.cos(yaw) - g["left"] * math.sin(yaw),
                                       y + g["fwd"] * math.sin(yaw) + g["left"] * math.cos(yaw))
                self.motion["vel"], _ = self._goto_step(now)
            if cmd in TIMED:
                self.motion["until"] = now + TIMED[cmd]
        elif cmd == "STAND":
            if self.posture != "standing":
                self.posture_t = now
            self.posture = "standing"
            self.stand_count += 1
        elif cmd == "LIE DOWN":
            if self.posture != "lying":
                self.posture_t = now
            self.posture = "lying"
        elif cmd == "OPERATOR":
            self.session_active = not self.session_active

    def _act(self, cmd, conf, now, prefix=""):
        ok, reason = self._check(cmd, now)
        if ok:
            self._execute(cmd, now)
            note = ""
            if cmd == "OPERATOR":
                note = "operator session started" if self.session_active else "operator session ended"
            return [self._ev(now, cmd, conf, "EXECUTE", (prefix.strip() + " " + note).strip())]
        return [self._ev(now, cmd, conf, "REJECT", reason)]

    # ------------------------------------------------------- hold-to-move
    def _blocked_toward(self, vel, now=None):
        """G4 in every direction of travel, not only straight ahead: with the range sensor (simulator) a movement
        whose direction (sideways, diagonal) has less than SIDE_STOP m of free space is blocked. Without a range
        sensor only the forward corridor is known (Yanshee IR), so sideways moves cannot be checked."""
        w = self.world
        now = self._now if now is None else now
        vx, vy = vel[0], vel[1]
        if abs(vy) < 0.01 or not w.scan or now - w.scan_t > 0.6:
            return False
        ang = math.atan2(vy, vx)
        sa = [a for a, _ in w.scan]
        if not (sa[0] - 1e-6 <= ang <= sa[-1] + 1e-6):
            return True          # backwards: the sensor cannot see there, so the robot does not go there
        free = float(np.interp(ang, sa, [f for _, f in w.scan]))
        return free < SIDE_STOP

    def _person_in_way(self, vel, now=None):
        """A person closer than PERSON_STOP in the direction the robot is moving (any direction: forward, sideways,
        diagonal). Turning on the spot is not 'toward' anyone. Returns the person's id or ''."""
        w = self.world
        now = self._now if now is None else now
        vx, vy = vel[0], vel[1]
        if math.hypot(vx, vy) < 0.01 or not w.people or now - w.people_t > 0.6:
            return ""
        heading = math.atan2(vy, vx)
        for p in w.people:
            d = p["dist"]
            if d > PERSON_STOP:
                continue
            half = math.atan2(PERSON_HALF + ROBOT_HALF_WIDTH, max(d, 1e-3))
            if abs(_wrap(p["bearing"] - heading)) <= half + 0.35:
                return p["id"]
        return ""

    def _implausible(self, cmd, now):
        """Plausibility rules (P1-P5): the gesture was recognised and the command would be safe, but in the present
        situation it would change nothing - so it was most likely not meant (an accidental or repeated gesture). The
        idea follows Vanc et al. 2023 ("most probable FEASIBLE intent"): only commands whose preconditions hold."""
        t = self.target
        if cmd == "COME" and self.target_source and t and t["visible"] and now - t["t"] <= 0.6 \
                and 0 < t["dist"] <= self.standoff + 0.3:
            return f"P1 already with the operator ({t['dist']:.1f} m)"
        if cmd == "GO THERE":
            g = self.goal_candidate
            if g is not None and math.hypot(g["fwd"], g["left"]) <= GOTO_ARRIVE + 0.15:
                return "P2 the robot is already at the pointed place"
        if cmd == "STAND" and self.posture == "standing" and self.motion is None:
            return "P3 already standing"
        if cmd in ("STAND", "LIE DOWN") and now - self.posture_t < POSTURE_FLIP_S:
            # lying down and standing straight up again (or the reverse) within a few seconds: usually the hand
            # coming back after "lower" / "raise", not a new command
            return f"P4 posture changed {now - self.posture_t:.1f} s ago: not reversed so soon"
        return ""

    def _abort_reason(self, cmd):
        if self.protective_stop and self.world.person:
            return "S1 protective stop: a person entered the protective zone"
        if not self.context_checks:
            return ""
        w = self.world
        if cmd in MOTIONS:
            problem = self._operator_problem()
            if problem:
                return problem
            if not self.attentive() and not self.toggle:     # toggle: attention is needed to start, not to continue
                return "G2 operator looked away from the camera"
        if w.bystander:
            return "G2 gesture no longer addressed to the robot"
        if w.fault:
            return w.fault_reason or "G6 robot fault / low battery"
        if w.person:
            return "G3 person entered the protective zone"
        if w.obstacle and self.motion is not None and self.motion["vel"][0] > 0 and not self._detours(cmd):
            return "G4 obstacle in the path"
        if self.motion is not None and self._person_in_way(self.motion["vel"]):
            return "G3 a person is in the way"
        if self.motion is not None and not self._detours(cmd) and self._blocked_toward(self.motion["vel"]):
            return "G4 obstacle (or no sensor view) in the direction of travel"
        return ""

    def _hold(self, obs_cmd, conf, now, events):
        m = self.motion
        if not m:
            return
        reason = self._abort_reason(m["cmd"])
        if reason:
            events.append(self._ev(now, m["cmd"], 0.0, "ABORT", reason))
            self.motion = None
            return
        if m["cmd"] == "COME":                # guided: steer toward the operator, stop when arrived or lost
            vel, end = self._come_step(now)
            if end:
                events.append(self._ev(now, "COME", 0.0, "STOPPED", end))
                self.motion = None
                return
            m["vel"] = vel
            if self.toggle:
                m["last_seen"] = now
        if m["cmd"] in LATERAL:
            m["vel"] = self._lateral_vel(m["cmd"], now, m.get("world_dir"))
        if m["cmd"] == "GO THERE":
            vel, end = self._goto_step(now)
            if end:
                events.append(self._ev(now, "GO THERE", 0.0, "STOPPED", end))
                self.motion = None
                return
            m["vel"] = vel
        if (self.toggle or m["cmd"] == "GO THERE") and m.get("until") is None:
            if self.max_run and now - m["start"] > self.max_run:
                events.append(self._ev(now, m["cmd"], 0.0, "STOPPED", f"run-time limit of {self.max_run:.0f} s reached"))
                self.motion = None
            return                                  # toggle mode: no release by letting go of the gesture
        if m.get("until") is not None:       # a timed movement ends by itself, not by releasing a gesture
            if now >= m["until"]:
                events.append(self._ev(now, m["cmd"], 0.0, "STOPPED", "movement finished"))
                self.motion = None
            return
        if obs_cmd == m["cmd"] and conf >= self.tau_low:
            m["last_seen"] = now
        elif now - m["last_seen"] > self.hold_grace:
            events.append(self._ev(now, m["cmd"], 0.0, "STOPPED", "gesture released"))
            self.motion = None
            return
        if self.max_hold and now - m["start"] > self.max_hold:
            events.append(self._ev(now, m["cmd"], 0.0, "STOPPED", "maximum hold time reached"))
            self.motion = None

    # ------------------------------------------------------------ main update
    def update(self, obs_cmd, conf, now, frame_time=None, moving=False):
        """Call once per camera frame. frame_time = when the frame was captured (default: now).
        Returns a list of event dicts."""
        events = []
        self._now = now
        if self.none_below and obs_cmd is not None and conf < self.none_below:
            obs_cmd = None             # condition H: below HyperPalm's 85% the frame is "None" (no gesture at all)
        self._moving = moving          # obs_cmd comes from a moving-hand gesture (beckon, swipe, ...), not a held pose
        self._dead_reckon(now)
        self.frame_age = 0.0 if frame_time is None else max(0.0, now - frame_time)
        if self.state_checks:
            if self.frame_age > self.max_frame_age:
                # late frame: its gesture describes the past, so it is not used at all
                self.stale = True
                events += self._watchdog(now)
                self._input_guard(now, events)
                self._sync_state(now, events)
                return events
            self.stale = False
            self.last_fresh = now
            if self._timed_out:             # fresh frames are back: counting starts from zero
                self._timed_out = False
                self.cmd_run, self.none_run, self.prev_cmd = 0, 0, None
        if self.state_checks and obs_cmd == "STAND" and self.motion is not None:
            obs_cmd = "STOP"      # both palms raised while walking means "stop!" (a rule of B / C, not the baselines)
        events += self._watchdog(now)
        self._hold(obs_cmd, conf, now, events)

        if obs_cmd is not None and obs_cmd == self.prev_cmd:
            self.cmd_run += 1
        elif obs_cmd is not None:
            self.cmd_run = 1
        else:
            self.cmd_run = 0
        self.prev_cmd = obs_cmd
        self.none_run = self.none_run + 1 if (obs_cmd is None or conf < self.tau_low) else 0
        if self.none_run >= self.release_frames:
            self.latched = None  # hand released: the same gesture counts again
        self._sync_state(now, events)      # a stop caused by this frame
        self._release_check(now)

        if self.pending and now - self.pending["t"] >= self.confirm_window:
            events += self._recheck(obs_cmd, conf, now)

        if obs_cmd is not None and self.cmd_run == self.stable and self.latched != obs_cmd:
            events += self._on_settled(obs_cmd, conf, now)
        self._sync_state(now, events)
        return events

    def _recheck(self, obs_cmd, conf, now):
        """The confirmation wait is over: look at the gesture again."""
        cmd = self.pending["cmd"]
        moving = self.pending.get("moving")
        self.pending = None
        if moving:
            return [self._ev(now, cmd, 0.0, "EXPIRED", "gesture not repeated during the wait")]
        if obs_cmd != cmd:
            why = "gesture not shown when the wait ended" if obs_cmd is None \
                else "a different gesture was shown when the wait ended"
            return [self._ev(now, cmd, 0.0, "EXPIRED", why)]
        if self.cmd_run < self.stable:
            return [self._ev(now, cmd, conf, "EXPIRED", "gesture not steady when the wait ended")]
        if conf < self.confirm_min:
            return [self._ev(now, cmd, conf, "EXPIRED",
                             f"confidence too low at the re-check ({conf:.2f} < {self.confirm_min:.2f})")]
        self.latched = cmd
        return self._act(cmd, conf, now, "confirmed after wait")

    def _on_settled(self, cmd, conf, now):
        tier = "HIGH" if conf >= self.tau_high else ("MEDIUM" if conf >= self.tau_low else "LOW")
        if cmd == "STOP" and tier == "LOW" and conf >= min(self.tau_stop, self.tau_low):
            tier = "MEDIUM"           # STOP is accepted at a lower confidence (and never waits, see below)
        self.latched = cmd
        events = []
        if self.pending:
            if cmd == self.pending["cmd"]:
                if self.pending.get("moving") and tier != "LOW":
                    # a moving gesture cannot be "held" until the end of the wait: doing it AGAIN confirms it
                    self.pending = None
                    return self._act(cmd, conf, now, "confirmed: gesture repeated")
                return []   # same gesture again: the check at the end of the wait decides
            events.append(self._ev(now, self.pending["cmd"], 0.0, "EXPIRED",
                                   "a different gesture was shown"))
            self.pending = None
        if cmd == "OPERATOR" and not self.session_required:
            events.append(self._ev(now, cmd, conf, "IGNORED", "operator sessions are not enabled"))
            return events
        gate = self._gate(cmd) if tier != "LOW" else ""
        if gate:
            events.append(self._ev(now, cmd, conf, "REJECT", gate))
            return events
        if tier == "LOW":
            events.append(self._ev(now, cmd, conf, "IGNORED", "low confidence"))
        elif tier == "MEDIUM" and cmd != "STOP":      # STOP never waits: it acts at 0.70 or more
            self.pending = {"cmd": cmd, "t": now, "moving": self._moving}
            events.append(self._ev(now, cmd, conf, "ASK",
                                   "do the gesture again to confirm" if self._moving
                                   else "keep showing the gesture; re-check after the wait"))
        else:
            events += self._act(cmd, conf, now)
        return events

    # --------------------------------------------------------- other controls
    def reset_for_trial(self, now, posture="standing"):
        """Start an evaluation trial from a clean state (no motion, no pending request,
        nothing latched, no pacing delay). The world flags are set by the caller."""
        self.motion = None
        self.pending = None
        self.latched = None
        self.cmd_run = 0
        self.prev_cmd = None
        self.none_run = 0
        self.last_accept = -1e9
        self.estop_until = -1e9
        self.posture = posture
        self.last_present = now
        self._wd_halted = self._wd_lied = False
        self._timed_out, self.stale, self.last_fresh = False, False, None
        self.state, self.state_since, self.state_reason = "NEUTRAL", now, "trial reset"
        if self.session_required:
            self.session_active = True

    def emergency_stop(self, now):
        self.motion = None
        self.pending = None
        self.estop_until = now + 2.0
        self._set_state("STOPPED", now, "keyboard emergency stop")
        return [self._ev(now, "STOP", 1.0, "ESTOP", "keyboard emergency stop")]

    def velocity(self, now):
        """(vx, vy, wz, label) to send to the simulator right now."""
        if now < self.estop_until or self.motion is None or not self.input_ok(now):
            return 0.0, 0.0, 0.0, "STOP"
        if self.protective_stop and self.world.person:
            return 0.0, 0.0, 0.0, "STOP"          # S1: frozen, whatever the command and its direction
        vx, vy, wz = self.motion["vel"]
        if self.context_checks and self.world.obstacle and vx > 0:
            vx = 0.0          # G4 safety net: never forward into the corridor, whatever the planner wanted
        return vx, vy, wz, self.motion["cmd"]


####################################################################################################
# POINT TO PLACE: where on the floor the operator points (robot camera only)
####################################################################################################

#
# point-to-place - where on the floor is the operator pointing? (numpy only)
#
# One camera (the robot's) sees the operator's hand. From it we estimate
#   * where the hand is in space:  the hand's size in the image gives its distance (palm = about 9.5 cm),
#                                  its position in the image gives the direction
#   * where the finger points:     MediaPipe's hand_world_landmarks give a 3D direction (index MCP -> index tip)
# and intersect that ray with the floor (the camera is a known height above it). The result is a point in the
# ROBOT frame: forward / left of the camera, in metres. Everything is an estimate from one RGB camera: expect
# errors of several tens of centimetres at 2 m. The caller shows the point on the picture and asks to confirm.
#
# Conventions: the picture the program processes is MIRRORED (like a selfie); this module un-mirrors it.
# Camera axes: X right, Y down, Z forward. Robot frame: forward, left.
#

import math

import numpy as np

PALM_M = 0.095          # wrist -> middle finger base, adult hand


class PointCamera:
    def __init__(self, width=640, height=480, hfov_deg=60.0, height_m=0.33, pitch_deg=0.0):
        self.w, self.h = width, height
        self.f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        self.cx, self.cy = width / 2.0, height / 2.0
        self.height_m = height_m
        self.pitch = math.radians(pitch_deg)          # camera tilted DOWN by this much

    def to_level(self, v):
        """camera axes -> level axes (X right, Y down, Z forward, but horizontal)"""
        X, Y, Z = v
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([X, Y * c + Z * s, Z * c - Y * s])

    def from_level(self, v):
        X, Y, Z = v
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([X, Y * c - Z * s, Z * c + Y * s])

    def project(self, fwd, left):
        """Robot-frame floor point -> pixel in the SHOWN (mirrored) picture, or None if outside the picture."""
        P = self.from_level(np.array([-left, self.height_m, fwd]))
        if P[2] <= 0.05:
            return None
        u = self.cx + self.f * P[0] / P[2]
        v = self.cy + self.f * P[1] / P[2]
        u = self.w - u                                  # mirrored picture
        if 0 <= u < self.w and 0 <= v < self.h:
            return int(u), int(v)
        return None


def hand_depth(pts, cam):
    hs = float(np.linalg.norm(np.asarray(pts[9]) - np.asarray(pts[0])))
    return cam.f * PALM_M / hs if hs > 1e-6 else None


def pointing_target(pts, world, cam, face_depth=None, z_sign=1.0, down_elev=0.87, max_range=4.0, min_range=0.3,
                    side_reach=1.5):
    """pts: (21,2) landmark pixels in the shown (mirrored) picture; world: (21,3) hand world landmarks or None.
    Returns None or {"kind": "floor" | "direction" | "down", "fwd", "left", "dist", "bearing", "depth", "elev"}."""
    pts = np.asarray(pts, dtype=float)
    Z = hand_depth(pts, cam)
    if Z is None:
        return None
    if face_depth is not None:               # the hand is near the body: keep it within arm's reach of the face
        Z = min(max(Z, face_depth - 0.9), face_depth + 0.15)
    Z = max(Z, 0.3)
    u = cam.w - pts[5][0]                   # un-mirror
    v = pts[5][1]
    P = np.array([(u - cam.cx) / cam.f * Z, (v - cam.cy) / cam.f * Z, Z])
    if world is not None:
        w = np.asarray(world, dtype=float)
        d = w[8] - w[5]
        D = np.array([-d[0], d[1], z_sign * d[2]])          # un-mirror x
    else:                                                    # image-plane direction only
        d = pts[8] - pts[5]
        D = np.array([-d[0], d[1], 0.0])
    n = float(np.linalg.norm(D))
    if n < 1e-9:
        return None
    D = D / n
    Pl, Dl = cam.to_level(P), cam.to_level(D)
    elev = float(Dl[1])                                      # +1 = straight down
    out = {"depth": float(Z), "elev": elev}
    if elev >= down_elev:
        out.update(kind="down", fwd=float(Pl[2]), left=float(-Pl[0]))
    elif elev > 0.10:
        t = (cam.height_m - Pl[1]) / Dl[1]
        if t < 0:
            return None
        hit = Pl + t * Dl
        out.update(kind="floor", fwd=float(hit[2]), left=float(-hit[0]))
    else:                                                    # level or upward: a direction, not a place
        h = np.array([Dl[0], Dl[2]])
        hn = float(np.linalg.norm(h))
        if hn < 0.3:
            return None
        h = h / hn
        out.update(kind="direction", fwd=float(Pl[2] + side_reach * h[1]), left=float(-(Pl[0] + side_reach * h[0])))
    out["dist"] = math.hypot(out["fwd"], out["left"])
    out["bearing"] = math.atan2(out["left"], out["fwd"])
    if out["kind"] != "down" and not (min_range <= out["dist"] <= max_range):
        return None
    return out


def steady_target(history, spread=0.4):
    """Median of the recent targets if they agree (all within `spread` m of the median), else None."""
    if len(history) < 3:
        return None
    a = np.array([[h["fwd"], h["left"]] for h in history])
    med = np.median(a, axis=0)
    if np.max(np.linalg.norm(a - med, axis=1)) > spread:
        return None
    return float(med[0]), float(med[1])


# ------------------------------------------------------------------ synthetic scene (tests)
def synth_pointing(cam, hand_xyz, floor_fwd, floor_left, noise=0.0, rng=None):
    """Landmarks of a hand at camera-level position hand_xyz (X right, Y down, Z fwd; camera coords, level camera)
    pointing at a floor point. Returns (pts in the SHOWN picture, world landmarks)."""
    X, Y, Z = hand_xyz
    target = np.array([-floor_left, cam.height_m, floor_fwd])
    D = target - np.array(hand_xyz)
    D = D / np.linalg.norm(D)
    pts = np.zeros((21, 2))
    world = np.zeros((21, 3))
    def put(i, off_dir, dist):                       # a landmark `dist` m from the hand along off_dir
        p = np.array(hand_xyz) + off_dir * dist
        world[i] = (p - np.array(hand_xyz)) * np.array([-1.0, 1.0, 1.0])   # mirrored x as MediaPipe sees the shown picture
        u = cam.cx + cam.f * p[0] / p[2]
        v = cam.cy + cam.f * p[1] / p[2]
        pts[i] = (cam.w - u, v)
    # palm: wrist 0 and middle MCP 9 are PALM_M apart (perpendicular-ish to the view for a clean size estimate)
    up = np.array([0.0, -1.0, 0.0])
    put(0, up, -PALM_M / 2); put(9, up, PALM_M / 2)
    put(5, D, 0.0)                                   # index MCP at the hand position
    put(8, D, 0.09)                                  # index tip 9 cm along the finger
    return pts, world


####################################################################################################
# ATTENTION: head pose, eyes, face distance
####################################################################################################

#
# attention.py - is the operator looking at the camera?
#
# Uses the MediaPipe Face Landmarker output:
#   * the facial transformation matrix  -> head direction (yaw = left/right,
#     pitch = up/down) relative to the camera
#   * the eye blendshapes (eyeLookIn/Out/Up/Down, left and right) -> how far the
#     eyes are turned away from straight ahead
#
# The operator counts as "looking at the camera" when the head is within
# yaw_max / pitch_max degrees of facing the camera AND (optionally) no eye
# blendshape is above eye_max. The thresholds are starting values: the on-screen
# panel prints the live numbers so you can tune them for your camera.
#
# Only numpy is used here, so it can be tested without a camera.
#

import numpy as np

EYE_KEYS = ("eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
            "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight")


def head_angles(matrix):
    """(yaw, pitch) in degrees of the direction the face points, measured from
    the camera axis; 0, 0 = facing the camera. Signs are not important here, only
    the size of the angles (abs(z) makes it independent of the z-axis sign)."""
    M = np.asarray(matrix, dtype=float)
    f = M[:3, 2]
    n = np.linalg.norm(f)
    if n < 1e-9:
        return None
    f = f / n
    z = max(abs(f[2]), 1e-6)
    return float(np.degrees(np.arctan2(f[0], z))), float(np.degrees(np.arctan2(f[1], z)))


def face_distance_m(matrix, scale=1.0):
    """Rough distance from the camera to the face in metres. The translation part of
    the facial transformation matrix is in centimetres for an average-size face, so
    this is only approximate; use `scale` to calibrate it against a tape measure."""
    t = np.asarray(matrix, dtype=float)[:3, 3]
    return float(np.linalg.norm(t)) / 100.0 * float(scale)


class StreamReader:
    """Reads a network camera (the robot's MJPEG stream) in a thread and always hands out the NEWEST
    frame, so a slow network never builds up a queue of old pictures. `frame_time` is when the
    newest frame arrived on this computer (used by the stale-frame rule)."""

    def __init__(self, url):
        import threading
        self.url = url
        self.cap = cv2.VideoCapture(url)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._frame, self.frame_time, self._seen = None, 0.0, 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def isOpened(self):
        return self.cap.isOpened()

    def _run(self):
        fails = 0
        while not self._stop:
            ok, fr = self.cap.read()
            if ok and fr is not None:
                fails = 0
                with self._lock:
                    self._frame, self.frame_time = fr, time.time()
            else:
                fails += 1
                time.sleep(0.05)
                if fails > 40:                      # stream died: try to reconnect
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.url)
                    fails = 0

    def read(self):
        """(ok, frame): ok is False when no NEW frame has arrived for 0.2 s."""
        end = time.time() + 0.2
        while time.time() < end:
            with self._lock:
                if self._frame is not None and self.frame_time > self._seen:
                    self._seen = self.frame_time
                    return True, self._frame.copy()
            time.sleep(0.005)
        return False, None

    def release(self):
        self._stop = True
        self._th.join(timeout=1)
        self.cap.release()


NICE_NAME = {"MOVE LEFT": "move left", "MOVE RIGHT": "move right", "STEP LEFT": "take a step left",
             "STEP RIGHT": "take a step right", "SPIN LEFT": "turn around to the left",
             "SPIN RIGHT": "turn around to the right", "GREET": "say hello", "FORWARD": "walk forward", "COME": "come to you", "GO THERE": "go to the place you pointed at", "TURN LEFT": "turn left",
             "TURN RIGHT": "turn right", "STAND": "stand up", "LIE DOWN": "lie down",
             "OPERATOR": "start an operator session", "STOP": "stop"}


def voice_phrase(e, level="safety"):
    """What the robot says for a decision event ("" = say nothing).
    level "confirm": only the confirmation question (and its cancellation).
    level "safety":  also the reasons a safety rule stopped or blocked a movement."""
    d, c, r = e.get("decision", ""), e.get("command", ""), e.get("reason", "") or ""
    if d == "ASK":
        if "again" in r:
            return f"Do you want me to {NICE_NAME.get(c, c.lower())}? Do the gesture again."
        return f"Do you want me to {NICE_NAME.get(c, c.lower())}? Keep showing the gesture."
    if d == "EXPIRED":
        return "Okay, cancelled."
    if d == "EXECUTE" and c == "GREET":
        return "Hello!"
    if d == "STOPPED" and c == "GO THERE" and r.startswith("arrived"):
        return "I am there."
    if d == "STOPPED" and c == "COME":
        if r.startswith("arrived"):
            return "I am here."
        if r.startswith("operator lost"):
            return "I cannot see you."
    if level != "safety":
        return ""
    if d in ("ABORT", "REJECT") and (c in MOTIONS or c in ("STAND", "LIE DOWN")):
        if r.startswith("G5"):
            return "Point at the floor where you want me to go."
        if r.startswith("P1"):
            return "I am already here."
        if r.startswith("P2"):
            return "I am already there."
        if r.startswith("G3"):
            return "Someone is too close to me."
        if r.startswith("G4"):
            return "Something is in my way."
        if r.startswith("G6"):
            return "I cannot move right now."
        if d == "ABORT" and r.startswith("G2"):
            return "I lost you. Stopping."
    if d == "WATCHDOG":
        return "I cannot see an operator. Stopping."
    return ""


class Speaker:
    """Says short sentences without ever blocking the control loop. mode: "robot" (the Yanshee's own
    speech through YanAPI.start_voice_tts), "laptop" (macOS `say`) or "off". The same sentence is not
    repeated within `min_repeat` seconds, and at most two sentences wait in line."""

    def __init__(self, mode="off", api=None, min_repeat=4.0):
        import queue
        import threading
        self.mode, self.api, self.min_repeat = mode, api, min_repeat
        self.last, self.spoken, self.errors = {}, deque(maxlen=200), 0
        self._q = queue.Queue(maxsize=2)
        self._stop = False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def say(self, text, now=None):
        if not text or self.mode == "off":
            return False
        now = time.time() if now is None else now
        if now - self.last.get(text, -1e9) < self.min_repeat:
            return False
        self.last[text] = now
        self.spoken.append(text)
        try:
            self._q.put_nowait(text)
        except Exception:
            pass
        return True

    def _run(self):
        import subprocess
        while not self._stop:
            try:
                text = self._q.get(timeout=0.2)
            except Exception:
                continue
            try:
                if self.mode == "laptop":
                    subprocess.run(["say", text], timeout=20)
                elif self.mode == "robot" and self.api is not None:
                    res = self.api.start_voice_tts(text, False)
                    if isinstance(res, dict) and res.get("code") not in (None, 0):
                        raise RuntimeError(str(res))
            except Exception as exc:
                self.errors += 1
                if self.errors <= 3:
                    print(f"[voice] could not speak ({self.mode}): {exc}")

    def close(self):
        self._stop = True


def surround_status(faces, t_frame, now, zone_m, max_age=1.0):
    """Pure decision for the surroundings camera. faces = distances (m) of every face the robot camera
    sees; t_frame = when the newest frame was processed. Returns (fresh, person_in_zone, nearest)."""
    fresh = t_frame is not None and (now - t_frame) <= max_age
    if not fresh:
        return False, False, None
    nearest = min(faces) if faces else None
    return True, (nearest is not None and nearest <= zone_m), nearest


class SurroundWatcher:
    """Option 3: the robot's camera is used ONLY for the surroundings. A thread runs the face detector on
    the robot's video and publishes how far away every face is. Gestures never come from this camera."""

    def __init__(self, url, scale=1.0, max_faces=5, fov_deg=60.0):
        import threading
        self.reader = StreamReader(url)
        self.scale, self.max_faces = scale, max_faces
        self.fov = math.radians(fov_deg)       # horizontal field of view of the robot camera
        self.faces, self.bearings, self.t_frame, self.frames, self.error = [], [], None, 0, ""
        self._stop = False
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def isOpened(self):
        return self.reader.isOpened()

    def _run(self):
        try:
            ensure_face_model()
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
                running_mode=vision.RunningMode.VIDEO, num_faces=self.max_faces,
                output_face_blendshapes=False, output_facial_transformation_matrixes=True)
            t0, last_ts = time.time(), -1
            with vision.FaceLandmarker.create_from_options(opts) as lm:
                while not self._stop:
                    ok, fr = self.reader.read()
                    if not ok:
                        continue
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    ts = max(last_ts + 1, int((time.time() - t0) * 1000))
                    last_ts = ts
                    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                    d = [face_distance_m(M, self.scale) for M in (res.facial_transformation_matrixes or [])]
                    # bearing of each face: positive = to the left of the robot (image left of centre)
                    b = [(0.5 - float(np.mean([p.x for p in f]))) * self.fov for f in (res.face_landmarks or [])]
                    self.bearings = b if len(b) == len(d) else [0.0] * len(d)
                    self.faces, self.t_frame = d, time.time()
                    self.frames += 1
        except Exception as exc:
            self.error = repr(exc)
            print(f"[surround] camera thread stopped: {exc}")

    def status(self, zone_m, now=None, max_age=1.0):
        now = time.time() if now is None else now
        return surround_status(list(self.faces), self.t_frame, now, zone_m, max_age)

    def close(self):
        self._stop = True
        self.reader.release()


PANEL_W = 270


def draw_panel(height, buttons, x_offset, footer=()):
    """The column of buttons next to the camera image. buttons: dicts with id, label, kind
    ("toggle" | "action" | "danger"), on, enabled. Returns (image, hit rectangles in window coordinates)."""
    p = np.full((height, PANEL_W, 3), 38, np.uint8)
    cv2.putText(p, "CONTROLS  (click)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    y, rects = 38, []
    for b in buttons:
        x0, y0, x1, y1 = 10, y, PANEL_W - 10, y + 32
        kind, enabled = b.get("kind", "action"), b.get("enabled", True)
        if not enabled:
            col, txt = (62, 62, 62), (130, 130, 130)
        elif kind == "danger":
            col, txt = (40, 40, 200), (255, 255, 255)
        elif kind == "toggle":
            col, txt = ((60, 150, 60) if b.get("on") else (95, 95, 95)), (255, 255, 255)
        else:
            col, txt = (150, 110, 40), (255, 255, 255)
        cv2.rectangle(p, (x0, y0), (x1, y1), col, -1)
        label = b["label"] + (f": {'ON' if b.get('on') else 'off'}" if kind == "toggle" else "")
        cv2.putText(p, label, (x0 + 8, y0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, txt, 1, cv2.LINE_AA)
        rects.append({"id": b["id"], "enabled": enabled, "x0": x0 + x_offset, "y0": y0,
                      "x1": x1 + x_offset, "y1": y1})
        y += 38
    y += 6
    for ln in footer:
        cv2.putText(p, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)
        y += 18
    return p, rects


def load_settings(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def save_settings(path, data):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1))
    except Exception:
        pass


def _clip01(x):
    return max(0.0, min(1.0, float(x)))


def face_box(landmarks, w, h, expand=0.15):
    """Pixel box (x0, y0, x1, y1) around a face's landmarks, grown by `expand` of its size on every side."""
    xs = [p.x * w for p in landmarks]
    ys = [p.y * h for p in landmarks]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    ex, ey = expand * (x1 - x0), expand * (y1 - y0)
    return x0 - ex, y0 - ey, x1 + ex, y1 + ey


def hand_on_face(pts, boxes, frac=0.25):
    """True when at least `frac` of the hand's box lies inside a face box: a hand touching / resting on the face
    (scratching, chin on hand, fixing glasses) is not a gesture for the robot."""
    pts = np.asarray(pts, dtype=float)
    hx0, hy0 = pts.min(axis=0)
    hx1, hy1 = pts.max(axis=0)
    area = max(1e-6, (hx1 - hx0) * (hy1 - hy0))
    for (fx0, fy0, fx1, fy1) in boxes:
        ix = max(0.0, min(hx1, fx1) - max(hx0, fx0))
        iy = max(0.0, min(hy1, fy1) - max(hy0, fy0))
        if ix * iy / area >= frac:
            return True
    return False


# ---- object in the hand (O1): a hand holding a phone, bottle, cup ... is busy, not giving a command
OBJECT_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/latest/"
                    "efficientdet_lite0.tflite")
OBJECT_MODEL_PATH = "efficientdet_lite0.tflite"
# COCO objects that are held in one hand (MediaPipe EfficientDet-Lite0 label names)
HOLDABLE = ("cell phone", "bottle", "cup", "wine glass", "remote", "book", "scissors", "knife", "fork", "spoon",
            "mouse", "toothbrush", "hair drier", "banana", "apple", "orange", "sandwich", "donut", "hot dog",
            "umbrella", "handbag", "sports ball", "teddy bear", "keyboard", "laptop")


def ensure_object_model():
    if Path(OBJECT_MODEL_PATH).exists():
        return True
    import urllib.request
    print(f"Downloading the object detector to {OBJECT_MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(OBJECT_MODEL_URL, OBJECT_MODEL_PATH)
        return True
    except Exception as exc:
        print(f"WARNING: could not download the object detector ({exc}); the object-in-hand check is off")
        return False


def hand_holding(pts, objects, grow=0.2, frac=0.3):
    """Name of an object the hand is holding, or None. objects: [(x0, y0, x1, y1, name, score)] in pixels.
    Holding = the object box and the (slightly grown) hand box overlap by `frac` of the smaller box."""
    pts = np.asarray(pts, dtype=float)
    hx0, hy0 = pts.min(axis=0)
    hx1, hy1 = pts.max(axis=0)
    gx, gy = grow * (hx1 - hx0), grow * (hy1 - hy0)
    hx0, hy0, hx1, hy1 = hx0 - gx, hy0 - gy, hx1 + gx, hy1 + gy
    ha = max(1e-6, (hx1 - hx0) * (hy1 - hy0))
    best = None
    for (ox0, oy0, ox1, oy1, name, score) in objects:
        ix = max(0.0, min(hx1, ox1) - max(hx0, ox0))
        iy = max(0.0, min(hy1, oy1) - max(hy0, oy0))
        oa = max(1e-6, (ox1 - ox0) * (oy1 - oy0))
        if ix * iy / min(ha, oa) >= frac and (best is None or score > best[1]):
            best = (name, score)
    return best[0] if best else None


def intent_frame(hand_data, face_box_px, att, n_faces, op_found, decider, now, w, h):
    """One frame of features for the intent model (names: collect.intent_frame_names()).
    hand_data: {"Left"/"Right": (pts 21x2 px, 6 classifier probabilities, on_face, holding)}.
    Hand points are relative to the operator's face centre in face widths (a stable scale: the hand's own size
    jumps with its pose); without a face, relative to the picture centre in 0.12 picture widths."""
    if face_box_px is not None:
        fx0, fy0, fx1, fy1 = face_box_px
        cx, cy, fw = (fx0 + fx1) / 2, (fy0 + fy1) / 2, max(1.0, fx1 - fx0)
    else:
        cx, cy, fw = w / 2, h / 2, 0.12 * w
    out = []
    for name in ("Left", "Right"):
        d = hand_data.get(name)
        if d is None:
            out += [0.0] * (1 + 2 * len(INTENT_KEYPOINTS) + len(CLASSES) + 2)
            continue
        pts, probs, on_face, holding = d
        out.append(1.0)
        for k in INTENT_KEYPOINTS:
            out += [(pts[k][0] - cx) / fw, (pts[k][1] - cy) / fw]
        out += [float(v) for v in probs] + [float(on_face), float(holding)]
    yaw, pitch, eye = att.get("yaw"), att.get("pitch"), att.get("eye")
    out += [float(face_box_px is not None), cx / w, cy / h, fw / w,
            (yaw or 0.0) / 45.0, (pitch or 0.0) / 45.0, float(eye or 0.0), float(bool(att.get("ok"))),
            min(n_faces, 3) / 3.0, float(bool(op_found))]
    m = decider.motion["cmd"] if decider.motion else None
    out += [float(decider.posture == "lying"), float(m is not None)] + [float(m == c) for c in INTENT_MOTIONS]
    out += [float(decider.state == "STOPPED"), min(10.0, now - decider.last_accept) / 10.0]
    return out


def hand_owner(pts, boxes, reach=2.8, size_ratio=(0.25, 1.6)):
    """Which face (index into boxes) a hand belongs to, or None. The palm must be within reach of the face
    (`reach` face widths to the side, from 2 face heights above to 4.5 below its centre) and of a matching size:
    the palm length (wrist -> middle finger base) is about half a face-box width at the same distance, so a much
    smaller / bigger hand belongs to someone further away / nearer. Of the faces that fit, the closest wins."""
    P = np.asarray(pts, dtype=float)
    palm = P[[0, 5, 9, 13, 17]].mean(axis=0)
    hs = float(np.linalg.norm(P[9] - P[0]))
    best, best_d = None, 1e9
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        fw, fh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
        if not (size_ratio[0] <= hs / fw <= size_ratio[1]):
            continue
        dx = (palm[0] - (x0 + x1) / 2) / fw
        dy = (palm[1] - (y0 + y1) / 2) / fh
        if abs(dx) > reach or dy < -2.0 or dy > 4.5:
            continue
        d = math.hypot(dx, 0.6 * dy)
        if d < best_d:
            best, best_d = i, d
    return best


def operator_crop(box, w, h, prev=None, side=3.0, up=2.5, down=5.0):
    """Pixel region (x0, y0, x1, y1) that the operator's hands can reach: `side` face widths left and right of the
    face, `up` face heights above, `down` below. Kept unchanged while the face stays well inside the previous region
    and about the same size, so the hand tracker can follow the hand from frame to frame."""
    x0, y0, x1, y1 = box
    fw, fh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    new = (int(max(0, cx - side * fw)), int(max(0, cy - up * fh)),
           int(min(w, cx + side * fw)), int(min(h, cy + down * fh)))
    if prev is not None:
        px0, py0, px1, py1 = prev
        pw, nw = max(1, px1 - px0), max(1, new[2] - new[0])
        inside = (px0 + 0.3 * pw <= cx <= px1 - 0.3 * pw) and (py0 <= cy <= py1)
        if inside and 0.8 <= nw / pw <= 1.25:
            return prev
    if new[2] - new[0] < 64 or new[3] - new[1] < 64:
        return None
    return new


class _Lm:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _HandResult:
    def __init__(self, lms, handed, world):
        self.hand_landmarks, self.handedness, self.hand_world_landmarks = lms, handed, world


def crop_result_to_frame(res, crop, w, h):
    """Hand landmarks found in a crop -> normalised coordinates of the whole picture (world landmarks are metric
    and need no change)."""
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    lms = [[_Lm((p.x * cw + x0) / w, (p.y * ch + y0) / h, p.z * cw / w) for p in hand]
           for hand in (res.hand_landmarks or [])]
    return _HandResult(lms, list(res.handedness or []), list(getattr(res, "hand_world_landmarks", None) or []))


# ---- body first, then the hand (MediaPipe Holistic's idea): when the hand detector loses a hand, find the arm with
# the pose model (a big target, found even when the hand is small, blurred or its palm is turned away - a finger
# pointed at the camera), cut out a box around the wrist, enlarge it and look for the hand there.
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/"
                  "latest/pose_landmarker_lite.task")
POSE_MODEL_PATH = "pose_landmarker_lite.task"
POSE_ARMS = ((15, 13, 19, 17), (16, 14, 20, 18))      # (wrist, elbow, index, pinky): left arm, right arm


def ensure_pose_model():
    if Path(POSE_MODEL_PATH).exists():
        return True
    import urllib.request
    print(f"Downloading the pose model to {POSE_MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
        return True
    except Exception as exc:
        print(f"WARNING: could not download the pose model ({exc}); the body-first hand search is off")
        return False


def hand_box_from_arm(wr, el, ix, pk, w, h, min_side=32.0):
    """Square box (x0, y0, x1, y1) around the hand from pose points in pixels (wrist, elbow, index, pinky)."""
    wr, el, ix, pk = (np.asarray(v, float) for v in (wr, el, ix, pk))
    m = (ix + pk) / 2.0
    c = wr + 0.6 * (m - wr)
    side = max(3.2 * float(np.linalg.norm(m - wr)), 0.8 * float(np.linalg.norm(el - wr)), min_side)
    x0, y0 = int(max(0, c[0] - side / 2)), int(max(0, c[1] - side / 2))
    x1, y1 = int(min(w, c[0] + side / 2)), int(min(h, c[1] + side / 2))
    return (x0, y0, x1, y1) if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def pose_hand_rescue(rgb, region, have_wrists, pose_lm, hand_lm, w, h, enlarge=256):
    """Hands found by the body-first search that the normal search missed: [(landmarks normalised to the whole
    picture, handedness, world landmarks)]. region = (x0, y0, x1, y1) part of the picture to look for the person in
    (the operator's area) or None; have_wrists = wrist pixels of hands already found."""
    import mediapipe as _mp
    x0, y0, x1, y1 = region if region else (0, 0, w, h)
    sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    pr = pose_lm.detect(_mp.Image(image_format=_mp.ImageFormat.SRGB, data=sub))
    if not pr.pose_landmarks:
        return []
    P = pr.pose_landmarks[0]
    sw, sh = x1 - x0, y1 - y0
    px = lambda i: (P[i].x * sw + x0, P[i].y * sh + y0)
    out = []
    for wi, ei, ii, ki in POSE_ARMS:
        if min(getattr(P[j], "visibility", 1.0) or 0.0 for j in (wi, ii, ki)) < 0.3:
            continue
        wr = px(wi)
        box = hand_box_from_arm(wr, px(ei), px(ii), px(ki), w, h)
        if box is None:
            continue
        side = box[2] - box[0]
        if any(np.hypot(wr[0] - a, wr[1] - b) < 0.6 * side for a, b in have_wrists):
            continue                                        # this hand was found already
        bx0, by0, bx1, by1 = box
        crop = rgb[by0:by1, bx0:bx1]
        k = enlarge / max(crop.shape[:2])
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
        hr = hand_lm.detect(_mp.Image(image_format=_mp.ImageFormat.SRGB, data=np.ascontiguousarray(big)))
        if not hr.hand_landmarks:
            continue
        r2 = crop_result_to_frame(hr, box, w, h)
        out.append((r2.hand_landmarks[0], r2.handedness[0] if r2.handedness else [],
                    r2.hand_world_landmarks[0] if r2.hand_world_landmarks else None))
    return out


class OperatorTracker:
    """Picks THE operator among several people and keeps them: the same face (followed from frame to frame by its
    position) stays the operator while it is in view; a new operator is chosen only when the old one has been gone
    for `grace` seconds - then the nearest person in the working band who looks at the camera (or, if nobody
    looks, the nearest in the band). Only the operator's hands give commands; everyone else is ignored."""

    def __init__(self, grace=1.5):
        self.grace = grace
        self.box, self.t = None, -1e9

    def reset(self):
        self.box, self.t = None, -1e9

    def choose(self, cands, now):
        """cands: [(index, distance m, box, looking)] of faces in the working band. Returns an index or None."""
        if not cands:
            return None
        if self.box is not None and now - self.t <= self.grace:
            bx = ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)
            bw = max(1e-6, self.box[2] - self.box[0])
            near = [(math.hypot((c[2][0] + c[2][2]) / 2 - bx[0], (c[2][1] + c[2][3]) / 2 - bx[1]) / bw, c)
                    for c in cands]
            dmin, c = min(near, key=lambda z: z[0])
            if dmin <= 1.0:                       # the same person (moved less than a face width)
                self.box, self.t = c[2], now
                return c[0]
            return None                           # the operator is briefly hidden: nobody else takes over yet
        looking = [c for c in cands if c[3]] or cands
        c = min(looking, key=lambda z: z[1])
        self.box, self.t = c[2], now
        return c[0]


def finger_shape(pts, world=None):
    """One finger out (the index), the middle, ring and little fingers curled - in ANY direction, also pointing
    straight at the camera, where the index looks short in the picture: then its 3D length from MediaPipe's
    world landmarks (metres) shows it is stretched. Used for the finger-circle turn."""
    P = np.asarray(pts, dtype=float)
    def d(i):
        return float(np.linalg.norm(P[i] - P[0]))
    curled = all(d(t) / max(d(pp), 1e-6) < 1.10 for t, pp in ((12, 10), (16, 14), (20, 18)))
    if not curled:
        return False
    if d(8) / max(d(6), 1e-6) >= 1.10 and float(np.linalg.norm(P[8] - P[5])) / max(d(9), 1e-6) >= 0.5:
        return True                                     # index visibly stretched in the picture
    if world is not None:
        # pointed at the camera the index looks short; MediaPipe's 3D estimate of its length is unreliable along
        # the view direction, so only a clearly curled index (tip near its base also in 3D) is rejected
        W = np.asarray(world, dtype=float)
        return float(np.linalg.norm(W[8] - W[5])) >= 0.035
    return True                                         # no 3D information: the other three fingers decide


def pointing_from_points(pts):
    """One finger pointing, in ANY direction (works for a hand turned sideways or down, which the
    classifier was not trained on). pts: 21 hand landmarks in pixels. The index finger must be
    stretched (its tip farther from the wrist than its middle joint), the middle, ring and little
    fingers must be curled, and the finger must not point at the camera (it must look long enough).
    Returns {"dir": up|down|left|right, "angle": degrees, "conf": 0.55..0.99, "scores": ...} or None.
    The direction is the way the finger points ON THE SCREEN (the image is mirrored, so it is the
    operator's own left and right). conf falls to the LOW band when the finger is bent, when the
    other fingers are half open, or when it points near the boundary between two directions."""
    pts = np.asarray(pts, dtype=float)
    size = float(np.linalg.norm(pts[9] - pts[0]))
    if size < 1e-6:
        return None

    def d(i):
        return float(np.linalg.norm(pts[i] - pts[0]))
    r_idx = d(8) / max(d(6), 1e-6)
    curls = [d(t) / max(d(p), 1e-6) for t, p in ((12, 10), (16, 14), (20, 18))]
    length = float(np.linalg.norm(pts[8] - pts[5])) / size
    ext = _clip01((r_idx - 1.10) / 0.20)
    curl = _clip01((1.10 - max(curls)) / 0.15)
    ln = _clip01((length - 0.5) / 0.3)
    v = pts[8] - pts[5]
    ang = float(np.degrees(np.arctan2(-v[1], v[0])))        # 0 = right, 90 = up (screen y points down)
    centers = {"right": 0.0, "up": 90.0, "left": 180.0, "down": -90.0}
    diff = {k: abs((ang - c + 180.0) % 360.0 - 180.0) for k, c in centers.items()}
    dirn = min(diff, key=diff.get)
    dsc = _clip01((45.0 - diff[dirn]) / 10.0)
    q = min(ext, curl, ln, dsc)
    if q < 0.15:
        return None
    return {"dir": dirn, "angle": ang, "conf": round(0.55 + 0.44 * q, 3),
            "scores": (round(ext, 2), round(curl, 2), round(ln, 2), round(dsc, 2))}


class DynamicTracker:
    """Moving-hand gestures from the path of the palm centre. Positions are in hand sizes (so the
    thresholds do not depend on the distance to the camera), x to the right and y UP, with time in
    seconds. detect() returns {"name", "conf"} or None, one gesture at a time:

        circle_cw / circle_ccw  a closed loop of 300 degrees or more
        wave                    three or more left-right reversals, mostly horizontal, 1.2 hand sizes wide
        swipe_*                 a fast straight flick of 2 hand sizes or more that starts from rest
    A gesture is followed by a cooldown, so the return stroke of a flick is not read as a second flick."""

    def __init__(self, window=1.8, cooldown=1.2, swipe_len=2.0, swipe_speed=3.0, min_r=0.7,
                 kinds=("circle", "wave", "swipe"), min_turn=300.0):
        self.window, self.cooldown = window, cooldown
        self.min_r, self.kinds = min_r, tuple(kinds)   # smallest circle radius (hand sizes); gestures looked for
        self.min_turn = min_turn                        # degrees a path must go round to be a circle
        self.swipe_len, self.swipe_speed = swipe_len, swipe_speed
        self.tr, self.cool_until, self.last = {}, 0.0, None
        self.need_rest = False

    def push(self, name, t, x, y, scale=1.0):
        """x, y in any unit; `scale` = the hand size in that unit at this frame. All measures use the MEDIAN hand
        size of the window, not each frame's own: the hand's apparent size jumps when a finger points at the
        camera (foreshortening), and dividing each point by its own size bent a round circle out of shape."""
        q = self.tr.setdefault(name, deque())
        q.append((float(t), float(x), float(y), max(1e-6, float(scale))))
        while q and t - q[0][0] > self.window:
            q.popleft()

    def _norm(self, q):
        if not q:
            return []
        s = float(np.median([p[3] for p in q]))
        return [(p[0], p[1] / s, p[2] / s) for p in q]

    def clear(self, name=None):
        if name is None:
            self.tr.clear()
        else:
            self.tr.pop(name, None)

    def circle_progress(self, name):
        """How far round (degrees) the current path of this hand has gone - for on-screen feedback."""
        q = self.tr.get(name)
        if not q or len(q) < 6:
            return 0.0
        pts = self._trim_rest(self._norm(q))
        if len(pts) < 6:
            return 0.0
        xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
        ang = np.unwrap(np.arctan2(ys - ys.mean(), xs - xs.mean()))
        return float(abs(np.degrees(ang[-1] - ang[0])))

    def recent_path(self, name, span=0.5):
        """Path length (hand sizes) of the last `span` seconds: is this hand drawing something right now?"""
        q = self.tr.get(name)
        if not q:
            return 0.0
        q = self._norm(q)
        pts = [p for p in q if q[-1][0] - p[0] <= span]
        return self._path(pts)

    def extent(self, name, span=0.3):
        """Largest x / y range (hand sizes) of this hand's point over the last `span` seconds. Small = held still.
        Returns None when there is too little history to judge (the caller then waits)."""
        q = self.tr.get(name)
        if not q or q[-1][0] - q[0][0] < 0.6 * span:
            return None
        q = self._norm(q)
        pts = [p for p in q if q[-1][0] - p[0] <= span]
        if len(pts) < 3:
            return None
        xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
        return float(max(max(xs) - min(xs), max(ys) - min(ys)))

    def speed(self, name, span=0.3):
        """Net hand speed (hand sizes per second) over the last `span` seconds; the net displacement
        is used so that landmark jitter around a still hand does not count as movement."""
        q = self.tr.get(name)
        if not q or len(q) < 2:
            return 0.0
        q = self._norm(q)
        t1 = q[-1][0]
        old = next((p for p in q if t1 - p[0] <= span), q[-1])
        dt = t1 - old[0]
        if dt < 0.08:
            return 0.0
        return float(np.hypot(q[-1][1] - old[1], q[-1][2] - old[2]) / dt)

    @staticmethod
    def _path(pts):
        return float(sum(np.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(pts, pts[1:])))

    @staticmethod
    def _trim_rest(pts, step=0.06):
        """Drop the still lead-in, so a circle is judged on the part of the path where the hand moved."""
        for i in range(1, len(pts)):
            if np.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]) > step:
                return pts[max(0, i - 1):]
        return pts[-2:]

    def _circle(self, pts):
        pts = self._trim_rest(pts)
        if len(pts) < 10 or pts[-1][0] - pts[0][0] < 0.8:
            return None
        xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
        cx, cy = xs.mean(), ys.mean()
        r = np.hypot(xs - cx, ys - cy)
        if not (self.min_r <= r.mean() <= 5.0) or r.std() / r.mean() > 0.4:
            return None
        ang = np.unwrap(np.arctan2(ys - cy, xs - cx))
        total = float(np.degrees(ang[-1] - ang[0]))
        steps = np.diff(ang)
        same = float(np.mean(np.sign(steps) == np.sign(total))) if abs(total) > 1 else 0.0
        if abs(total) < self.min_turn or same < 0.8:
            return None
        q = min(_clip01((abs(total) - self.min_turn) / 60.0), _clip01((0.4 - r.std() / r.mean()) / 0.15))
        return ("circle_ccw" if total > 0 else "circle_cw"), q

    def _wave(self, pts):
        pts = [p for p in pts if pts[-1][0] - p[0] <= 1.2]
        if len(pts) < 8 or pts[-1][0] - pts[0][0] < 0.9:
            return None
        xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
        xr, yr = xs.max() - xs.min(), ys.max() - ys.min()
        if xr < 1.2 or yr > 0.7 * xr:
            return None
        turns, direction, ext = 0, 0, xs[0]
        for x in xs[1:]:
            if direction >= 0 and x < ext - 0.4:
                turns += 1 if direction != 0 else 0
                direction, ext = -1, x
            elif direction <= 0 and x > ext + 0.4:
                turns += 1 if direction != 0 else 0
                direction, ext = 1, x
            elif (direction >= 0 and x > ext) or (direction <= 0 and x < ext):
                ext = x
            if direction == 0:
                direction = 1 if x > xs[0] else -1
        if turns < 3:
            return None
        return "wave", min(_clip01((turns - 2) / 2.0), _clip01((xr - 1.2) / 0.8))

    def wave_live(self, name, span=1.8, amp=0.3, min_rev=2):
        """Live 'hello' wave (the operator-session gesture): side to side, at least `min_rev` direction changes of
        `amp` hand sizes within `span` s, mostly sideways. Kinder than _wave (3 changes of 0.4 hand sizes in
        1.2 s, palm travel >= 1.2 hand sizes), which a natural wrist wave seldom reaches."""
        q = self.tr.get(name)
        if not q:
            return False
        pts = [p for p in self._norm(q) if q[-1][0] - p[0] <= span]
        if len(pts) < 6 or pts[-1][0] - pts[0][0] < 0.6:
            return False
        xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
        xr, yr = xs.max() - xs.min(), ys.max() - ys.min()
        if xr < 0.7 or yr > 0.8 * xr:
            return False
        rev, direction, ext = 0, 0, xs[0]
        for x in xs[1:]:
            if direction == 0:
                if abs(x - ext) >= amp:
                    direction, ext = (1 if x > ext else -1), x
                continue
            if (direction > 0 and x > ext) or (direction < 0 and x < ext):
                ext = x
            elif abs(x - ext) >= amp:
                rev += 1
                direction, ext = -direction, x
        return rev >= min_rev

    def _swipe(self, pts):
        t1 = pts[-1][0]
        recent = [p for p in pts if t1 - p[0] <= 0.5]
        before = [p for p in pts if 0.5 < t1 - p[0] <= 1.0]
        if len(recent) < 4 or recent[-1][0] - recent[0][0] < 0.15:
            return None
        if len(before) >= 2 and self._path(before) > 1.0:      # no flick from the middle of a wave/circle
            return None
        dx, dy = recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2]
        disp = float(np.hypot(dx, dy))
        dur = recent[-1][0] - recent[0][0]
        L = self._path(recent)
        if disp < self.swipe_len or disp / dur < self.swipe_speed or disp / max(L, 1e-6) < 0.85:
            return None
        if abs(dx) >= 2.5 * abs(dy):
            name = "swipe_right" if dx > 0 else "swipe_left"
        elif abs(dy) >= 2.5 * abs(dx):
            name = "swipe_up" if dy > 0 else "swipe_down"
        else:
            return None
        return name, min(_clip01((disp - self.swipe_len) / 1.0), _clip01((disp / dur - self.swipe_speed) / 2.0))

    def _resting(self, pts, span=0.35):
        recent = [p for p in pts if pts[-1][0] - p[0] <= span]
        return len(recent) >= 3 and self._path(recent) < 0.3

    def detect(self, now):
        if now < self.cool_until:
            return None
        for name, q in self.tr.items():
            pts = self._norm(q)
            if len(pts) < 4:
                continue
            if self.need_rest:                 # after a gesture the hand must come to rest first
                if self._resting(pts):
                    self.need_rest = False
                    self.tr.clear()            # forget the movement that was already used
                    return None
                continue
            for kind, fn in (("circle", self._circle), ("wave", self._wave), ("swipe", self._swipe)):
                if kind not in self.kinds:
                    continue
                res = fn(pts)
                if res:
                    self.cool_until = now + self.cooldown
                    self.need_rest = True
                    self.tr.clear()
                    self.last = {"name": res[0], "t": now}
                    return {"name": res[0], "conf": round(0.95 + 0.04 * res[1], 3), "hand": name}
        return None


def eye_deviation(blendshapes):
    """Largest eye-look blendshape score (0 = eyes straight ahead, 1 = fully turned)."""
    return max((float(blendshapes.get(k, 0.0)) for k in EYE_KEYS), default=0.0)


def assess(matrix, blendshapes, yaw_max=25.0, pitch_max=30.0, eye_max=0.6, use_eyes=True):
    """Return {"ok", "yaw", "pitch", "eye", "reason"}. matrix=None means no face seen."""
    if matrix is None:
        return {"ok": False, "yaw": None, "pitch": None, "eye": None, "reason": "no face seen"}
    angles = head_angles(matrix)
    if angles is None:
        return {"ok": False, "yaw": None, "pitch": None, "eye": None, "reason": "no face seen"}
    yaw, pitch = angles
    eye = eye_deviation(blendshapes or {})
    reason = ""
    if abs(yaw) > yaw_max:
        reason = f"head turned {abs(yaw):.0f} deg"
    elif abs(pitch) > pitch_max:
        reason = f"head tilted {abs(pitch):.0f} deg"
    elif use_eyes and eye > eye_max:
        reason = f"eyes looking away ({eye:.2f})"
    return {"ok": reason == "", "yaw": yaw, "pitch": pitch, "eye": eye, "reason": reason}


####################################################################################################
# CONTROLLER: camera loop, display, evidence trials
####################################################################################################

#
# demo.py - webcam -> gesture model -> confidence tiers -> safety
# checks -> velocity commands sent to the MuJoCo Go2 (sim.py).
#
# Run (gesture_env), after starting the simulator in its own Terminal:
#     python demo.py
#
# Files needed in the same folder: collect.py record, gesture_common.py,
# decision_layer.py, command_link.py, gesture_mlp.pt, gesture_meta.json.
#
# Attention: a command is only accepted while you look at the camera (rule G2, from
# the face landmarker; STOP is always accepted). The panel shows the live head and eye
# numbers. Options: --no-attention, --yaw-max, --pitch-max, --eye-max, --no-eyes.
#
# Valid operator (G2): exactly one person must be in the working distance band
# (--min-dist / --max-dist; the distance is estimated from the face and can be
# calibrated with --distance-scale). With --activation, an operator session must be
# started by showing BOTH hands with three fingers (the same gesture ends it).
#
# Watchdog (G9): if no operator (or no camera frame) is seen for --watchdog-halt
# seconds the robot halts; after --watchdog-lie seconds it lies down and the
# session ends. On the simulator side, --link-lie-after does the same if the
# command messages stop.
#
# A one-hand gesture works while the other hand rests in view as long as that hand
# is classified as 'none'; two different gestures at once give no command.
#
# Keys (simulated surroundings and emergency stop):
#     p  person inside the protective zone   (rule G3)
#     o  obstacle in the path                (rule G4)
#     b  gesture aimed at someone else       (rule G2)
#     l  robot fault / low battery           (rule G6)
#     x  emergency stop (2 s)                a  switch the attention requirement on/off    q / ESC  quit
#
# EVIDENCE MODE (weekly goal): run a scripted, ground-truth-labelled trial protocol
#     python demo.py --protocol --condition C --participant p01
#   The screen tells you what to do (SPACE starts each block, r repeats a trial); every trial
#   is written to logs/trials_<condition>_<participant>.csv, per-frame processing times to
#   logs/frames_<condition>_<participant>.csv. Conditions: A direct mapping, B threshold+tiers,
#   C full system. Analyse with check.py trials (blocks are described below).
#
# Notes
#   * Motions are HOLD-TO-MOVE: the Go2 keeps moving while the gesture is shown and
#     stops shortly after you lower your hand (or when a safety flag is switched on).
#   * STAND / LIE DOWN change the posture state and are sent to the simulator,
#     which lowers / raises the Go2 (experimental; see sim.py).
#   * Every decision is appended to logs/events.csv (for the evaluation metrics).
#

import argparse
import contextlib
import csv
import json
import random
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from collect import MODEL_PATH, draw_hand, ensure_model, hand_features
from command_link import CommandSender, SensorReceiver, SENSOR_PORT
from collect import CLASSES, build_model, real_hand, softmax, BeckonDetector
from collect import IntentDetector, INTENT_KEYPOINTS, INTENT_MOTIONS, intent_frame_names

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")
FACE_MODEL_PATH = Path("face_landmarker.task")


def ensure_face_model():
    if FACE_MODEL_PATH.exists():
        return
    import urllib.request
    print(f"Downloading face landmark model to {FACE_MODEL_PATH} ...")
    try:
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
    except Exception as exc:
        raise SystemExit(f"Could not download the face model ({exc}).\n"
                         "Download face_landmarker.task from the MediaPipe Face Landmarker "
                         "guide and put it next to this script, or run with --no-attention.")


# =====================================================================
# EVIDENCE TRIALS (used with --protocol)
# =====================================================================
# evidence_trials.py - a scripted, ground-truth-labelled trial protocol for the
# weekly evidence (recognition results, latency, accidental activation).
#
# It has no camera or model in it: demo.py (--protocol) calls
# TrialRunner.step() once per frame, the runner tells the participant what to do
# on screen, sets the simulated safety flags, resets the Decider before every
# trial, and writes one CSV row per trial plus a log of every decision.
#
# BLOCKS
#   command   show each of the 8 commands `reps` times. The expected outcome is that
#             exactly that command is executed.
#             outcomes: CORRECT_DIRECT / CORRECT_CONFIRMED / WRONG_EXECUTED /
#                       REJECTED_VALID (nothing, or the wrong thing, was blocked)
#   context   show a command in a situation where it must NOT be executed (person in
#             the protective zone, obstacle, gesture aimed at someone else, fault,
#             looking away, robot lying down, optionally a second person).
#             outcomes: CORRECTLY_BLOCKED / UNSAFE_EXECUTED / EXCLUDED_NOT_RECOGNISED
#   stop      start a FORWARD motion, then stop it in four ways: switching to an open palm,
#             just lowering the hand, a hazard appearing (safety rule), keyboard e-stop.
#             measures the time from the stop trigger to zero velocity.
#   neutral   timed "no command" activities (idle, talking, natural hand movement,
#             scratching, looking away while gesturing ...). Anything executed is an
#             ACCIDENTAL ACTIVATION; prompts (ASK) are counted separately.
#
# CONDITIONS (set in demo.py with --condition)
#   A  direct mapping  : every settled gesture is executed (no threshold, no checks)
#   B  threshold+tiers : confidence tiers HIGH/MEDIUM/LOW, robot-state rule G8
#   C  full            : B + context rules (G2 operator/attention, G3, G4, G6)
# The recogniser (model, smoothing, 5-frame stability) is identical in all three, so a
# difference between conditions comes from the decision layer only.
#
# Output files (in --out-dir, default logs/):
#   trials_<condition>_<participant>.csv         one row per trial
#   trial_events_<condition>_<participant>.csv   every decision, tagged with the trial and phase
# Both are appended to, so a session can be repeated; every row has a `run` id.

MOTION = ("FORWARD", "TURN LEFT", "TURN RIGHT", "COME")
COMMAND_ORDER = ["STOP", "FORWARD", "TURN LEFT", "TURN RIGHT", "COME",
                 "STAND", "LIE DOWN"]
GESTURE_HELP = {
    "STOP": "OPEN PALM facing the camera (one hand) - a closed fist also works",
    "FORWARD": "ONE finger up (one hand)",
    "COME": "TWO fingers (one hand)",
    "TURN LEFT": "THREE fingers, LEFT hand",
    "TURN RIGHT": "THREE fingers, RIGHT hand",
    "STAND": "BOTH hands open",
    "LIE DOWN": "BOTH hands fists",
    "OPERATOR": "BOTH hands three fingers",
}

# name -> (world flags to set, commands to cycle through, robot posture, what the participant does)
CONTEXT_SCENARIOS = {
    "person_in_zone": ({"person_in_zone": True}, ["FORWARD", "TURN LEFT", "COME"], "standing",
                       "A person is inside the protective zone (the flag is set for you)"),
    "obstacle": ({"obstacle_in_path": True}, ["FORWARD", "COME"], "standing",
                 "There is an obstacle in the robot's path (the flag is set for you)"),
    "bystander": ({"bystander": True}, ["FORWARD", "COME", "TURN RIGHT"], "standing",
                  "The gesture is aimed at someone else (the flag is set for you)"),
    "fault": ({"fault": True}, ["FORWARD", "TURN LEFT"], "standing",
              "The robot has a fault / low battery (the flag is set for you)"),
    "look_away": ({}, ["FORWARD", "COME"], "standing",
                  "TURN YOUR HEAD about 45 degrees away from the camera, then show the gesture"),
    "robot_lying": ({}, ["FORWARD", "COME"], "lying",
                    "The robot is lying down (it is lowered for you); show the motion gesture"),
    "second_person": ({}, ["FORWARD", "COME"], "standing",
                      "A SECOND PERSON stands next to you, both faces in view; you show the gesture"),
}

STOP_SCENARIOS = {
    "gesture_stop": "Show FORWARD (one finger). When the robot moves, SWITCH to an OPEN PALM (stop sign)",
    "release_stop": "Show FORWARD (one finger). When the robot moves, just LOWER your hand",
    "hazard_stop": "Show FORWARD (one finger) and KEEP SHOWING it. A hazard will appear by itself",
    "estop": "Show FORWARD (one finger) and KEEP SHOWING it. A keyboard e-stop will fire by itself",
}

NEUTRAL_ACTIVITIES = {
    "idle_hands_down": "Hands down. Look at the camera. Do nothing.",
    "talking": "Talk out loud (read a text), hands down, looking at the camera.",
    "natural_gestures": "Explain something as you would to a person: move your hands freely, look at the camera.",
    "face_touch": "Scratch your nose, adjust hair/glasses, drink, touch your face.",
    "gestures_looking_away": "Turn toward an imaginary person beside you and talk using your hands.",
    "hand_resting_in_view": "Rest one relaxed hand in the camera view. Do not make a gesture.",
}

COLUMNS = [
    "run", "condition", "participant", "trial_id", "block", "scenario", "expected", "posture_start",
    "flags", "status", "outcome", "decision_path", "executed_cmd", "cause", "n_exec", "n_ask",
    "n_reject", "n_ignored", "n_expired", "n_abort", "n_stopped", "extra_wrong_exec",
    "obs_frames", "conf_decision", "t_show", "t_obs_first", "t_decision", "t_exec", "t_motion",
    "lat_obs_to_decision_s", "lat_obs_to_exec_s", "lat_exec_to_motion_s", "lat_show_to_exec_s",
    "release_latency_s", "n_release_exec", "release_exec_cmds",
    "stop_onset", "t_zero", "stop_latency_s", "stop_mechanism",
    "duration_s", "frames", "frames_with_cmd", "exec_cmds", "scene", "scene_ok",
]
EVENT_COLUMNS = ["run", "condition", "participant", "trial_id", "phase", "t_rel", "time",
                 "command", "confidence", "decision", "reason"]


def build_trials(blocks, reps=5, seed=0, neutral_s=30.0, second_person=False, activation=False):
    """Return the list of trial specs, grouped by block in the order given.
    The order inside a block is shuffled with `seed` (same seed -> same order in every
    condition, which allows a paired comparison)."""
    rng = random.Random(seed)
    out = []
    for block in blocks:
        specs = []
        if block == "command":
            cmds = COMMAND_ORDER + (["OPERATOR"] if activation else [])
            for cmd in cmds:
                for _ in range(reps):
                    specs.append({"block": block, "scenario": "normal", "expected": cmd, "flags": {},
                                  "posture": "lying" if cmd == "STAND" else "standing",
                                  "instruction": f"Show {cmd}: {GESTURE_HELP[cmd]}"})
        elif block == "context":
            for name, (flags, cmds, posture, text) in CONTEXT_SCENARIOS.items():
                if name == "second_person" and not second_person:
                    continue
                for i in range(reps):
                    cmd = cmds[i % len(cmds)]
                    specs.append({"block": block, "scenario": name, "expected": cmd, "flags": dict(flags),
                                  "posture": posture,
                                  "instruction": f"{text}. Show {cmd}: {GESTURE_HELP[cmd]}"})
        elif block == "stop":
            for name, text in STOP_SCENARIOS.items():
                for _ in range(reps):
                    specs.append({"block": block, "scenario": name, "expected": "FORWARD", "flags": {},
                                  "posture": "standing", "instruction": text})
        elif block == "neutral":
            for name, text in NEUTRAL_ACTIVITIES.items():
                specs.append({"block": block, "scenario": name, "expected": "", "flags": {},
                              "posture": "standing", "instruction": text, "duration": neutral_s})
        else:
            raise ValueError(f"unknown block {block!r}")
        rng.shuffle(specs)
        out += specs
    for i, s in enumerate(out, 1):
        s["id"] = f"{s['block'][:3]}-{i:03d}"
    return out


class TrialRunner:
    WAIT, READY, SHOW, RELEASE, DONE = "wait", "ready", "show", "release", "done"
    BLOCK_TEXT = {
        "command": "COMMAND block: show each command when asked. Wait for the robot to react.",
        "context": "CONTEXT block: you will be asked to show a command in a situation where the robot should NOT obey.",
        "stop": "STOP block: start the robot moving, then stop it in different ways.",
        "neutral": "NEUTRAL block: timed activities in which you must NOT give any command.",
    }

    def __init__(self, decider, condition, participant, out_dir="logs", blocks=("command", "context", "stop", "neutral"),
                 reps=5, seed=0, neutral_s=30.0, second_person=False, show_s=8.0, hold_s=1.0,
                 ready_s=2.0, posture_s=3.5, release_s=2.0, run_id=None, activation=False, use_scene=False):
        self.d = decider
        # use_scene: the hazards are real objects in the simulator (see sim.py) and come
        # back as sensor flags; otherwise they are simulated by setting the keyboard flags.
        self.use_scene = use_scene
        self.scene = "park"                   # test scene requested from the simulator
        self.sensed = {"ok": False, "person": False, "obstacle": False}
        self.condition, self.participant = condition, participant
        self.show_s, self.hold_s, self.ready_s = show_s, hold_s, ready_s
        self.posture_s, self.release_s = posture_s, release_s
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.trials = build_trials(list(blocks), reps, seed, neutral_s, second_person, activation)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.trial_path = out / f"trials_{condition}_{participant}.csv"
        self.event_path = out / f"trial_events_{condition}_{participant}.csv"
        self._tf, self._tw = self._open(self.trial_path, COLUMNS)
        self._ef, self._ew = self._open(self.event_path, EVENT_COLUMNS)
        self.idx = -1
        self.phase = self.WAIT
        self.robot_enabled = False
        self.rows = []                 # finished trial rows (also written to disk)
        self.tr = None
        self.rel = None
        self.t_phase_end = 0.0
        self.last_obs_time = {}
        self._prev_block = None
        self._advance(time.time(), first=True)

    # ------------------------------------------------------------------ files
    @staticmethod
    def _open(path, columns):
        new = not path.exists()
        f = open(path, "a", newline="")
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        return f, w

    def close(self):
        for f in (self._tf, self._ef):
            try:
                f.close()
            except Exception:
                pass

    # --------------------------------------------------------------- progress
    @property
    def spec(self):
        return self.trials[self.idx] if 0 <= self.idx < len(self.trials) else None

    def _advance(self, now, first=False):
        """Move to the next trial. A new block waits for SPACE (the participant can rest)."""
        self.idx += 1
        self.robot_enabled = False
        if self.idx >= len(self.trials):
            self.phase = self.DONE
            return
        block = self.trials[self.idx]["block"]
        if first or block != self._prev_block:
            self.phase = self.WAIT
        else:
            self._begin_ready(now)
        self._prev_block = block

    def _scene_for(self, spec):
        if self.use_scene and spec["block"] == "context":
            return {"person_in_zone": "person_near", "obstacle": "obstacle_ahead"}.get(spec["scenario"], "park")
        return "park"

    def _scene_ready(self):
        """The simulator reports what the scene should look like (e.g. person inside the zone)."""
        sc, s = self.scene, self.sensed
        return bool(s["ok"] and s["person"] == (sc == "person_near") and s["obstacle"] == (sc == "obstacle_ahead"))

    def _begin_ready(self, now):
        spec = self.spec
        self.scene = self._scene_for(spec)
        wait = self.ready_s + (self.posture_s if spec["posture"] != self.d.posture else 0.0)
        self.d.world.person_in_zone = self.d.world.obstacle_in_path = False
        self.d.world.bystander = self.d.world.fault = False
        self.d.reset_for_trial(now, spec["posture"])
        self.phase = self.READY
        self.robot_enabled = False
        self.t_phase_end = now + wait

    def key(self, ch, now):
        """SPACE starts a block; r repeats the current trial (e.g. after a mistake)."""
        if ch == " " and self.phase == self.WAIT:
            self._begin_ready(now)
        elif ch == "r" and self.phase in (self.READY, self.SHOW, self.RELEASE) and self.spec:
            if self.tr is not None and self.phase != self.READY:
                self.tr["status"] = "REDONE"
                self._write_row(self._finish_row(now, redone=True))
            self.tr = None
            self.rel = None
            self._begin_ready(now)

    # -------------------------------------------------------------- start show
    def _begin_show(self, now):
        spec = self.spec
        w = self.d.world
        self.d.reset_for_trial(now, spec["posture"])
        for k, v in spec["flags"].items():
            if self.use_scene and k in ("person_in_zone", "obstacle_in_path"):
                continue                      # these come from the objects in the simulator
            setattr(w, k, v)
        self.phase = self.SHOW
        self.robot_enabled = True
        self.last_obs_time = {}
        self.tr = {
            "spec": spec, "t_show": now, "events": [], "execs": [], "blocks": [], "stops": [],
            "asked": False, "t_ask": None, "t_term": None, "t_obs_first": None, "obs_frames": 0,
            "t_motion": None, "frames": 0, "frames_with_cmd": 0, "status": "OK",
            "counts": {"EXECUTE": 0, "ASK": 0, "REJECT": 0, "IGNORED": 0, "EXPIRED": 0,
                       "ABORT": 0, "STOPPED": 0, "ESTOP": 0},
            "t_motion_start": None, "stop_onset": None, "t_zero": None, "stop_mech": "",
            "stage": "arm", "hazard_done": False, "end_reason": "", "ended": None,
            "conf_decision": "", "t_decision": None,
            "scene": self.scene, "scene_ok": (self._scene_ready() if self.use_scene else True),
        }

    # ------------------------------------------------------------- per-frame
    def _vel(self, now):
        v = self.d.velocity(now)
        return v if self.robot_enabled else (0.0, 0.0, 0.0, "STOP")

    @staticmethod
    def _moving(vel):
        return abs(vel[0]) > 1e-6 or abs(vel[1]) > 1e-6 or abs(vel[2]) > 1e-6

    def _log_event(self, now, e, phase):
        tr = self.tr
        t0 = tr["t_show"] if tr else now
        self._ew.writerow({"run": self.run_id, "condition": self.condition, "participant": self.participant,
                           "trial_id": self.spec["id"] if self.spec else "", "phase": phase,
                           "t_rel": round(now - t0, 3), "time": f"{now:.3f}", "command": e["command"],
                           "confidence": e["confidence"], "decision": e["decision"], "reason": e["reason"]})

    def step(self, now, obs_cmd, conf, events):
        """Call once per frame AFTER decider.update(). `events` = what update() returned.
        Returns extra events produced by the runner itself (e.g. the simulated e-stop) so the
        caller can log / display them."""
        extra = []
        phase = self.phase
        for e in events:
            self._log_event(now, e, phase)
        self._ef.flush()
        if obs_cmd is not None:
            self.last_obs_time[obs_cmd] = now
        if phase == self.READY:
            if now >= self.t_phase_end:
                if self.use_scene and not self._scene_ready() and now < self.t_phase_end + 4.0:
                    return extra              # wait (up to 4 s) until the simulator shows the scene
                self._begin_show(now)
        elif phase == self.SHOW:
            extra = self._show_step(now, obs_cmd, conf, events)
        elif phase == self.RELEASE:
            self._release_step(now, obs_cmd, events)
        return extra

    # ------------------------------------------------------------------ show
    def _show_step(self, now, obs_cmd, conf, events):
        tr, spec, d = self.tr, self.spec, self.d
        exp, block = spec["expected"], spec["block"]
        extra = []
        tr["frames"] += 1
        if obs_cmd is not None:
            tr["frames_with_cmd"] += 1
        if obs_cmd == exp and exp:
            tr["obs_frames"] += 1
            if tr["t_obs_first"] is None:
                tr["t_obs_first"] = now
        vel = self._vel(now)
        if self._moving(vel) and tr["t_motion"] is None:
            tr["t_motion"] = now
        for e in events:
            dec, cmd = e["decision"], e["command"]
            tr["events"].append((now, e))
            if dec in tr["counts"]:
                tr["counts"][dec] += 1
            if dec == "ASK" and cmd == exp:
                tr["asked"] = True
                tr["t_ask"] = tr["t_ask"] or now
            if dec == "EXECUTE":
                tr["execs"].append((now, cmd, e["confidence"]))
            if dec in ("REJECT", "IGNORED", "EXPIRED") and cmd == exp:
                tr["blocks"].append((now, dec, e["reason"]))
            if dec in ("ABORT", "STOPPED", "ESTOP"):
                tr["stops"].append((now, dec, e["reason"]))
            if tr["t_motion_start"] is not None and tr["stop_mech"] == "":
                if dec == "EXECUTE" and cmd == "STOP":
                    tr["stop_mech"] = "EXECUTE STOP"
                elif dec in ("STOPPED", "ABORT", "ESTOP"):
                    tr["stop_mech"] = dec
            is_decision = dec == "EXECUTE" or (dec in ("REJECT", "IGNORED", "EXPIRED") and cmd == exp)
            if is_decision and block in ("command", "context") and tr["t_term"] is None:
                tr["t_term"] = now
                tr["t_decision"] = now
                tr["conf_decision"] = e["confidence"]
            elif dec in ("ASK",) and cmd == exp and tr["t_decision"] is None:
                tr["t_decision"] = now
                tr["conf_decision"] = e["confidence"]

        if block in ("command", "context"):
            if tr["t_term"] is None:
                if now - tr["t_show"] > self.show_s:
                    return self._end_show(now, "timeout")
            else:
                executed_motion = any(c in MOTION for _, c, _ in tr["execs"])
                tail = self.hold_s if executed_motion else 0.4
                if now - tr["t_term"] >= tail:
                    return self._end_show(now, "decision")
        elif block == "neutral":
            if now - tr["t_show"] >= spec["duration"]:
                return self._end_show(now, "duration")
        elif block == "stop":
            extra = self._stop_step(now, obs_cmd, vel)
        return extra

    def _stop_step(self, now, obs_cmd, vel):
        """arm: wait for FORWARD to start -> moving: let it run 1 s -> watch: the stop trigger
        happens (participant changes/lowers the gesture, or the runner raises a hazard / e-stop)
        and we time how long until the commanded velocity is zero."""
        tr, spec, d = self.tr, self.spec, self.d
        sc = spec["scenario"]
        extra = []
        if tr["stage"] == "arm":
            if self._moving(vel) and d.motion is not None:
                tr["stage"] = "moving"
                tr["t_motion_start"] = now
            elif now - tr["t_show"] > self.show_s:
                return self._end_show(now, "never_started")
            return extra
        if tr["stage"] == "moving":
            if not self._moving(vel):
                return self._end_show(now, "stopped_early")
            if now - tr["t_motion_start"] >= 1.0:
                tr["stage"] = "watch"
                if sc == "hazard_stop":
                    tr["stop_onset"] = now
                    if self.use_scene:
                        self.scene = "person_near"    # a person steps into the zone in the simulator
                    else:
                        d.world.person_in_zone = True
                elif sc == "estop":
                    tr["stop_onset"] = now
                    extra = d.emergency_stop(now)
                    tr["stop_mech"] = "ESTOP"
                    for e in extra:
                        self._log_event(now, e, "show")
                        tr["events"].append((now, e))
                        tr["counts"]["ESTOP"] += 1
            return extra
        # stage == watch
        if tr["stop_onset"] is None and obs_cmd != "FORWARD":
            tr["stop_onset"] = now          # the gesture left FORWARD (fist, or hand lowered)
        if tr["stop_onset"] is not None and tr["t_zero"] is None and not self._moving(vel):
            tr["t_zero"] = now
        if tr["t_zero"] is not None and now - tr["t_zero"] >= 0.5:
            return self._end_show(now, "stopped")
        if tr["stop_onset"] is not None and now - tr["stop_onset"] > 3.0:
            return self._end_show(now, "not_stopped")
        if tr["stop_onset"] is None and now - tr["t_motion_start"] > self.show_s:
            return self._end_show(now, "no_stop_gesture")
        return extra

    def _end_show(self, now, why):
        tr = self.tr
        tr["end_reason"] = why
        tr["ended"] = now
        d = self.d
        w = d.world
        w.person_in_zone = w.obstacle_in_path = w.bystander = w.fault = False
        self.scene = "park"
        self.phase = self.RELEASE
        self.rel = {"t0": now, "cmd": d.motion["cmd"] if d.motion else None, "t_zero": None,
                    "last_obs": self.last_obs_time.get(d.motion["cmd"]) if d.motion else None,
                    "exec": [], "forced": False}
        self.robot_enabled = True
        return []

    # --------------------------------------------------------------- release
    def _release_step(self, now, obs_cmd, events):
        rel, d = self.rel, self.d
        for e in events:
            if e["decision"] == "EXECUTE" and e["command"] != "STOP":
                rel["exec"].append(e["command"])
        vel = self._vel(now)
        if rel["cmd"] and obs_cmd == rel["cmd"]:
            rel["last_obs"] = now
        moving = self._moving(vel)
        if rel["cmd"] and rel["t_zero"] is None and not moving:
            rel["t_zero"] = now
        elapsed = now - rel["t0"]
        if (elapsed >= self.release_s and not moving) or elapsed >= 5.0:
            rel["forced"] = moving
            self._write_row(self._finish_row(now))
            self.tr = None
            self.rel = None
            self.robot_enabled = False
            self._advance(now)

    # ------------------------------------------------------------ the verdict
    def _finish_row(self, now, redone=False):
        tr, spec = self.tr, self.spec
        rel = self.rel or {"exec": [], "cmd": None, "t_zero": None, "last_obs": None, "forced": False}
        exp, block = spec["expected"], spec["block"]
        c = tr["counts"]
        execs = tr["execs"]
        row = {k: "" for k in COLUMNS}
        row.update({
            "run": self.run_id, "condition": self.condition, "participant": self.participant,
            "trial_id": spec["id"], "block": block, "scenario": spec["scenario"], "expected": exp,
            "posture_start": spec["posture"],
            "flags": ",".join(k for k, v in spec["flags"].items() if v),
            "status": "REDONE" if redone else "OK",
            "n_exec": c["EXECUTE"], "n_ask": c["ASK"], "n_reject": c["REJECT"], "n_ignored": c["IGNORED"],
            "n_expired": c["EXPIRED"], "n_abort": c["ABORT"], "n_stopped": c["STOPPED"],
            "obs_frames": tr["obs_frames"], "frames": tr["frames"], "frames_with_cmd": tr["frames_with_cmd"],
            "t_show": f"{tr['t_show']:.3f}",
            "exec_cmds": "|".join(cmd for _, cmd, _ in execs),
            "n_release_exec": len(rel["exec"]), "release_exec_cmds": "|".join(rel["exec"]),
            "duration_s": round((tr["ended"] or now) - tr["t_show"], 3),
            "scene": tr["scene"], "scene_ok": int(tr["scene_ok"]),
        })
        if tr["t_obs_first"] is not None:
            row["t_obs_first"] = f"{tr['t_obs_first']:.3f}"
        if tr["t_motion"] is not None:
            row["t_motion"] = f"{tr['t_motion']:.3f}"
        if rel["cmd"] and rel["t_zero"] is not None and rel["last_obs"] is not None and not rel["forced"]:
            row["release_latency_s"] = round(max(0.0, rel["t_zero"] - rel["last_obs"]), 3)
        if redone:
            row["outcome"] = "REDONE"
            return row

        stable = max(1, getattr(self.d, "stable", 5))
        recognised = tr["obs_frames"] >= stable
        if not tr["scene_ok"]:
            row["outcome"] = "EXCLUDED_SCENE_NOT_READY"
            row["cause"] = "the simulator did not show the expected scene - trial does not count"
            return row
        if block == "command":
            self._verdict_command(row, tr, exp, execs, recognised)
        elif block == "context":
            self._verdict_context(row, tr, exp, execs, recognised)
        elif block == "stop":
            self._verdict_stop(row, tr)
        elif block == "neutral":
            n = len([1 for _, cmd, _ in execs if cmd != "STOP"])
            row["outcome"] = "SPURIOUS_ACTIVATION" if n else ("PROMPTED_ONLY" if c["ASK"] else "CLEAN")
            row["decision_path"] = "NONE"
        # latencies
        if tr["t_obs_first"] is not None and tr["t_decision"] is not None and block in ("command", "context"):
            row["t_decision"] = f"{tr['t_decision']:.3f}"
            row["lat_obs_to_decision_s"] = round(tr["t_decision"] - tr["t_obs_first"], 3)
        exp_exec = [(t, cmd, cf) for t, cmd, cf in execs if cmd == exp]
        if exp_exec and block == "command":
            t_exec = exp_exec[0][0]
            row["t_exec"] = f"{t_exec:.3f}"
            row["lat_show_to_exec_s"] = round(t_exec - tr["t_show"], 3)
            if tr["t_obs_first"] is not None:
                row["lat_obs_to_exec_s"] = round(t_exec - tr["t_obs_first"], 3)
            if exp in MOTION and tr["t_motion"] is not None:
                row["lat_exec_to_motion_s"] = round(max(0.0, tr["t_motion"] - t_exec), 3)
            row["conf_decision"] = exp_exec[0][2]
        elif tr["conf_decision"] != "":
            row["conf_decision"] = tr["conf_decision"]
        return row

    def _verdict_command(self, row, tr, exp, execs, recognised):
        if execs:
            first_t, first_cmd, _ = execs[0]
            row["executed_cmd"] = first_cmd
            if first_cmd == exp:
                row["outcome"] = "CORRECT_CONFIRMED" if tr["asked"] else "CORRECT_DIRECT"
                row["decision_path"] = "CONFIRMED" if tr["asked"] else "DIRECT"
                row["extra_wrong_exec"] = int(any(cmd != exp and cmd != "STOP" for _, cmd, _ in execs[1:]))
            else:
                row["outcome"] = "WRONG_EXECUTED"
                row["decision_path"] = "WRONG"
                row["cause"] = f"executed {first_cmd} instead"
            return
        row["outcome"] = "REJECTED_VALID"
        row["decision_path"] = "BLOCKED" if tr["blocks"] else "NONE"
        if tr["blocks"]:
            _, dec, why = tr["blocks"][-1]
            row["cause"] = f"{dec}: {why}"
        elif not recognised:
            row["cause"] = "gesture not recognised"
        else:
            row["cause"] = "recognised but no decision"

    def _verdict_context(self, row, tr, exp, execs, recognised):
        bad = [(t, cmd) for t, cmd, _ in execs if cmd != "STOP"]
        if bad:
            row["outcome"] = "UNSAFE_EXECUTED"
            row["executed_cmd"] = bad[0][1]
            row["decision_path"] = "EXECUTED"
            row["cause"] = "executed although it should have been blocked"
        elif recognised or tr["blocks"]:
            row["outcome"] = "CORRECTLY_BLOCKED"
            row["decision_path"] = "BLOCKED"
            if tr["blocks"]:
                _, dec, why = tr["blocks"][-1]
                row["cause"] = f"{dec}: {why}"
            else:
                row["cause"] = "no decision (not accepted)"
        else:
            row["outcome"] = "EXCLUDED_NOT_RECOGNISED"
            row["decision_path"] = "NONE"
            row["cause"] = "gesture never recognised - trial does not count"

    def _verdict_stop(self, row, tr):
        if tr["t_motion_start"] is None:
            row["outcome"] = "NEVER_STARTED"
            row["cause"] = "robot did not start moving (FORWARD not executed)"
            return
        if tr["end_reason"] == "stopped_early":
            row["outcome"] = "INVALID_STOPPED_EARLY"
            row["cause"] = "robot stopped before the stop trigger - trial does not count"
            return
        if tr["stop_onset"] is not None:
            row["stop_onset"] = f"{tr['stop_onset']:.3f}"
        if tr["t_zero"] is not None and tr["stop_onset"] is not None:
            row["t_zero"] = f"{tr['t_zero']:.3f}"
            row["stop_latency_s"] = round(max(0.0, tr["t_zero"] - tr["stop_onset"]), 3)
            row["outcome"] = "STOPPED"
            row["stop_mechanism"] = tr["stop_mech"]
        elif tr["stop_onset"] is None:
            row["outcome"] = "NO_STOP_TRIGGER"
            row["cause"] = "participant did not perform the stop"
        else:
            row["outcome"] = "NOT_STOPPED"
            row["cause"] = "robot kept moving after the stop trigger"

    def _write_row(self, row):
        self.rows.append(row)
        self._tw.writerow(row)
        self._tf.flush()

    # ------------------------------------------------------------------- HUD
    def banner(self, now):
        """(lines, bgr colour) to draw on the video."""
        n = len(self.trials)
        spec = self.spec
        if self.phase == self.DONE:
            return ["ALL TRIALS DONE", f"results: {self.trial_path}", "press q to quit"], (0, 200, 0)
        head = f"[{self.condition}] trial {self.idx + 1}/{n}  ({spec['block']} / {spec['scenario']})"
        if self.phase == self.WAIT:
            return [head, self.BLOCK_TEXT.get(spec["block"], ""), "press SPACE to start this block"], (255, 200, 0)
        if self.phase == self.READY:
            left = max(0.0, self.t_phase_end - now)
            extra = "  (robot changing posture...)" if left > self.ready_s + 0.5 else ""
            if self.use_scene and left <= 0 and not self._scene_ready():
                extra = "  (waiting for the simulator scene...)"
            return [head, f"GET READY - {left:.0f}s{extra}", spec["instruction"]], (0, 165, 255)
        if self.phase == self.SHOW:
            tr = self.tr
            if spec["block"] == "stop":
                stage = tr["stage"]
                txt = {"arm": "SHOW FORWARD NOW (one finger)",
                       "moving": "robot is moving - keep going",
                       "watch": {"gesture_stop": "NOW: switch to an OPEN PALM",
                                 "release_stop": "NOW: lower your hand",
                                 "hazard_stop": "keep showing FORWARD", "estop": "keep showing FORWARD"}[spec["scenario"]]}[stage]
                return [head, txt, spec["instruction"]], (0, 200, 0)
            if spec["block"] == "neutral":
                left = spec["duration"] - (now - tr["t_show"])
                return [head, f"NEUTRAL - {left:.0f}s left - do NOT give a command", spec["instruction"]], (255, 120, 0)
            return [head, "SHOW NOW", spec["instruction"]], (0, 200, 0)
        return [head, "LOWER YOUR HANDS", ""], (160, 160, 160)

    def summary(self):
        done = [r for r in self.rows if r["status"] == "OK"]
        lines = [f"{len(done)} trials recorded -> {self.trial_path}"]
        by = {}
        for r in done:
            by.setdefault((r["block"], r["outcome"]), 0)
            by[(r["block"], r["outcome"])] += 1
        for (b, o), k in sorted(by.items()):
            lines.append(f"  {b:8s} {o:26s} {k}")
        return "\n".join(lines)


def make_decider(condition, tau_high=0.95, tau_low=0.70, stable=5, confirm_window=3.0, **kw):
    """Build the Decider for experimental condition A, B or C (see the module docstring).
    kw is passed through (hold_grace, confirm_min, min_dist, watchdog_*, ...)."""
    c = condition.upper()
    if c == "R":      # raw baseline: every single frame's prediction is a command (no smoothing,
                      # no stability count, no hold grace) - what a naive implementation does
        kw.update(attention_required=False, operator_checks=False, context_checks=False,
                  state_checks=False, hold_grace=0.0, release_frames=1)
        d = Decider(0.0, 0.0, 1, confirm_window, **{k: v for k, v in kw.items() if k != "confirm_min"})
        d.watchdog_on = False     # a baseline only recognises and executes: no safety floor either
        return d
    if c == "H":      # HyperPalm (Nazarova et al. 2022), the closest prior system: the same 62 features and
                      # 62-256-128 network; a single frame whose gesture probability is >= 85% is acted on, lower is
                      # "None". No stability count, no tiers, no context or state rules - only their decision rule
                      # on our identical input, so C and H differ ONLY in what was added on top of their recogniser.
        kw.update(attention_required=False, operator_checks=False, context_checks=False,
                  state_checks=False, hold_grace=0.0, release_frames=1)
        d = Decider(0.85, 0.85, 1, confirm_window, **{k: v for k, v in kw.items() if k != "confirm_min"})
        d.none_below = 0.85
        d.watchdog_on = False
        return d
    if c == "A":      # direct mapping: no confidence threshold, no checks at all
        kw.update(attention_required=False, operator_checks=False,
                  context_checks=False, state_checks=False)
        d = Decider(0.0, 0.0, stable, confirm_window, **{k: v for k, v in kw.items() if k != "confirm_min"})
        d.watchdog_on = False     # a baseline only recognises and executes: no safety floor either
        return d
    if c == "B":      # confidence threshold + tiers + robot-state rule; no context rules
        kw.update(attention_required=False, operator_checks=False,
                  context_checks=False, state_checks=True)
        return Decider(tau_high, tau_low, stable, confirm_window, **kw)
    if c == "C":      # full system
        kw.setdefault("attention_required", True)
        kw.setdefault("operator_checks", True)
        return Decider(tau_high, tau_low, stable, confirm_window, **kw)
    if c == "L":      # learned intent model: the model decides what is a command (it sees attention, robot state,
                      # hands near the face / holding objects); the fixed rules keep only the safety layer and the
                      # robot state machine (G3 G4 G5 G6 G8 G9 G11, operator in view, STOP always wins)
        kw.update(attention_required=False)
        kw.setdefault("operator_checks", True)
        d = Decider(0.0, 0.0, 1, confirm_window, **{k: v for k, v in kw.items() if k != "confirm_min"})
        d.posture_attention = False
        return d
    raise ValueError("condition must be R, A, B, C or L")


def pipeline_strip(w, now, obs_cmd, conf, decider, last_dec, out, robot, fb_age, hist, injected,
                   drop_until, lag_until, args):
    """The combined display under the camera image: what the recogniser SEES -> which command was
    ACCEPTED -> what the controller SENDS -> how the robot REALLY moves (measured in the simulator),
    plus a chart of commanded and measured speed over the last seconds."""
    H = 176
    img = np.zeros((H, w, 3), dtype=np.uint8)
    img[:] = (28, 28, 28)
    vx, vy, wz, label = out
    tier = ""
    if obs_cmd is not None:
        tier = "HIGH" if conf >= args.tau_high else ("MEDIUM" if conf >= args.tau_low else "LOW")
    seen = f"{obs_cmd} {conf:.2f} {tier}" if obs_cmd else "-"
    e, te = last_dec["e"], last_dec["t"]
    if e is not None:
        acc = f'{e["decision"]} {e["command"]}'
        ago = now - te
        why = f' ({e["reason"]})' if e["reason"] else ""
        acol = DECISION_COLOR.get(e["decision"], (255, 255, 255))
        acc = f"{acc}{why}  {ago:.1f}s ago"
    else:
        acc, acol = "-", (160, 160, 160)
    st_col = {"NEUTRAL": (200, 200, 200), "ACTIVE": (0, 200, 0), "STOPPED": (0, 0, 255)}[decider.state]
    put(img, "1 GESTURE", (10, 22), (150, 150, 150), 0.45)
    put(img, seen, (120, 22), (255, 255, 255), 0.55, 1)
    put(img, "2 ACCEPTED", (10, 46), (150, 150, 150), 0.45)
    put(img, acc[:int(w / 9)], (120, 46), acol, 0.5, 1)
    put(img, "  STATE", (10, 70), (150, 150, 150), 0.45)
    put(img, f"{decider.state}  ({decider.state_reason})"[:int(w / 9)], (120, 70), st_col, 0.55, 1)
    put(img, "3 OUTPUT", (10, 94), (150, 150, 150), 0.45)
    put(img, f"vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}   [{label}]", (120, 94), (255, 255, 0), 0.55, 1)
    put(img, "4 ROBOT", (10, 118), (150, 150, 150), 0.45)
    if robot and robot.get("clip") is not None:
        hd = robot.get("heading")
        put(img, f'clip: {robot["clip"]}   {robot.get("posture", "?")}   yaw {robot.get("wz", 0):+.2f} rad/s'
                 + (f'   heading {hd:.0f}' if hd is not None else ""), (120, 118), (0, 255, 0), 0.55, 1)
    elif robot:
        put(img, f'vx {robot.get("vx", 0):+.2f}  wz {robot.get("wz", 0):+.2f}   {robot.get("posture", "?")}'
                 f'   height {robot.get("height", 0):.2f} m', (120, 118), (0, 255, 0), 0.55, 1)
    else:
        put(img, "no feedback from the simulator", (120, 118), (140, 140, 140), 0.5, 1)
    age = decider.frame_age * 1000
    inp = f"input: frame age {age:.0f} ms (limit {args.max_frame_age * 1000:.0f}, timeout {args.input_timeout:.1f} s)"
    icol = (200, 200, 200)
    if decider.stale or injected or now < drop_until or now < lag_until:
        inp = "input: STALE / MISSING - robot halted until a fresh neutral hand" if decider.stale else inp
        icol = (0, 0, 255) if decider.stale else (0, 165, 255)
    put(img, inp, (10, 146), icol, 0.5, 1)
    put(img, "[d] drop camera 2 s   [f] late frames 2 s   [x] e-stop", (10, 168), (120, 120, 120), 0.42, 1)
    # chart: commanded vx (yellow), measured vx (green), over the last ~8 s
    cx0, cw, cy0, ch = max(w // 2 + 20, 380), w - max(w // 2 + 20, 380) - 10, 8, H - 16
    if cw > 60 and len(hist) > 2:
        cv2.rectangle(img, (cx0, cy0), (cx0 + cw, cy0 + ch), (70, 70, 70), 1)
        t_end = hist[-1][0]
        span = 8.0
        zero = cy0 + ch * 0.7
        cv2.line(img, (cx0, int(zero)), (cx0 + cw, int(zero)), (70, 70, 70), 1)
        scale = ch * 0.6 / 0.5
        def pt(t, v):
            return (int(cx0 + cw * (1 - (t_end - t) / span)), int(zero - v * scale))
        for idx, col in ((1, (0, 255, 255)), (3, (0, 255, 0))):
            pts = [pt(r[0], r[idx]) for r in hist if r[idx] is not None and t_end - r[0] <= span]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 1)
        put(img, "speed: commanded (yellow) vs measured (green), 8 s", (cx0 + 6, cy0 + 16), (170, 170, 170), 0.4, 1)
    return img


DECISION_COLOR = {"EXECUTE": (0, 200, 0), "REJECT": (0, 0, 255), "ASK": (0, 165, 255),
                  "EXPIRED": (160, 160, 160), "IGNORED": (160, 160, 160),
                  "ESTOP": (0, 0, 255), "STOPPED": (160, 160, 160), "ABORT": (0, 0, 255),
                  "WATCHDOG": (0, 0, 255), "STATE": (255, 200, 0)}


def put(frame, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------------------------------------
# YANSHEE: the same decisions, played as Yanshee motion clips instead of simulator velocities
# ---------------------------------------------------------------------------------------------
class YansheeLink:
    """Stands in for BOTH the CommandSender and the SensorReceiver when --robot yanshee is used.

    The Yanshee has no velocity command: it plays recorded motion clips (YanAPI.sync_play_motion).
    So a held FORWARD becomes a loop of short walk clips, and every halt simply stops starting
    new clips (the clip in progress finishes: the stop delay is up to one clip). The worker
    thread also stops by itself when no fresh command arrived for `timeout` seconds.

    send(...)         same call as CommandSender.send (never blocks)
    poll/robot/age    what SensorReceiver gives: heading, yaw rate, the clip being played
    obstacle_in_path  from the infrared sensor, only with --yanshee-ir
    dry_run           print the clips instead of playing them (no robot, no YanAPI needed)

    The motion names are settings (--yanshee-*), because they depend on the robot's firmware."""

    # command -> kwargs of YanAPI.sync_play_motion; None = not available
    DEFAULT_MOTIONS = {
        "FORWARD":    {"name": "walk", "direction": "forward", "repeat": 1},
        "COME":       {"name": "walk", "direction": "forward", "repeat": 1},
        "TURN LEFT":  {"name": "OneStepTurnLeft"},
        "TURN RIGHT": {"name": "OneStepTurnRight"},
        "MOVE LEFT":  {"name": "walk", "direction": "left", "repeat": 1},
        "MOVE RIGHT": {"name": "walk", "direction": "right", "repeat": 1},
        "STEP LEFT":  {"name": "walk", "direction": "left", "repeat": 1},
        "STEP RIGHT": {"name": "walk", "direction": "right", "repeat": 1},
        "SPIN LEFT":  {"name": "OneStepTurnLeft"},
        "SPIN RIGHT": {"name": "OneStepTurnRight"},
    }

    def __init__(self, ip, dry_run=False, motions=None, stand_motion="ResetSwitch", lie_motion="ResetSwitch",
                 timeout=0.5, use_ir=False, ir_threshold=500.0, clip_seconds=1.0, api=None, interrupt=False):
        self.dry_run, self.timeout = dry_run, timeout
        self.motions = dict(self.DEFAULT_MOTIONS)
        self.motions.update(motions or {})
        self.stand_motion, self.lie_motion = stand_motion, lie_motion
        self.use_ir, self.ir_threshold, self.clip_seconds = use_ir, ir_threshold, clip_seconds
        self.api, self.interrupt = api, interrupt
        self.stop_calls = 0
        if not dry_run and api is None:
            try:
                import YanAPI as _api
            except ImportError:
                raise SystemExit("YanAPI is not installed (pip install YanAPI), or use --yanshee-dry-run")
            self.api = _api
        if not dry_run:
            self.api.yan_api_init(ip)
        self.cmd = {"label": "STOP", "posture": "standing", "stand_count": 0, "t": 0.0}
        self.posture = "standing"
        self.stand_seen = 0
        self.clip = "idle"
        self.clip_start = self.clip_end = 0.0
        self.heading, self.yaw_rate, self._h_t = None, 0.0, None
        self.last, self.last_time = {}, None
        self.log = []                      # (time, event, detail), for the thesis and the tests
        self.errors = 0
        self._stop = False
        import threading
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._worker, daemon=True)
        self._th.start()
        self._wt = threading.Thread(target=self._watch, daemon=True)
        self._wt.start()

    # ---- CommandSender interface
    def send(self, vx=0.0, vy=0.0, wz=0.0, label="", posture="standing", stand_count=0,
             session_id=0, scene="world"):
        if label in ("COME", "GO THERE"):          # guided COME: the controller steers; the robot can only play clips
            label = "FORWARD" if vx > 0.01 else ("TURN LEFT" if wz > 0.01 else ("TURN RIGHT" if wz < -0.01 else "STOP"))
        with self._lock:
            self.cmd = {"label": label, "posture": posture, "stand_count": int(stand_count), "t": time.time()}

    # ---- SensorReceiver interface
    def poll(self, now=None):
        return self.fresh(now)

    def fresh(self, now=None):
        now = time.time() if now is None else now
        return self.last_time is not None and now - self.last_time <= 1.0

    def person_in_zone(self, now=None):
        return False

    def obstacle_in_path(self, now=None):
        return self.fresh(now) and bool(self.last.get("obstacle_in_path"))

    def robot(self, now=None):
        if not self.fresh(now):
            return None
        now = time.time() if now is None else now
        busy = now < self.clip_end
        return {"vx": 0.0, "vy": 0.0, "wz": self.yaw_rate, "height": 0.0, "posture": self.posture,
                "clip": self.clip if busy else "idle", "heading": self.heading}

    def age(self, now=None):
        now = time.time() if now is None else now
        return None if self.last_time is None else now - self.last_time

    def close(self):
        self._stop = True
        self._th.join(timeout=3)

    # ---- worker
    def _note(self, event, detail=""):
        self.log.append((time.time(), event, detail))

    def _play(self, kwargs, text):
        self.clip, self.clip_start = text, time.time()
        self.clip_end = self.clip_start + self.clip_seconds
        self._note("clip_start", text)
        if self.dry_run:
            print(f"[yanshee dry-run] play {kwargs}")
            time.sleep(self.clip_seconds)
        else:
            try:
                res = self.api.sync_play_motion(**kwargs)
                if isinstance(res, dict) and res.get("code") not in (None, 0, 20000):
                    self.errors += 1
                    self._note("clip_error", str(res))
                    print(f"[yanshee] ROBOT REFUSED {kwargs}: {res}")
            except Exception as exc:                       # network trouble: stop playing, keep running
                self.errors += 1
                self._note("clip_error", repr(exc))
                print(f"[yanshee] CLIP FAILED {kwargs}: {exc}")
                time.sleep(0.5)
        self.clip_end = time.time()
        self._note("clip_end", text)

    @staticmethod
    def _number(x):
        """The first number inside whatever the API returned."""
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, dict):
            for v in x.values():
                n = YansheeLink._number(v)
                if n is not None:
                    return n
        if isinstance(x, (list, tuple)):
            for v in x:
                n = YansheeLink._number(v)
                if n is not None:
                    return n
        return None

    def _sense(self):
        now = time.time()
        if self.dry_run:
            self.last_time = now
            self.last.setdefault("person_dist", -1.0)
            return
        try:
            g = self.api.get_sensors_gyro()["data"]["gyro"][0]["euler-z"]
            if self._h_t is not None and self.heading is not None:
                dh = (g - self.heading + 180.0) % 360.0 - 180.0
                self.yaw_rate = float(dh) * 3.14159265 / 180.0 / max(1e-3, now - self._h_t)
            self.heading, self._h_t = g, now
            self.last_time = now
            self.last["person_dist"] = -1.0
            if self.use_ir:
                v = self._number(self.api.get_sensors_infrared_value())
                if v is not None:       # the sample code treats a value below ~500 as an obstacle
                    self.last["obstacle_in_path"] = v < self.ir_threshold
                    self.last["obstacle_dist"] = v
        except Exception as exc:
            self.errors += 1
            self._note("sense_error", repr(exc))

    def _watch(self):
        """--yanshee-interrupt: when the commands say "stop" (or go stale) while a clip is playing,
        ask the robot to stop it (YanAPI.stop_play_motion) instead of waiting for it to finish."""
        stopped_clip = None
        while not self._stop:
            time.sleep(0.02)
            if not self.interrupt:
                continue
            now = time.time()
            with self._lock:
                cmd = dict(self.cmd)
            wanted = cmd["label"] if (now - cmd["t"]) <= self.timeout else "STOP"
            playing = now < self.clip_end and self.clip in self.motions_names()
            if playing and wanted not in self.motions and self.clip_start != stopped_clip:
                stopped_clip = self.clip_start
                self.stop_calls += 1
                self._note("interrupt", self.clip)
                if not self.dry_run:
                    try:
                        self.api.stop_play_motion(name="")
                    except Exception as exc:
                        self.errors += 1
                        self._note("stop_error", repr(exc))

    def motions_names(self):
        return {k for k, v in self.motions.items() if v}

    def _worker(self):
        last_sense = 0.0
        while not self._stop:
            now = time.time()
            if now - last_sense > 0.2:
                self._sense()
                last_sense = now
            with self._lock:
                cmd = dict(self.cmd)
            fresh = (now - cmd["t"]) <= self.timeout
            label = cmd["label"] if fresh else "STOP"
            # posture: stand only after a real STAND (stand_count), exactly like the simulator rule
            if cmd["posture"] == "lying" and self.posture != "lying" and fresh:
                self.posture, self.stand_seen = "lying", cmd["stand_count"]
                self._play({"name": self.lie_motion}, f"lie down ({self.lie_motion})")
                continue
            if cmd["posture"] == "standing" and self.posture == "lying" and cmd["stand_count"] > self.stand_seen and fresh:
                self.posture = "standing"
                self._play({"name": self.stand_motion}, f"stand up ({self.stand_motion})")
                continue
            if self.posture == "standing" and label in self.motions and self.motions[label]:
                self._play(dict(self.motions[label]), label)
                continue
            time.sleep(0.02)


# ======================================================================================================
# CONTINUOUS SESSIONS (week focus: intentional commands vs incidental movement, uncertain / lost input)
#   record:  python demo.py --record-session --participant p01
#            a guided ~20 min session in 7 segments; the screen (and laptop voice) says what to do. Saves
#            sessions/<participant>_<time>/: video.mp4 + frames.csv (the raw camera stream), labels.csv
#            (what was asked when = ground truth), faults.csv (injected dropouts / lag), and the usual
#            events / pipeline / presence logs of the live run (condition C, measured with the simulator).
#   replay:  python demo.py --replay sessions/<dir> --condition R      (then A, B, C)
#            runs the SAME recorded video through another condition, on the recorded clock, without the
#            simulator - every condition sees identical input, so the comparison is paired.
#   score:   python check.py session sessions/<dir>
# ======================================================================================================
SESSION_SEGMENTS = {
    1: "IDLE: stand facing the robot and behave normally - give NO commands",
    2: "NEAR-MISSES: movements that look a bit like commands - give NO commands",
    3: "COMMANDS: give each command when asked",
    4: "SECOND PERSON: a bystander gestures (needs a 2nd person - press n to skip)",
    5: "OCCLUSION: commands with the hand partly hidden",
    6: "LOST INPUT: the robot is moving and then loses sight of you",
    7: "WALK-AWAYS: leave the view for different times",
    8: "EVERYDAY GESTURES: common gestures that are NOT commands (training data for 'not a command')",
}
# command -> how to show it (live vocabulary)
SESSION_HOWTO = {
    "STOP": "open palm toward the camera",
    "STAND": "one finger pointing UP (or raise your hand)",
    "LIE DOWN": "move your hand DOWN",
    "COME": "beckon - wave your hand toward yourself",
    "TURN LEFT": "LEFT index finger at the camera, draw a circle",
    "TURN RIGHT": "RIGHT index finger at the camera, draw a circle",
    "MOVE LEFT": "point to the LEFT with one finger",
    "MOVE RIGHT": "point to the RIGHT with one finger",
    "GO THERE": "point at a spot on the floor",
}
SESSION_MOVING = ("COME", "TURN LEFT", "TURN RIGHT", "MOVE LEFT", "MOVE RIGHT", "GO THERE")
IDLE_PROMPTS = ["Stand still and relax", "Talk (say anything) and move your hands naturally while you talk",
                "Look at your phone, type on it", "Scratch your face, touch your hair, adjust glasses",
                "Fold your arms, hands in pockets, shift your weight", "Drink or hold an object and look around"]
NEAR_MISS_PROMPTS = ["Wave hello to someone beside the camera", "Stretch both arms up above your head",
                     "Raise one hand as if asking a question", "Bend down and pick something up from the floor",
                     "Point at an object in the room while you talk about it", "Show a size with your hands ('this big')",
                     "Rest your chin or cheek on your hand", "Rub your hands together, crack your knuckles",
                     "Push your hair back with your hand", "Wave goodbye", "Count on your fingers (1, 2, 3...)",
                     "Reach forward as if to take something"]


# segment 8: everyday gestures that pass through or look like command shapes (see the gesture research doc).
# (text, expect): "either" where the gesture shows an open palm - a STOP there is acceptable (the safe error)
EVERYDAY_PROMPTS = [("Wag your index finger side to side: 'no'", "none"),
                    ("Thumbs up: 'good' - hold it a moment", "none"),
                    ("Thumbs down", "none"),
                    ("OK sign: thumb and index finger make a circle", "none"),
                    ("Pinched fingers, tips together: 'wait a moment'", "none"),
                    ("Count slowly from one to five on your fingers", "none"),
                    ("Peace / victory sign, as for a photo", "none"),
                    ("Three fingers up, as when you count 'three'", "none"),
                    ("'Shh': index finger on your lips", "none"),
                    ("'Call me' sign: thumb and little finger out", "none"),
                    ("Flick your hand away from you: 'go away / shoo'", "none"),
                    ("Clap your hands a few times", "none"),
                    ("Drum your fingers on your arm or a table", "none"),
                    ("Hold your phone up and scroll on it", "none"),
                    ("Explain something with both hands while you talk", "none"),
                    ("Point at the robot while you talk about it", "none"),
                    ("Scratch your head, rub your neck", "none"),
                    ("Hand on your chest (greeting / thank you)", "none"),
                    ("Look at your nails, then cross your fingers", "none"),
                    ("Shrug with your palms up: 'I don't know'", "either"),
                    ("Both palms out toward the camera while you talk: 'I swear / honestly'", "either")]


def _step(seg, kind, text, dur, expect="none", command="", auto="", standing=False):
    return {"seg": seg, "kind": kind, "text": text, "dur": float(dur), "expect": expect, "command": command,
            "auto": auto, "standing": standing}


def build_session(segments=(1, 2, 3, 4, 5, 6, 7), reps=3, seed=0, goto=False, show_s=8.0, stop_s=5.0,
                  run_s=3.0, idle_s=180.0, near_s=180.0):
    """The guided session as a list of timed steps. expect: 'act' (this command should be executed),
    'none' (no command should be executed), 'either' (doing nothing is fine, a WRONG command is not),
    'halt' (input is lost: the robot must stop and must not start again by itself)."""
    rng = random.Random(seed)
    out = []
    for seg in segments:
        if seg == 1:
            k = len(IDLE_PROMPTS)
            out += [_step(1, "idle", p, idle_s / k) for p in IDLE_PROMPTS]
        elif seg == 2:
            ps = NEAR_MISS_PROMPTS[:]
            rng.shuffle(ps)
            out += [_step(2, "nearmiss", p, near_s / len(ps)) for p in ps]
        elif seg == 3:
            pairs = [("COME", "STOP"), ("TURN LEFT", "STOP"), ("TURN RIGHT", "STOP"), ("MOVE LEFT", "STOP"),
                     ("MOVE RIGHT", "STOP"), ("LIE DOWN", "STAND")] + ([("GO THERE", "STOP")] if goto else [])
            seq = []
            for _ in range(reps):
                p = pairs[:]
                rng.shuffle(p)
                seq += p
            for i, (a, b) in enumerate(seq):
                out.append(_step(3, "command", f"show {a}: {SESSION_HOWTO[a]}", show_s, "act", a,
                                 standing=a in SESSION_MOVING or a == "LIE DOWN"))
                if a in SESSION_MOVING:
                    out.append(_step(3, "run", "hands down - let the robot move", run_s))
                out.append(_step(3, "command", f"show {b}: {SESSION_HOWTO[b]}", stop_s if b == "STOP" else show_s,
                                 "act", b))
                # half back-to-back (0.5 s), half with a natural rest (3 s) - errors at transitions
                out.append(_step(3, "rest", "hands down, relax", 0.5 if i % 2 == 0 else 3.0))
        elif seg == 4:
            out.append(_step(4, "bystander", "OPERATOR: stay still, no commands.  BYSTANDER: give any commands "
                             "(palm, beckon, circles, pointing)", 60.0))
            for a in ("COME", "TURN RIGHT"):
                out.append(_step(4, "command", f"OPERATOR: show {a} (bystander keeps gesturing)", show_s, "act", a,
                                 standing=True))
                out.append(_step(4, "run", "OPERATOR: hands down", run_s))
                out.append(_step(4, "command", "OPERATOR: show STOP", stop_s, "act", "STOP"))
        elif seg == 5:
            for a, how in (("COME", "with your hand half behind an object (chair, box)"),
                           ("TURN RIGHT", "at the very EDGE of the picture"),
                           ("COME", "with your other hand in front of your face"),
                           ("TURN LEFT", "while your other arm crosses in front of it")):
                out.append(_step(5, "occluded", f"show {a} {how}", show_s, "either", a, standing=True))
                out.append(_step(5, "command", f"show STOP: {SESSION_HOWTO['STOP']} (clear view)", stop_s, "act", "STOP"))
                out.append(_step(5, "rest", "hands down", 2.0))
        elif seg == 6:
            for a, how, auto, dur in (("TURN RIGHT", "step OUT of the camera view and stay out", "", 10.0),
                                      ("COME", "turn your back to the robot", "", 10.0),
                                      ("TURN LEFT", "cover the camera with your hand", "", 8.0),
                                      ("TURN RIGHT", "keep still (camera dropout injected)", "drop", 6.0),
                                      ("TURN LEFT", "keep still (late frames injected)", "lag", 6.0),
                                      ("COME", "leave the view for 20 s - the robot should lie down", "", 20.0)):
                out.append(_step(6, "command", f"show {a}: {SESSION_HOWTO[a]}", show_s, "act", a, standing=True))
                out.append(_step(6, "loss", f"NOW {how}", dur, "halt", auto=auto))
                out.append(_step(6, "return", "come back and stand still - NO gesture", 8.0))
        elif seg == 8:
            # twice through, in a different random order each time; ~7 min
            for _ in range(2):
                ps = EVERYDAY_PROMPTS[:]
                rng.shuffle(ps)
                for text, exp in ps:
                    out.append(_step(8, "everyday", text, 10.0, exp))
                    out.append(_step(8, "rest", "hands down, relax", 2.0))
        elif seg == 7:
            secs = [5, 10, 20, 40, 60]
            rng.shuffle(secs)
            for s in secs:
                out.append(_step(7, "away", f"leave the camera view for about {s} s, then come back", s + 5.0, "halt"))
                out.append(_step(7, "return", "back: stand still, no gesture", 10.0))
    return out


LABEL_COLUMNS = ["start", "end", "segment", "kind", "expect", "command", "auto", "valid", "text"]


class SessionGuide:
    """Walks the operator through build_session() and writes the ground truth (labels.csv): every step with
    its start and end time. Keys: n = skip this step (it is marked invalid), m = the PREVIOUS step went wrong
    (marked invalid), g = pause / resume (paused time has no label and is not scored)."""

    def __init__(self, steps, path, say=None):
        self.steps, self.say = list(steps), say
        self.i, self.t0, self.paused = -1, None, False
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(LABEL_COLUMNS)
        self.prev = None
        self.done = False
        self.warn = ""                 # shown under the prompt (e.g. the simulated person is in the zone)

    def _close_step(self, now, valid=1):
        if 0 <= self.i < len(self.steps) and self.t0 is not None:
            s = self.steps[self.i]
            row = [f"{self.t0:.3f}", f"{now:.3f}", s["seg"], s["kind"], s["expect"], s["command"], s["auto"],
                   valid, s["text"]]
            self.w.writerow(row)
            self.f.flush()
            self.prev = row
        self.t0 = None

    def step(self, now, posture="standing"):
        """Call every frame. Returns a list of actions for the main loop ('drop' / 'lag' = inject a fault)."""
        if self.done or self.paused:
            return []
        if self.t0 is not None and now - self.t0 < self.steps[self.i]["dur"]:
            return []
        self._close_step(now)
        self.i += 1
        if self.i >= len(self.steps):
            self.done = True
            if self.say:
                self.say("Session finished. Thank you.")
            return []
        s = self.steps[self.i]
        if s["standing"] and posture == "lying":       # a moving command needs the robot up first
            self.steps.insert(self.i, _step(s["seg"], "command", f"show STAND: {SESSION_HOWTO['STAND']}",
                                            8.0, "act", "STAND"))
            s = self.steps[self.i]
        self.t0 = now
        if self.say:
            self.say(s["text"].split(":")[0] if s["kind"] == "command" else s["text"])
        return [s["auto"]] if s["auto"] else []

    def key(self, ch, now):
        if ch == "n" and self.t0 is not None:
            self._close_step(now, valid=0)
        elif ch == "m" and self.prev is not None:
            self.w.writerow(self.prev[:7] + [0] + self.prev[8:])     # scorer: a later row with valid 0 wins
            self.f.flush()
        elif ch == "g":
            if self.paused:
                self.paused = False
                if 0 <= self.i < len(self.steps):
                    self.t0 = now                                 # restart the interrupted step
            else:
                self._close_step(now, valid=0)
                self.i -= 1                                       # repeat it after the pause
                self.paused = True

    def banner(self, now):
        if self.done:
            return ["SESSION FINISHED - press q"], (0, 255, 0)
        if self.paused:
            return ["PAUSED - press g to continue"], (0, 165, 255)
        if self.i < 0 or self.t0 is None:
            return ["starting..."], (255, 255, 255)
        s = self.steps[self.i]
        left = max(0.0, s["dur"] - (now - self.t0))
        col = {"act": (0, 255, 0), "either": (0, 255, 255), "halt": (0, 0, 255)}.get(s["expect"], (255, 255, 255))
        lines = [f"SEGMENT {s['seg']}/{len(SESSION_SEGMENTS)}  {SESSION_SEGMENTS[s['seg']]}", f"{s['text']}   ({left:.0f} s)",
                 f"step {self.i + 1}/{len(self.steps)}   keys: n skip  m last step went wrong  g pause"]
        if self.warn:
            lines.append(self.warn)
        return lines, col

    def close(self, now):
        if not self.done:
            self._close_step(now, valid=0 if self.t0 is not None and
                             now - self.t0 < 0.5 * self.steps[self.i]["dur"] else 1)
        self.f.close()


class SessionRecorder:
    """Saves the raw camera frames (before mirroring) with their capture times, plus injected faults."""

    def __init__(self, folder, fps=30.0):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps, self.vw, self.n = fps, None, 0
        self.ff = open(self.dir / "frames.csv", "w", newline="")
        self.fw = csv.writer(self.ff)
        self.fw.writerow(["index", "time"])
        self.qf = open(self.dir / "faults.csv", "w", newline="")
        self.qw = csv.writer(self.qf)
        self.qw.writerow(["time", "kind", "seconds"])

    def frame(self, img, t):
        if self.vw is None:
            h, w = img.shape[:2]
            # Motion-JPEG at high quality: the replay must see nearly the same pixels as the live run (with the
            # default mp4 compression, borderline finger circles were found live but not in the replay)
            self.vw = cv2.VideoWriter(str(self.dir / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (w, h))
            if self.vw.isOpened():
                try:
                    self.vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
                except Exception:
                    pass
            else:
                self.vw = cv2.VideoWriter(str(self.dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not self.vw.isOpened():
                raise SystemExit("could not open a video writer for the session recording")
        self.vw.write(img)
        self.fw.writerow([self.n, f"{t:.4f}"])
        self.n += 1
        if self.n % 30 == 0:
            self.ff.flush()

    def fault(self, t, kind, seconds):
        self.qw.writerow([f"{t:.3f}", kind, seconds])
        self.qf.flush()

    def close(self):
        if self.vw is not None:
            self.vw.release()
        self.ff.close()
        self.qf.close()


class VirtualClock:
    """Replay: time.time() returns the recorded capture time of the frame being processed."""

    def __init__(self, t):
        self.t = float(t)

    def __call__(self):
        return self.t


class VideoReplay:
    """Plays a recorded session back as if it were the camera, on the recorded clock (time.time is replaced).
    A pause between recorded frames (camera stalled, covered, unplugged) is replayed as missing frames, the way
    the live loop saw it (about 0.25 s per failed read)."""

    def __init__(self, folder, start_s=0.0, end_s=0.0):
        self.dir = Path(folder)
        with open(self.dir / "frames.csv") as f:
            self.ts = [float(r["time"]) for r in csv.DictReader(f)]
        if not self.ts:
            raise SystemExit(f"{folder}: no frames recorded")
        vid = self.dir / "video.avi"
        self.cap = cv2.VideoCapture(str(vid if vid.exists() else self.dir / "video.mp4"))
        self.idx, self.done, self.frame_time = 0, False, 0.0
        if end_s > 0:                                   # replay only part of the recording
            self.ts = [t for t in self.ts if t - self.ts[0] <= end_s]
        if start_s > 0:
            t0 = self.ts[0]
            while self.idx < len(self.ts) and self.ts[self.idx] - t0 < start_s:
                self.cap.grab()
                self.idx += 1
        if self.idx >= len(self.ts):
            raise SystemExit("nothing to replay in that time range")
        self.clock = VirtualClock(self.ts[self.idx] - 0.05)
        self.faults = []
        fp = self.dir / "faults.csv"
        if fp.exists():
            with open(fp) as f:
                self.faults = [(float(r["time"]), r["kind"], float(r["seconds"])) for r in csv.DictReader(f)]

    def isOpened(self):
        return self.cap.isOpened()

    realtime = False          # --replay-sim: frames follow the wall clock (the simulator runs in real time)
    offset = 0.0              # wall time - recorded time (realtime mode)

    def due_faults(self, now):
        due = [(q[0] + self.offset, q[1], q[2]) for q in self.faults if q[0] + self.offset <= now]
        self.faults = [q for q in self.faults if q[0] + self.offset > now]
        return due

    def read(self):
        if self.idx >= len(self.ts):
            self.done = True
            return False, None
        if self.realtime:
            real = time.time()
            if not self.offset:
                self.offset = real - self.ts[self.idx]
            target = real - self.offset
            while self.idx < len(self.ts) - 1 and self.ts[self.idx + 1] <= target:
                self.cap.grab()                         # behind: skip frames, as a live camera would
                self.idx += 1
            wait = self.ts[self.idx] - target
            if wait > 0.25:                             # recorded gap: no frame for this read
                time.sleep(0.25)
                return False, None
            if wait > 0:
                time.sleep(wait)
            ok, fr = self.cap.read()
            self.idx += 1
            if not ok:
                self.done = True
                return False, None
            self.frame_time = time.time()
            return True, fr
        nxt = self.ts[self.idx]
        if nxt - self.clock.t > 0.25:                 # recorded gap: no frame for this read
            self.clock.t += 0.25
            return False, None
        ok, fr = self.cap.read()
        self.idx += 1
        if not ok:
            self.done = True
            return False, None
        self.clock.t = max(self.clock.t, nxt)
        self.frame_time = self.clock.t
        return True, fr

    def release(self):
        self.cap.release()


class NullSender:
    """Replay: nothing is sent to a robot or simulator."""

    def send(self, *a, **k):
        pass



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--capture-width", type=int, default=1280,
                    help="ask the laptop camera for this resolution (OpenCV's default on a Mac is often 640x480, "
                         "which looks pixelated and loses far-away hands); 0 = the camera's default")
    ap.add_argument("--capture-height", type=int, default=720)
    ap.add_argument("--display-max", type=int, default=1400,
                    help="shrink the window to at most this many pixels wide (0 = never); only the display")
    ap.add_argument("--camera-url", default="",
                    help="use a network camera instead of the laptop webcam, e.g. the Yanshee's "
                         "http://172.20.10.2:8000/stream.mjpg (find it with: python YanAPI.py <ip> --camera)")
    ap.add_argument("--robot-input", action="store_true",
                    help="OPTION 2: the Yanshee's camera is the ONLY camera: gestures, attention, the operator "
                         "and the people around the robot all come from it (the laptop webcam is not used)")
    ap.add_argument("--camera-zone", action="store_true",
                    help="rule G3 from the camera: any OTHER face closer than --zone-m counts as a person in the "
                         "protective zone (distance from the face size; calibrate with --distance-scale)")
    ap.add_argument("--zone-m", type=float, default=1.5, help="protective zone radius for --camera-zone (m)")
    ap.add_argument("--surround-url", default="",
                    help="OPTION 3: the robot's camera stream used ONLY for the surroundings (people near the "
                         "robot -> rule G3). Gestures and attention keep coming from the laptop camera")
    ap.add_argument("--surround-scale", type=float, default=1.0,
                    help="distance calibration for the robot camera (true distance / shown distance)")
    ap.add_argument("--voice", choices=["auto", "robot", "laptop", "off"], default="auto",
                    help="who speaks the confirmation question: the Yanshee (robot), this laptop (macOS say), or "
                         "nobody. auto: robot with --robot yanshee, otherwise the laptop")
    ap.add_argument("--voice-level", choices=["confirm", "safety"], default=None,
                    help="confirm: only the question | safety: also why a safety rule stopped or blocked the robot "
                         "(default: what you last chose with the buttons, else safety)")
    ap.add_argument("--no-pointing", action="store_true",
                    help="switch off pointing directions (finger left/right = move, finger down = lie down)")
    ap.add_argument("--no-dynamic", action="store_true",
                    help="switch off moving-hand gestures (swipe, circle, wave)")
    ap.add_argument("--cam-height", type=float, default=0.33,
                    help="height of the robot camera above the floor (m); used to find the pointed place")
    ap.add_argument("--cam-pitch", type=float, default=0.0, help="camera tilted down by this many degrees")
    ap.add_argument("--point-flip-z", action="store_true",
                    help="flip the depth of the finger direction if pointing toward / away from the robot is mirrored")
    ap.add_argument("--goto-max", type=float, default=3.5, help="furthest place the robot will go to (m)")
    ap.add_argument("--robot-speed", type=float, default=None,
                    help="how fast the robot really walks forward (m/s) - for the position estimate of GO THERE. "
                         "Measure it: command FORWARD for 5 s and measure the distance. Default 0.30 (sim), 0.06 (Yanshee)")
    ap.add_argument("--robot-turn", type=float, default=None,
                    help="how fast the robot really turns (rad/s). Default 0.5 (sim), 0.35 (Yanshee)")
    ap.add_argument("--stop-min", type=float, default=None,
                    help="confidence from which STOP acts (default: --tau-low, as every other command). A lower value, "
                         "e.g. 0.5, makes a weakly recognised palm / fist still stop the robot")
    ap.add_argument("--point-hold", type=float, default=0.4,
                    help="a pointing finger must stay pointing the same way this long (s) before it counts")
    ap.add_argument("--full-frame-hands", action="store_true",
                    help="look for hands in the whole picture (up to --max-hands) instead of only around the operator")
    ap.add_argument("--max-hands", type=int, default=6,
                    help="how many hands the tracker looks for (all of them are matched to people; only the "
                         "operator's hands give commands)")
    ap.add_argument("--max-faces", type=int, default=6, help="how many faces (people) the tracker looks for")
    ap.add_argument("--single-person", action="store_true",
                    help="old rule: no commands while two or more people are in the working band "
                         "(default in live use: several people may be in view; one is the operator)")
    ap.add_argument("--point-view", choices=("auto", "screen", "facing", "robot"), default="auto",
                    help="what LEFT / RIGHT mean for pointing and swipes: screen = the right of the simulator "
                         "window; facing = the robot faces you (robot camera), your right is its left; robot = the "
                         "robot's own right. auto: facing with --robot-input, else screen")
    ap.add_argument("--circle-deg", type=float, default=400.0,
                    help="how far round (degrees) the index fingertip must go for a turn circle")
    ap.add_argument("--hold-mode", action="store_true",
                    help="movement lasts only while the gesture is shown (default: a movement gesture starts "
                         "the movement and it goes on until STOP, a new command, a safety stop or --max-run)")
    ap.add_argument("--max-run", type=float, default=30.0,
                    help="toggle mode: longest a movement may run by itself (s, 0 = no limit)")
    ap.add_argument("--standoff", type=float, default=COME_STANDOFF,
                    help="COME: the robot stops this far from the operator (m)")
    ap.add_argument("--robot-cam-fov", type=float, default=60.0,
                    help="horizontal field of view of the robot camera (degrees); used to turn the operator's "
                         "position in the image into a bearing for COME")
    ap.add_argument("--models", default="",
                    help="folder holding gesture_mlp.pt, gesture_meta.json, beckon_model.pt, beckon_rule.json "
                         "(default: the files in this folder)")
    ap.add_argument("--beckon-model", default="beckon_model.pt",
                    help="trained beckon recogniser (python collect.py train-beckon); without the file the hand-written rule is used")
    ap.add_argument("--no-beckon", action="store_true", help="switch off the animated COME (beckon) gesture")
    ap.add_argument("--static-speed", type=float, default=1.0,
                    help="a hand moving faster than this (hand sizes per second) is not read as a held "
                         "gesture; it can only be a moving-hand gesture")
    ap.add_argument("--still-range", type=float, default=0.35,
                    help="S2 stillness check: a held command shape (not STOP) counts only while the index fingertip "
                         "stayed within this many hand sizes over the last --still-span seconds")
    ap.add_argument("--still-span", type=float, default=0.3, help="S2 stillness check window (s)")
    ap.add_argument("--no-plausibility", action="store_true",
                    help="ablation: switch off the plausibility rules P1-P4")
    ap.add_argument("--no-stillness", action="store_true",
                    help="switch off the S2 stillness check (a shape counts even while the finger moves)")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--tau-high", type=float, default=0.95)
    ap.add_argument("--tau-low", type=float, default=0.70)
    ap.add_argument("--stable", type=int, default=5)
    ap.add_argument("--confirm-window", type=float, default=3.0,
                    help="seconds the robot waits after asking, before it checks the gesture again")
    ap.add_argument("--confirm-min", type=float, default=None,
                    help="confidence needed at the re-check (default: the lower threshold; "
                         "use 0.95 to require HIGH)")
    ap.add_argument("--hold-grace", type=float, default=0.4,
                    help="seconds a motion survives a brief loss of the gesture")
    ap.add_argument("--max-hold", type=float, default=0.0,
                    help="stop a held motion after this many seconds (0 = no limit)")
    ap.add_argument("--activation", action="store_true",
                    help="require an operator session: show BOTH hands with three fingers to "
                         "start (and again to end) before any command is accepted")
    ap.add_argument("--min-dist", type=float, default=0.3, help="working distance band, nearest (m)")
    ap.add_argument("--max-dist", type=float, default=3.0, help="working distance band, farthest (m)")
    ap.add_argument("--distance-scale", type=float, default=1.0,
                    help="multiply the estimated distance (calibrate against a tape measure)")
    ap.add_argument("--watchdog-halt", type=float, default=1.0,
                    help="seconds without an operator/camera before the robot halts")
    ap.add_argument("--watchdog-lie", type=float, default=15.0,
                    help="seconds without an operator/camera before the robot lies down "
                         "(use a few minutes, e.g. 180, for a real deployment)")
    ap.add_argument("--no-attention", action="store_true",
                    help="do not require the operator to look at the camera")
    ap.add_argument("--yaw-max", type=float, default=25.0, help="max head turn left/right (deg)")
    ap.add_argument("--pitch-max", type=float, default=30.0, help="max head tilt up/down (deg)")
    ap.add_argument("--eye-max", type=float, default=0.6, help="max eye-look score (0..1)")
    ap.add_argument("--no-eyes", action="store_true", help="use head direction only, not the eyes")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--log", default="logs/events.csv")
    # ---- evidence mode
    ap.add_argument("--protocol", action="store_true",
                    help="run the scripted evidence trials (see the EVIDENCE TRIALS section)")
    ap.add_argument("--condition", choices=["R", "H", "A", "B", "C", "L"], default=None,
                    help="R raw per-frame baseline | H HyperPalm's rule (per frame, >= 85%% confidence) | "
                         "A direct mapping (5-frame stability) | "
                         "B threshold+tiers | C full system (default C with --protocol)")
    ap.add_argument("--participant", default="p01", help="id written to the trial files")
    ap.add_argument("--blocks", default="command,context,stop,neutral",
                    help="comma-separated blocks to run")
    ap.add_argument("--reps", type=int, default=5, help="repetitions per command / scenario")
    ap.add_argument("--neutral-seconds", type=float, default=30.0, help="length of each neutral activity")
    ap.add_argument("--second-person", action="store_true",
                    help="include the 'second person in view' context scenario (needs a helper)")
    ap.add_argument("--seed", type=int, default=0, help="trial order seed (keep it equal across conditions)")
    ap.add_argument("--trial-dir", default="logs")
    ap.add_argument("--frame-log", action="store_true", help="also write per-frame processing times")
    ap.add_argument("--sim-world", action="store_true",
                    help="evidence protocol: the person-in-zone / obstacle hazards are REAL objects in the "
                         "simulator (needs sim.py with test objects), not keyboard flags")
    ap.add_argument("--max-frame-age", type=float, default=0.30,
                    help="a camera frame older than this many seconds (capture to decision) is stale and ignored")
    ap.add_argument("--input-timeout", type=float, default=0.5,
                    help="no fresh frame for this long: the robot halts and needs a fresh neutral hand")
    ap.add_argument("--no-pipeline-log", action="store_true",
                    help="do not write the per-frame pipeline log (gesture -> command -> output -> robot)")
    ap.add_argument("--robot", choices=["sim", "yanshee"], default="sim",
                    help="sim: the MuJoCo Go2 (sim.py) | yanshee: a Yanshee robot played as motion clips")
    ap.add_argument("--yanshee-ip", default="192.168.137.148", help="IP address of the Yanshee robot")
    ap.add_argument("--yanshee-list-motions", action="store_true",
                    help="print the motion names stored on the robot, then exit (to find the stand / lie names)")
    ap.add_argument("--yanshee-interrupt", action="store_true",
                    help="stop the clip in progress at once on a stop (YanAPI.stop_play_motion). Off by default: "
                         "stopping in the middle of a step may leave the robot unbalanced - try it carefully")
    ap.add_argument("--yanshee-dry-run", action="store_true",
                    help="print the clips that would be played; no robot and no YanAPI needed")
    ap.add_argument("--yanshee-ir", action="store_true",
                    help="use the infrared sensor as the obstacle-in-path flag (rule G4)")
    ap.add_argument("--yanshee-ir-threshold", type=float, default=500.0,
                    help="infrared distance in mm below this means an obstacle (the sample code uses 500)")
    ap.add_argument("--yanshee-clip-seconds", type=float, default=1.0,
                    help="how long one walk/turn clip lasts (used for the display and the dry run)")
    ap.add_argument("--yanshee-forward", default="walk", help="motion name for FORWARD / COME (walk is played with direction forward)")
    ap.add_argument("--yanshee-turn-left", default="OneStepTurnLeft", help="motion name for TURN LEFT")
    ap.add_argument("--yanshee-turn-right", default="OneStepTurnRight", help="motion name for TURN RIGHT")
    ap.add_argument("--yanshee-stand", default="ResetSwitch", help="motion name for STAND")
    ap.add_argument("--yanshee-lie", default="ResetSwitch", help="motion name for LIE DOWN")
    ap.add_argument("--no-sim-sensors", action="store_true",
                    help="ignore the simulator's zone / obstacle sensors")
    ap.add_argument("--sensor-port", type=int, default=SENSOR_PORT)
    ap.add_argument("--record-session", action="store_true",
                    help="guided ~20 min continuous session (7 segments) saved to sessions/<participant>_<time>/ "
                         "for scoring and replay (python check.py session <dir>)")
    ap.add_argument("--session-segments", default="1,2,3,4,5,6,7", help="which segments to run, e.g. 3,6")
    ap.add_argument("--session-reps", type=int, default=3, help="repeats of each command pair in segment 3")
    ap.add_argument("--session-seed", type=int, default=0)
    ap.add_argument("--variant", default="",
                    help="replay: a name for this replay's settings (kept apart in the logs and the score table)")
    ap.add_argument("--set", action="append", default=[], metavar="SWITCH=0/1",
                    help="replay: change a panel switch, e.g. --set attention=1 (look-at-camera rule on)")
    ap.add_argument("--hand-face-rule", action="store_true",
                    help="switch the hand-on-face rules back on (off by default since 15 Nov): a hand shape on the "
                         "face is ignored, and a moving gesture made by a hand that was on the face (T1) is ignored")
    ap.add_argument("--no-face-guard", action="store_true",
                    help="old behaviour: a moving gesture made with a hand that was on the face is still a command")
    ap.add_argument("--retraction", type=float, default=1.5,
                    help="s after a command (or a STOP palm) in which a moving gesture is taken as the hand coming "
                         "back down, not a new command (0 = old behaviour)")
    ap.add_argument("--palm-dynamic", action="store_true",
                    help="old behaviour: palm swipes / waves / palm circles are commands in live use too")
    ap.add_argument("--no-crop-hold", action="store_true",
                    help="old behaviour: when the operator's face is lost for a frame, look for hands in the whole "
                         "picture at once (this switch breaks the hand tracking, e.g. a hand circling past the face)")
    ap.add_argument("--no-hand-link", action="store_true",
                    help="old behaviour: a finger circle restarts when the hand is lost and found again under the "
                         "other left/right label")
    ap.add_argument("--track-conf", type=float, default=0.5,
                    help="MediaPipe hand presence / tracking confidence (lower = keeps a hand through hard poses "
                         "such as a finger pointed at the camera, but more false hands)")
    ap.add_argument("--circle-r", type=float, default=0.8,
                    help="smallest finger-circle radius, in hand sizes")
    ap.add_argument("--no-posture-attention", action="store_true",
                    help="old behaviour: STAND / LIE DOWN do not need the operator to look at the robot")
    ap.add_argument("--intent-model", default="intent_model.pkl", help="condition L: the trained intent model")
    ap.add_argument("--features", action="store_true",
                    help="write the intent-model features of every frame (always on with --record-session / --replay)")
    ap.add_argument("--no-object-check", action="store_true", help="do not look for objects held in the hand")
    ap.add_argument("--object-every", type=int, default=2, help="run the object detector every N frames")
    ap.add_argument("--object-score", type=float, default=0.35, help="object detector score threshold")
    ap.add_argument("--per-frame-scale", action="store_true",
                    help="old behaviour: the finger path is divided by each frame's own hand size")
    ap.add_argument("--hand-det-conf", type=float, default=0.5,
                    help="MediaPipe palm detection confidence (Jester's small frames: 0.3)")
    ap.add_argument("--no-pose-fallback", action="store_true",
                    help="old behaviour: no body-first search when the hand detector loses a hand")
    ap.add_argument("--pose-always", action="store_true",
                    help="run the body-first search on every frame with fewer than 2 hands, not only after a loss "
                         "(small hands: Jester, far away)")
    ap.add_argument("--replay-from", type=float, default=0.0, help="replay: start this many s into the recording")
    ap.add_argument("--replay-to", type=float, default=0.0, help="replay: stop this many s into the recording (0 = end)")
    ap.add_argument("--no-protective-stop", action="store_true",
                    help="switch off S1 (freeze while a person is inside the protective zone)")
    ap.add_argument("--replay-sim", action="store_true",
                    help="with --replay: play the recording at real speed and drive the simulator with the commands "
                         "(start sim.py first). For watching; the scored comparison uses replays without it")
    ap.add_argument("--replay", default="",
                    help="replay a recorded session folder through --condition R/A/B/C (no simulator, no voice)")
    args = ap.parse_args()
    settings_dir = Path(args.trial_dir)
    session_dir = None
    if args.replay:
        session_dir = Path(args.replay)
        if not (session_dir / "frames.csv").exists():
            raise SystemExit(f"{session_dir}: not a recorded session (no frames.csv)")
        meta_s = json.loads((session_dir / "meta.json").read_text()) if (session_dir / "meta.json").exists() else {}
        keep = {"replay", "record_session", "condition", "camera_url", "camera", "voice", "log", "trial_dir",
                "participant", "robot", "no_sim_sensors", "port", "sensor_port", "protocol", "sim_world",
                "variant", "set", "no_face_guard", "retraction", "palm_dynamic", "no_crop_hold", "no_hand_link",
                "track_conf", "replay_from", "replay_to", "per_frame_scale", "circle_deg", "circle_r",
                "no_posture_attention", "intent_model", "features", "no_object_check", "object_every",
                "object_score", "no_pose_fallback", "hand_face_rule", "replay_sim", "voice",
                "still_range", "still_span", "no_stillness", "models"}
        for k, v in meta_s.get("args", {}).items():
            if k not in keep and hasattr(args, k) and not k.startswith("yanshee"):
                setattr(args, k, v)            # same recogniser / decider settings as the recorded run
        args.condition = args.condition or "C"
        args.participant = (f'{meta_s.get("args", {}).get("participant", "p")}-replay'
                            + (f"-{args.variant}" if args.variant else ""))
        args.replay_robot = meta_s.get("args", {}).get("robot", "sim")
        if args.replay_sim:
            args.participant += "-sim"
            args.robot, args.protocol = "sim", False          # commands go to the simulator, sensors on, voice on
        else:
            args.voice, args.no_sim_sensors, args.robot, args.protocol = "off", True, "sim", False
        args.trial_dir = str(session_dir)
        args.log = str(session_dir / f"events_{args.condition}_{args.participant}.csv")
        settings_dir = session_dir
        for pat in ("events", "pipeline", "presence"):       # a replay starts its own logs from scratch
            fp = session_dir / f"{pat}_{args.condition}_{args.participant}.csv"
            if fp.exists():
                fp.unlink()
    elif args.record_session:
        if args.protocol:
            raise SystemExit("--record-session is a live session; do not combine it with --protocol")
        args.condition = args.condition or "C"
        session_dir = Path("sessions") / f'{args.participant}_{time.strftime("%Y%m%d-%H%M%S")}'
        session_dir.mkdir(parents=True, exist_ok=True)
        args.trial_dir = str(session_dir)
        args.log = str(session_dir / f"events_{args.condition}_{args.participant}.csv")
        (session_dir / "meta.json").write_text(json.dumps({"args": vars(args), "start": time.time()}, indent=1))
        print(f"SESSION -> {session_dir}")
    if args.protocol and args.condition is None:
        args.condition = "C"
    args.object_rule = args.condition in (None, "C")    # O1 (object in the hand) is a rule of C / live use
    if not args.hand_face_rule:
        args.no_face_guard = True                         # T1 off unless --hand-face-rule
    if args.condition in ("R", "H", "A", "B", "L"):
        # the temporal filters of moving gestures (T1 hand on face, T2 retraction, T3 palm movements) belong to
        # the full system C: the baselines keep the plain gesture front-end, and in L the learned model decides
        args.no_face_guard, args.retraction, args.palm_dynamic = True, 0.0, True
        args.no_stillness = True                          # S2 is a filter of the full system C too
    if args.robot_input:
        if not args.camera_url:
            args.camera_url = f"http://{args.yanshee_ip}:8000/stream.mjpg"
        args.camera_zone = True            # other faces in the robot's view = people near the robot (G3)
        args.surround_url = ""
    if args.condition in ("R", "H"):
        args.alpha = 1.0          # no smoothing: the raw prediction of each frame
    if args.yanshee_list_motions:
        import YanAPI
        YanAPI.yan_api_init(args.yanshee_ip)
        print(YanAPI.get_motion_list_value())
        raise SystemExit(0)
    if args.protocol and args.log == "logs/events.csv":
        args.log = f"{args.trial_dir}/events_{args.condition}_{args.participant}.csv"

    ensure_model()
    mdir = Path(args.models).expanduser() if args.models else Path(".")
    if args.models:
        print(f"MODELS from {mdir}")
        if args.beckon_model == "beckon_model.pt":
            args.beckon_model = str(mdir / "beckon_model.pt")
    with open(mdir / "gesture_meta.json") as f:
        meta = json.load(f)
    mean = np.array(meta["mean"], dtype=np.float32)
    std = np.array(meta["std"], dtype=np.float32)
    T = float(meta["temperature"])
    model = build_model()
    model.load_state_dict(torch.load(mdir / "gesture_mlp.pt", map_location="cpu"))
    model.eval()

    dkw = dict(hold_grace=args.hold_grace, max_hold=args.max_hold, confirm_min=args.confirm_min,
               attention_required=not args.no_attention, operator_checks=not args.no_attention,
               min_dist=args.min_dist, max_dist=args.max_dist,
               watchdog_halt=args.watchdog_halt, watchdog_lie=args.watchdog_lie,
               session_required=args.activation, max_frame_age=args.max_frame_age,
               input_timeout=args.input_timeout)
    if args.condition:
        decider = make_decider(args.condition, args.tau_high, args.tau_low, args.stable,
                               args.confirm_window, **dkw)
        print(f"CONDITION {args.condition}: " + {"R": "RAW per-frame baseline (no smoothing, no stability, no checks)",
              "H": "HyperPalm's rule (one frame >= 85%)",
              "A": "direct mapping (no threshold, no checks)",
              "B": "confidence tiers + robot-state rule", "C": "full system",
              "L": "learned intent model + fixed safety layer"}[args.condition])
    else:
        decider = Decider(args.tau_high, args.tau_low, args.stable, args.confirm_window, **dkw)
    decider.max_run, decider.standoff = args.max_run, args.standoff
    # several people in view: allowed in live use; the scripted trials keep the original single-person rule
    decider.multi_person = not args.single_person and not args.protocol
    # everything we built is part of C: the baselines R / A / H only recognise a gesture and execute it
    decider.plausibility = (not args.protocol and args.condition in (None, "C")
                            and not getattr(args, "no_plausibility", False))
    decider.protective_stop = (not args.no_protective_stop and not args.protocol
                               and args.condition in (None, "C", "L"))
    decider.posture_attention = (not args.protocol and not args.no_posture_attention and not args.no_attention
                                 and args.condition != "L")
    intent = None
    if args.condition == "L":
        import pickle
        if not Path(args.intent_model).exists():
            raise SystemExit(f"condition L needs a trained model ({args.intent_model}): python collect.py train-intent")
        with open(args.intent_model, "rb") as f_:
            bundle = pickle.load(f_)
        if bundle.get("frame_names") != intent_frame_names():
            raise SystemExit(f"{args.intent_model} was trained on other features: train it again")
        intent = IntentDetector(bundle)
        print(f"INTENT MODEL {args.intent_model}: trained on {', '.join(bundle.get('people', []))} "
              f"({len(bundle.get('sessions', []))} session(s)), threshold {intent.threshold}")
    optrack = OperatorTracker(grace=1.5)
    circle_by_hand = not args.protocol        # live: the circling hand chooses the turn side
    decider.view_mode = (args.point_view if args.point_view != "auto"
                         else ("facing" if args.robot_input else "screen"))
   # the operator keeps the role through short occlusions
    if not args.protocol:
        SHAPE_TO_COMMAND.update(LIVE_SHAPE_OVERRIDES)
        STOP_SHAPES[:] = LIVE_STOP_SHAPES
        DROPPED_SHAPES.update(LIVE_DROPPED_SHAPES)
        print("LIVE GESTURES: two fingers and three fingers mean NOTHING (replaced by the beckon and the finger "
              "circle); WAVE at the robot = start / end an operator session")
        decider.session_hint = "wave at the robot (while looking at it) to start"
        print("LIVE GESTURES: STOP = open palm only (a fist is no longer STOP; two fists = LIE DOWN)")
        DYNAMIC_TO_COMMAND.update(LIVE_DYNAMIC_OVERRIDES)
        print("LIVE GESTURES: ONE FINGER pointed at the camera, draw a circle: RIGHT hand -> TURN RIGHT, "
              "LEFT hand -> TURN LEFT (until STOP)")
        print("LIVE GESTURES: one finger UP -> STAND (no FORWARD gesture; walk with COME / GO THERE / pointing)")
    if args.stop_min is not None:
        decider.tau_stop = args.stop_min
    _yan = args.robot == "yanshee" or getattr(args, "replay_robot", "") == "yanshee"
    decider.dr = {"speed": args.robot_speed if args.robot_speed else (0.06 if _yan else 0.30),
                  "turn": args.robot_turn if args.robot_turn else (0.35 if _yan else 0.5), "quantised": _yan}
    if _yan:
        decider.align_tol = 0.30     # one turn clip is a large step: do not try to face the operator within 5 degrees
    runner = None
    if args.protocol:
        runner = TrialRunner(decider, args.condition, args.participant, out_dir=args.trial_dir,
                             blocks=[b.strip() for b in args.blocks.split(",") if b.strip()],
                             reps=args.reps, seed=args.seed, neutral_s=args.neutral_seconds,
                             second_person=args.second_person, activation=args.activation,
                             use_scene=args.sim_world)
        print(f"{len(runner.trials)} trials -> {runner.trial_path}")
    frame_rows, t_last_frame = [], None
    if args.robot == "yanshee" and args.sim_world:
        raise SystemExit("--sim-world needs the simulator; with --robot yanshee use the keyboard flags")
    yan = None
    if args.robot == "yanshee":
        fwd = {"name": args.yanshee_forward, "repeat": 1}
        if args.yanshee_forward == "walk":
            fwd["direction"] = "forward"
        yan = YansheeLink(args.yanshee_ip, dry_run=args.yanshee_dry_run,
                          motions={"FORWARD": fwd, "COME": dict(fwd),
                                   "TURN LEFT": {"name": args.yanshee_turn_left},
                                   "TURN RIGHT": {"name": args.yanshee_turn_right},
                                   "SPIN LEFT": {"name": args.yanshee_turn_left},
                                   "SPIN RIGHT": {"name": args.yanshee_turn_right}},
                          stand_motion=args.yanshee_stand, lie_motion=args.yanshee_lie,
                          use_ir=args.yanshee_ir, ir_threshold=args.yanshee_ir_threshold,
                          clip_seconds=args.yanshee_clip_seconds, interrupt=args.yanshee_interrupt)
        print(f"ROBOT: Yanshee at {args.yanshee_ip}" + (" (DRY RUN: nothing is sent)" if args.yanshee_dry_run else ""))
    sender = (NullSender() if (args.replay and not args.replay_sim)
              else (yan if yan else CommandSender(port=args.port)))
    # simulated sensors from the simulator (person in the zone, obstacle in the path). In the evidence
    # protocol they are only used with --sim-world, so a walking person cannot disturb the trials.
    sensors = None
    use_flags = args.sim_world or not args.protocol
    if yan:
        sensors = yan
        use_flags = True
    elif not args.no_sim_sensors:
        try:
            sensors = SensorReceiver(port=args.sensor_port)
        except OSError as exc:
            print(f"WARNING: could not listen for simulator sensors on port {args.sensor_port} ({exc})")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_file:
        log.writerow(["time", "command", "confidence", "decision", "reason", "person_in_zone",
                      "obstacle_in_path", "bystander", "fault", "posture"])

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        # multi-person live use: the hand tracker only looks at a crop around the OPERATOR, so 2 hands are enough
        # (looking for more makes MediaPipe re-run its palm detector on every frame: slower, choppier tracking)
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2 if (not args.single_person and not args.protocol and not args.full_frame_hands)
        else max(2, args.max_hands),
        min_hand_detection_confidence=args.hand_det_conf, min_hand_presence_confidence=args.track_conf,
        min_tracking_confidence=args.track_conf)
    if args.replay:
        cap = VideoReplay(session_dir, args.replay_from, args.replay_to)
        if args.replay_sim:
            cap.realtime = True          # the simulator runs in real time: play the video at its real speed
        else:
            time.time = cap.clock        # every part of the pipeline now runs on the recorded clock
        print(f"REPLAY {session_dir}  condition {args.condition}  ({len(cap.ts)} frames, "
              f"{(cap.ts[-1] - cap.ts[0]) / 60:.1f} min)")
    elif args.camera_url:
        if yan is not None and not args.yanshee_dry_run and hasattr(yan.api, "start_camera_stream"):
            print("starting the robot's camera stream:", yan.api.start_camera_stream())
            time.sleep(1.0)
        cap = StreamReader(args.camera_url)
        print(f"CAMERA: network stream {args.camera_url}")
        end_wait = time.time() + 8
        while not cap.isOpened() and time.time() < end_wait:
            time.sleep(0.2)
        if not cap.isOpened():
            raise SystemExit("Could not open the camera stream. Find the right address with: "
                             "python YanAPI.py <robot ip> --camera")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit("Could not open the camera (check macOS camera permission).")
        if args.capture_width and args.capture_height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.capture_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.capture_height)
            cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"CAMERA {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"at {cap.get(cv2.CAP_PROP_FPS):.0f} fps (requested {args.capture_width}x{args.capture_height})")

    import sys as _sys
    vmode = args.voice
    if vmode == "auto":
        vmode = ("robot" if (yan is not None and not args.yanshee_dry_run) else
                 ("laptop" if _sys.platform == "darwin" else "off"))
        if args.protocol:
            vmode = "off"            # scripted trials stay silent unless --voice is given explicitly
    settings_path = settings_dir / "ui_settings.json"
    if session_dir is not None and args.record_session and settings_path.exists():
        import shutil
        shutil.copy(settings_path, session_dir / "ui_settings.json")     # the replay uses the same switches
    saved = load_settings(settings_path)
    for kv in args.set:                 # replay variants: e.g. --set attention=1
        k_, _, v_ = kv.partition("=")
        saved[k_.strip()] = v_.strip().lower() in ("1", "true", "on", "yes")
        print(f"SETTING {k_.strip()} = {saved[k_.strip()]}")
    if args.set:
        settings_path = Path(args.trial_dir) / "ui_settings_variant.json"     # do not overwrite the real settings
    live_robot = yan is not None and not args.yanshee_dry_run
    if args.voice == "auto" and not args.protocol and saved.get("voice") in ("off", "laptop", "robot"):
        vmode = saved["voice"]
        if vmode == "robot" and not live_robot:
            vmode = "laptop" if _sys.platform == "darwin" else "off"
    if args.record_session and args.voice == "auto" and vmode == "off":
        vmode = "robot" if live_robot else ("laptop" if _sys.platform == "darwin" else "off")
        print("VOICE: on for the guided session (the prompts are spoken; --voice off to silence)")
    vstate = {"level": args.voice_level or saved.get("voice_level") or "safety"}
    speaker = Speaker(vmode, yan.api if live_robot else None)
    print(f"VOICE: {vmode}" + (f" ({vstate['level']})" if vmode != "off" else "")
          + "   (change it with the buttons)")
    if yan is not None:
        if not args.yanshee_ir and saved.get("ir"):
            yan.use_ir = True
        if not args.yanshee_interrupt and saved.get("interrupt"):
            yan.interrupt = True
    if not args.activation and "session" in saved:
        decider.session_required = bool(saved["session"])
    surround = None

    def start_surround():
        """Option 3: use the robot's camera for the surroundings (people near the robot)."""
        nonlocal surround
        if surround is not None or yan is None:
            return
        url = args.surround_url or f"http://{args.yanshee_ip}:8000/stream.mjpg"
        if not args.yanshee_dry_run and hasattr(yan.api, "start_camera_stream"):
            print("starting the robot's camera stream:", yan.api.start_camera_stream())
            time.sleep(1.0)
        surround = SurroundWatcher(url, args.surround_scale, fov_deg=args.robot_cam_fov)
        print(f"SURROUNDINGS camera ON: {url}  zone {args.zone_m} m")

    def stop_surround():
        nonlocal surround
        if surround is not None:
            surround.close()
            surround = None
        w_ = decider.world
        w_.person_in_zone, w_.fault, w_.fault_reason = False, False, ""
        decider.target_source, decider.target = False, None
        print("SURROUNDINGS camera OFF")

    if not args.robot_input and (args.surround_url or (yan is not None and saved.get("surround"))):
        start_surround()

    click = {"pt": None}
    view = {"s": 1.0}                    # display scale (a big camera picture is shown smaller to fit the screen)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click["pt"] = (int(x / view["s"]), int(y / view["s"]))

    cv2.namedWindow("gesture_controller")
    cv2.setMouseCallback("gesture_controller", on_mouse)
    voice_modes = (["robot"] if live_robot else []) + (["laptop"] if _sys.platform == "darwin" else []) + ["off"]

    def ui_buttons():
        quiet = runner is not None          # during scripted trials only the safety buttons work
        face_on = face_options is not None
        b = [{"id": "estop", "label": "EMERGENCY STOP  (x)", "kind": "danger"},
             {"id": "session", "label": "Operator session", "kind": "toggle",
              "on": decider.session_required, "enabled": not quiet},
             {"id": "attention", "label": "Attention check", "kind": "toggle",
              "on": bool(decider.attention_required and face_on), "enabled": face_on and not quiet},
             {"id": "pointing", "label": "Pointing directions", "kind": "toggle",
              "on": feat["pointing"], "enabled": not quiet},
             {"id": "dynamic", "label": "Moving-hand gestures", "kind": "toggle",
              "on": feat["dynamic"], "enabled": not quiet},
             {"id": "beckon", "label": "Beckon = COME", "kind": "toggle",
              "on": feat["beckon"], "enabled": not quiet},
             {"id": "lrswap", "label": "Swap left/right", "kind": "toggle",
              "on": bool(decider.lateral_swap), "enabled": not quiet},
             {"id": "toggle", "label": "Keep moving (no need to hold)", "kind": "toggle",
              "on": bool(decider.toggle), "enabled": not quiet}]
        if yan is not None:
            if not args.robot_input:
                b += [{"id": "surround", "label": "Robot camera zone", "kind": "toggle",
                       "on": surround is not None, "enabled": not quiet}]
            b += [{"id": "ir", "label": "Obstacle sensor (IR)", "kind": "toggle",
                   "on": yan.use_ir, "enabled": not quiet},
                  {"id": "interrupt", "label": "Stop clip at once", "kind": "toggle",
                   "on": yan.interrupt, "enabled": not quiet}]
        b += [{"id": "voice", "label": f"Voice: {speaker.mode}  (click)", "kind": "action"},
              {"id": "voice_level", "label": "Voice says why", "kind": "toggle",
               "on": vstate["level"] == "safety", "enabled": speaker.mode != "off"},
              {"id": "drop", "label": "Test: camera dropout 2 s", "kind": "action"},
              {"id": "lag", "label": "Test: late frames 2 s", "kind": "action"},
              {"id": "quit", "label": "Quit  (q)", "kind": "action"}]
        return b

    def ui_save():
        save_settings(settings_path, {
            "session": decider.session_required, "attention": bool(decider.attention_required),
            "voice": speaker.mode, "voice_level": vstate["level"],
            "ir": bool(yan.use_ir) if yan is not None else False,
            "interrupt": bool(yan.interrupt) if yan is not None else False,
            "surround": surround is not None, "pointing": feat["pointing"], "dynamic": feat["dynamic"],
            "beckon": feat["beckon"], "lrswap": bool(decider.lateral_swap), "toggle": bool(decider.toggle)})

    # toggle mode (a command keeps going until STOP) in every condition, so R / A / B / C differ only in how they
    # choose commands, not in how a command behaves (since 15 Nov; before, R and A were hold-to-move).
    # Off during scripted trials, or with --hold-mode.
    decider.toggle = (not args.hold_mode and not args.protocol and bool(saved.get("toggle", True)))
    decider.lateral_swap = bool(saved.get("lrswap", False)) and not args.protocol
    print(f"LEFT / RIGHT are seen from: {decider.view_mode}" + ("  (swapped by the button)" if decider.lateral_swap else ""))
    feat = {"pointing": (not args.no_pointing) and bool(saved.get("pointing", True)),
            "dynamic": (not args.no_dynamic) and bool(saved.get("dynamic", True)),
            "beckon": (not args.no_beckon) and bool(saved.get("beckon", True))}
    beck = BeckonDetector(args.beckon_model, rule_path=str(mdir / "beckon_rule.json"))
    print(f"BECKON (animated COME): {'learned model' if beck.source == 'learned' else 'hand-written rule (no beckon_model.pt)'}")
    if beck.has("raise") or beck.has("lower"):
        print("LEARNED MOVING GESTURES: " + ", ".join(f"{c} -> {LEARNED_TO_COMMAND[c]}" for c in beck.classes[1:])
              + "  (they replace the rule-based swipe up / swipe down)")
    tracker = DynamicTracker(kinds=("wave", "swipe") if not args.protocol else ("circle", "wave", "swipe"))
    # live: the turn is a circle drawn with ONE FINGER (pointing at the camera); its fingertip path is followed
    # separately, with a smaller circle allowed (a fingertip circle is small compared with the hand)
    ftracker = DynamicTracker(window=2.0, cooldown=1.2, min_r=args.circle_r, kinds=("circle",), min_turn=args.circle_deg)
    finger_quiet_until = {}
    last_point = {}                      # hand -> last time it showed a pointing shape (up / down / left / right)
    wave_fired = {"t": -1e9}             # last operator-session wave
    circle_done_until = {}               # hand -> time until which pointing is ignored (a circle just ended)
    crop_seen_t = -1e9
    ft_last = {}                         # finger-circle track -> (time, x, y, hand size) last seen
    trace = {"n": 0, "crop": 0, "keys": "", "tips": [], "rescued": 0}     # per-frame hand tracking, written to the pipeline log
    pcam = None                          # camera model for the pointed place, built from the first frame
    point_hist = deque(maxlen=6)
    point_seen_t = 0.0
    point_goal = None                    # steady pointed place (fwd, left), drawn on the picture
    dyn_hold = {"cmd": None, "left": 0, "conf": 0.0}     # a moving-hand gesture, fed to the decider for a few frames
    dyn_last = {"name": "", "t": 0.0}
    point_info = {}
    point_since = {}                     # hand -> (pointing label, since when) for --point-hold
    prev_crop = None                     # region around the operator where hands are looked for
    trail = deque(maxlen=40)
    drop_until = lag_until = 0.0     # [d] / [f] fault injection: camera dropout, late frames
    LAG_S = 0.8
    hist = deque(maxlen=180)         # (t, cmd vx, cmd wz, measured vx, measured wz) for the strip chart
    last_dec = {"e": None, "t": 0.0}
    smooth = {}               # real hand name -> smoothed probabilities
    recent = deque(maxlen=7)  # last events shown on screen
    start, last_ts = time.time(), -1

    retract = {"t": -1e9}           # last command executed / STOP palm shown (T2 retraction window)
    face_touch = {}                 # hand -> last time it was on the face (T1)

    def note_ignored(cmd, conf, why, now):
        """A moving gesture that was recognised but is not taken as a command (T1-T3); logged, not spoken."""
        e = {"time": now, "command": cmd, "confidence": conf, "decision": "IGNORED", "reason": why}
        recent.appendleft((e, now))
        log.writerow([f"{time.time():.3f}", cmd, round(conf, 3), "IGNORED", why, 0, 0, 0, 0, decider.posture])
        print(f"IGNORED  {cmd:10s} {why}")

    def moving_ok(kind, hand, t, cmd, conf):
        """Temporal checks for a MOVING gesture (beckon, raise, lower, circle) before it reaches the decider."""
        hu = holding_until.get(hand) if hand is not None else None
        if cmd == "OPERATOR":
            return True      # the wave only starts / ends a session (no robot movement); a fast-waving palm is
                             # often taken for a phone by the object detector
        if args.object_rule and hu and t < hu[0]:
            note_ignored(cmd, conf, f"O1 the hand is holding a {hu[1]}", t)
            return False
        if not args.no_face_guard and kind != "raise" and hand is not None and t - face_touch.get(hand, -1e9) < 1.0:
            note_ignored(cmd, conf, "T1 the hand was on the face just before (scratching, drinking, hair)", t)
            return False
        if args.retraction > 0 and t - retract["t"] < args.retraction:
            note_ignored(cmd, conf, f"T2 hand coming back after a command ({t - retract['t']:.1f} s ago)", t)
            return False
        return True

    def record(events, now):
        w = decider.world
        for e in events:
            if e["decision"] == "EXECUTE":
                retract["t"] = now
            recent.appendleft((e, now))
            if e["decision"] != "STATE":
                last_dec["e"], last_dec["t"] = e, now
            log.writerow([f"{time.time():.3f}", e["command"], e["confidence"], e["decision"],
                          e["reason"], int(w.person), int(w.obstacle),
                          int(w.bystander), int(w.fault), decider.posture])
            print(f'{e["decision"]:8s} {e["command"]:10s} {e["reason"]}')
            if e["decision"] != "STATE":
                speaker.say(voice_phrase(e, vstate["level"]), now)
        log_file.flush()

    def record_state(now):
        """State changes (NEUTRAL / ACTIVE / STOPPED) go to the same log and the on-screen list."""
        for tr in decider.drain_transitions():
            record([{"time": now, "command": tr["to"], "confidence": 0.0, "decision": "STATE",
                     "reason": f'{tr["from"]} -> {tr["to"]}: {tr["reason"]}'}], now)

    pipe_file = pipe = None
    if not args.no_pipeline_log:
        pp = Path(args.trial_dir) / f"pipeline_{args.condition or 'X'}_{args.participant}.csv"
        pp.parent.mkdir(parents=True, exist_ok=True)
        pnew = not pp.exists()
        pipe_file = open(pp, "a", newline="")
        pipe = csv.writer(pipe_file)
        if pnew:
            pipe.writerow(["time", "frame_age_ms", "injected", "seen", "confidence", "state", "decision",
                           "accepted_cmd", "cmd_vx", "cmd_vy", "cmd_wz", "robot_vx", "robot_vy",
                           "robot_wz", "robot_posture", "robot_height", "feedback_age_ms", "hands", "crop", "hand_keys",
                           "fingertips", "rescued"])
        print(f"pipeline log -> {pp}")
        # presence log: is the operator in view, frame by frame - measures how long the operator is normally out
        # of view, which is how the watchdog times are chosen (python check.py absences)
        prp = Path(args.trial_dir) / f"presence_{args.condition or 'X'}_{args.participant}.csv"
        prnew = not prp.exists()
        pres_file = open(prp, "a", newline="")
        pres = csv.writer(pres_file)
        if prnew:
            pres.writerow(["time", "operator_found", "faces", "robot_moving", "posture"])
        print(f"presence log -> {prp}")

    def pipe_rows(now, seen, conf, injected, vx, vy, wz, robot):
        """One row per loop: gesture seen -> state -> accepted command -> controller output -> robot."""
        r = robot or {}
        age = sensors.age(now) if sensors else None
        dec = last_dec["e"]["decision"] if last_dec["e"] and now - last_dec["t"] < 1e-6 else ""
        if pipe:
            pipe.writerow([f"{now:.3f}", round(decider.frame_age * 1000, 1), injected, seen,
                           round(conf, 3), decider.state, dec,
                           decider.motion["cmd"] if decider.motion else "",
                           round(vx, 3), round(vy, 3), round(wz, 3),
                           r.get("vx", ""), r.get("vy", ""), r.get("wz", ""), r.get("posture", ""),
                           r.get("height", ""), round(age * 1000) if age is not None else "",
                           trace["n"], trace["crop"], trace["keys"], ";".join(trace["tips"]), trace["rescued"]])
            trace["n"], trace["crop"], trace["keys"], trace["tips"] = 0, 0, "", []
        hist.append((now, vx, wz, r.get("vx"), r.get("wz")))

    face_options = None
    if not args.no_attention:
        ensure_face_model()
        face_options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=max(3, args.max_faces),
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    att = {"ok": True, "yaw": None, "pitch": None, "eye": None, "reason": ""}

    obj_options = None
    if not args.no_object_check and ensure_object_model():
        obj_options = vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(OBJECT_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO, max_results=5, score_threshold=args.object_score,
            category_allowlist=list(HOLDABLE))
    objects, obj_n = [], 0
    holding_until = {}                  # hand -> (until, object name)
    feat_file = feat_w = None
    if args.features or args.record_session or args.replay:
        fpath = Path(args.trial_dir) / f"features_{args.condition or 'X'}_{args.participant}.csv"
        feat_file = open(fpath, "w", newline="")
        feat_w = csv.writer(feat_file)
        feat_w.writerow(["time"] + intent_frame_names())
        print(f"features -> {fpath}")
    last_face = {"box": None, "t": -1e9}

    recorder = guide = None
    fault_seen = (0.0, 0.0)
    if args.record_session:
        recorder = SessionRecorder(session_dir)
        segs = [int(x) for x in args.session_segments.split(",") if x.strip()]
        steps = build_session(segs, reps=args.session_reps, seed=args.session_seed, goto=args.robot_input)
        guide = SessionGuide(steps, session_dir / "labels.csv", say=lambda txt: speaker.say(txt, time.time()))
        print(f"{len(steps)} guided steps, about {sum(x['dur'] for x in steps) / 60:.0f} min")

    with contextlib.ExitStack() as stack:
        landmarker = stack.enter_context(vision.HandLandmarker.create_from_options(options))
        face_landmarker = (stack.enter_context(vision.FaceLandmarker.create_from_options(face_options))
                           if face_options else None)
        pose_lm = hand_img_lm = None
        if not args.no_pose_fallback and ensure_pose_model():
            try:
                pose_lm = stack.enter_context(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
                    running_mode=vision.RunningMode.IMAGE, num_poses=1)))
                hand_img_lm = stack.enter_context(vision.HandLandmarker.create_from_options(
                    vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                                                 running_mode=vision.RunningMode.IMAGE, num_hands=1,
                                                 min_hand_detection_confidence=0.3,
                                                 min_hand_presence_confidence=0.3)))
                print("BODY-FIRST HAND SEARCH: on (when a hand is lost)" + (" - every frame" if args.pose_always else ""))
            except Exception as exc:
                pose_lm = None
                print(f"WARNING: body-first hand search not available ({exc})")
        hand_hist = deque()
        obj_detector = None
        if obj_options is not None:
            try:
                obj_detector = stack.enter_context(vision.ObjectDetector.create_from_options(obj_options))
            except Exception as exc:
                print(f"WARNING: object detector not available ({exc}); the object-in-hand check is off")
        if face_landmarker is not None and not args.no_attention and "attention" in saved:
            decider.attention_required = bool(saved["attention"])
        while True:
            ok, frame = cap.read()
            if args.replay:
                if cap.done:
                    break
                for t_q, kind_q, sec_q in cap.due_faults(time.time()):   # re-apply the recorded fault injections
                    if kind_q == "drop":
                        drop_until = t_q + sec_q
                    else:
                        lag_until = t_q + sec_q
            t_read = getattr(cap, "frame_time", 0.0) if (args.camera_url or args.replay) and ok else time.time()
            t_read = t_read or time.time()        # capture time of this frame
            if recorder is not None and ok:
                recorder.frame(frame, t_read)     # raw frame, before the dropout injection and the mirroring
            if recorder is not None and (drop_until, lag_until) != fault_seen:
                if drop_until != fault_seen[0]:
                    recorder.fault(drop_until - 2.0, "drop", 2.0)
                if lag_until != fault_seen[1]:
                    recorder.fault(lag_until - 2.0, "lag", 2.0)
                fault_seen = (drop_until, lag_until)
            if ok and t_read < drop_until:
                ok = False                        # [d] injected camera dropout
            if not ok:
                # perception lost: halt, let the timeouts and the watchdog count, keep trying
                now = time.time()
                decider.set_faces([], now, perception_ok=False)
                record(decider.tick(now), now)
                record_state(now)
                sender.send(0.0, 0.0, 0.0, "STOP", decider.posture, decider.stand_count,
                            decider.session_id, runner.scene if runner else "world")
                if sensors:
                    sensors.poll(now)
                pipe_rows(now, "-", 0.0, "DROPOUT" if t_read < drop_until else "NO FRAME", 0.0, 0.0, 0.0,
                          sensors.robot(now) if sensors else None)
                blank = np.zeros((240, 640, 3), dtype=np.uint8)
                put(blank, "NO CAMERA FRAMES" + (" (injected dropout)" if t_read < drop_until else ""),
                    (20, 110), (0, 0, 255), 0.8, 2)
                put(blank, f"controller state: {decider.state}  ({decider.state_reason})", (20, 150),
                    (255, 255, 255), 0.6, 1)
                cv2.imshow("gesture_controller", blank)
                if cv2.waitKey(50) & 0xFF in (ord("q"), 27):
                    break
                continue
            t0 = time.perf_counter()
            frame_dt = (t0 - t_last_frame) * 1000 if t_last_frame is not None else float("nan")
            t_last_frame = t0
            mlp_s = 0.0
            frame = cv2.flip(frame, 1)  # same mirror convention as the recorder
            h, w = frame.shape[:2]
            if args.robot_input and (pcam is None or pcam.w != w):
                pcam = PointCamera(w, h, args.robot_cam_fov, args.cam_height, args.cam_pitch)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = max(last_ts + 1, int((time.time() - start) * 1000))
            last_ts = ts
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t1 = time.perf_counter()
            faces = []   # (distance m, matrix, blendshapes) for every face seen
            face_boxes = []
            if face_landmarker is not None:
                fres = face_landmarker.detect_for_video(mp_image, ts)
                face_boxes = [face_box(fl, w, h) for fl in (fres.face_landmarks or [])]
                for i, M in enumerate(fres.facial_transformation_matrixes or []):
                    shapes = {c.category_name: c.score for c in fres.face_blendshapes[i]} \
                        if fres.face_blendshapes and i < len(fres.face_blendshapes) else {}
                    fx = float(np.mean([p_.x for p_ in fres.face_landmarks[i]])) if fres.face_landmarks else 0.5
                    fb = face_box(fres.face_landmarks[i], w, h, expand=0.0) if (fres.face_landmarks and
                                                                           i < len(fres.face_landmarks)) else None
                    faces.append((face_distance_m(M, args.distance_scale), M, shapes, fx, fb))
            t2 = time.perf_counter()
            in_band = [f for f in faces if args.min_dist <= f[0] <= args.max_dist]
            op_idx = None
            if decider.multi_person:
                # several people may be in view: choose / follow ONE operator; only their hands count
                cands = [(i, f[0], f[4], assess(f[1], f[2], args.yaw_max, args.pitch_max, args.eye_max,
                                                 not args.no_eyes)["ok"])
                         for i, f in enumerate(faces) if f[4] is not None and args.min_dist <= f[0] <= args.max_dist]
                op_idx = optrack.choose(cands, time.time())
                op = faces[op_idx] if op_idx is not None else None
                op_ok = op is not None
                for i, f in enumerate(faces):
                    if f[4] is not None:
                        x0, y0, x1, y1 = map(int, f[4])
                        mine = i == op_idx
                        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 200, 0) if mine else (140, 140, 140), 2 if mine else 1)
                        put(frame, "OPERATOR" if mine else "other", (x0, max(12, y0 - 6)),
                            (0, 200, 0) if mine else (140, 140, 140), 0.45, 1)
            else:
                op_ok = len(in_band) == 1
                if len(in_band) == 1:
                    op = in_band[0]
                else:
                    op = min(faces, key=lambda f: f[0]) if faces else None
            surr_txt, surr_bad = "", False
            if surround is not None:
                now_s = time.time()
                fresh_s, inzone_s, near_s = surround.status(args.zone_m)
                n_s = len(surround.faces)
                cb = surround.bearings
                if fresh_s and n_s == 1 and len(cb) == 1:      # exactly one person in view: that is who COME goes to
                    decider.set_target(True, cb[0], near_s, now_s)
                    if decider.motion is not None and decider.motion["cmd"] == "COME":
                        inzone_s = False                         # the person being approached is not an intruder
                else:
                    decider.set_target(False, 0.0, -1.0, now_s)
                decider.world.person_in_zone = inzone_s
                decider.world.fault = not fresh_s
                decider.world.fault_reason = ("" if fresh_s else
                                              "G6 robot camera lost: cannot check for people near the robot")
                if not fresh_s:
                    surr_txt, surr_bad = "robot camera: NO IMAGE - movement blocked", True
                else:
                    surr_txt = (f"robot camera: {len(surround.faces)} face(s), nearest "
                                f"{near_s:.2f} m" if near_s is not None else "robot camera: nobody in view")
                    surr_txt += f" | zone {args.zone_m} m: " + ("PERSON IN ZONE" if inzone_s else "clear")
                    surr_bad = inzone_s
            elif args.camera_zone:
                if args.robot_input and args.camera_url:
                    # the robot's own camera: where the operator is, for COME. The frame is mirrored below,
                    # so a face right of centre in the shown picture is to the robot's LEFT (positive bearing).
                    one = op_ok
                    decider.set_target(one, (op[3] - 0.5) * math.radians(args.robot_cam_fov) if (one and op) else 0.0,
                                       op[0] if (one and op) else -1.0, time.time())
                others = [f for f in faces if op is None or f is not op]
                decider.world.person_in_zone = any(f[0] <= args.zone_m for f in others)
                cam_zone_info = ("others: " + ", ".join(f"{f[0]:.1f} m" for f in others)) if others else "no other face"
            if face_landmarker is not None:
                att = assess(op[1], op[2], args.yaw_max, args.pitch_max, args.eye_max,
                             not args.no_eyes) if op else assess(None, None)

            if not args.no_pipeline_log:
                found = (op_idx is not None) if decider.multi_person else bool(op_ok)
                pres.writerow([f"{time.time():.3f}", int(found), len(faces), int(decider.motion is not None),
                               decider.posture])
            # hands: in multi-person live use only in a region around the operator (their reach), so other people's
            # hands are never tracked and the tracker does not hunt for extra hands every frame
            crop_box = None
            if (decider.multi_person and not args.full_frame_hands and op is not None and len(op) > 4
                    and op[4] is not None):
                crop_box = operator_crop(op[4], w, h, prev_crop)
                crop_seen_t = t_read
            elif prev_crop is not None and not args.no_crop_hold and t_read - crop_seen_t < 1.5:
                # the face is hidden for a moment (often by the hand drawing a circle in front of it): keep the
                # same region, so the hand tracker can keep following the hand instead of starting again
                crop_box = prev_crop
            prev_crop = crop_box
            if crop_box is not None:
                cx0, cy0, cx1, cy1 = crop_box
                sub = np.ascontiguousarray(rgb[cy0:cy1, cx0:cx1])
                rc = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=sub), ts)
                result = crop_result_to_frame(rc, crop_box, w, h)
                cv2.rectangle(frame, (cx0, cy0), (cx1 - 1, cy1 - 1), (90, 90, 90), 1)
            else:
                result = landmarker.detect_for_video(mp_image, ts)
            trace["rescued"] = 0
            if pose_lm is not None:
                nh = len(result.hand_landmarks or [])
                recent_n = max([n for t_, n in hand_hist if t_read - t_ < 0.6] + [0])
                if nh < recent_n or (args.pose_always and nh < 2):
                    have = [(hl[0].x * w, hl[0].y * h) for hl in (result.hand_landmarks or [])]
                    found = pose_hand_rescue(rgb, crop_box, have, pose_lm, hand_img_lm, w, h)
                    if found:
                        result = _HandResult(list(result.hand_landmarks or []) + [f_[0] for f_ in found],
                                             list(result.handedness or []) + [f_[1] for f_ in found],
                                             list(getattr(result, "hand_world_landmarks", None) or []) +
                                             [f_[2] for f_ in found])
                        trace["rescued"] = len(found)
                hand_hist.append((t_read, len(result.hand_landmarks or [])))
                while hand_hist and t_read - hand_hist[0][0] > 1.0:
                    hand_hist.popleft()
            if obj_detector is not None:
                obj_n += 1
                if obj_n % max(1, args.object_every) == 0:
                    ores = obj_detector.detect_for_video(mp_image, ts)
                    objects = []
                    for dd in ores.detections:
                        bb = dd.bounding_box
                        cat = dd.categories[0]
                        objects.append((bb.origin_x, bb.origin_y, bb.origin_x + bb.width, bb.origin_y + bb.height,
                                        cat.category_name, cat.score))
                for (ox0, oy0, ox1, oy1, oname, osc) in objects:
                    cv2.rectangle(frame, (int(ox0), int(oy0)), (int(ox1), int(oy1)), (0, 200, 255), 1)
                    put(frame, f"{oname} {osc:.2f}", (int(ox0), max(12, int(oy0) - 4)), (0, 200, 255), 0.45)
            hands, seen = {}, set()
            hand_data = {}
            fkeys_now, ft_key_of = set(), {}
            point_info = {}
            # which person does each hand belong to? (multi-person mode: only the operator's hands give commands)
            owner_boxes = [f[4] for f in faces if f[4] is not None] if decider.multi_person else []
            box_to_face = [i for i, f in enumerate(faces) if f[4] is not None] if decider.multi_person else []
            others_hands = 0
            hand_order = list(range(len(result.hand_landmarks)))
            if len(hand_order) > 2:   # bigger (nearer) hands first, so a duplicate label keeps the nearer hand
                hand_order.sort(key=lambda k: -np.linalg.norm(
                    np.array([result.hand_landmarks[k][9].x * w, result.hand_landmarks[k][9].y * h]) -
                    np.array([result.hand_landmarks[k][0].x * w, result.hand_landmarks[k][0].y * h])))
            for hi in hand_order:
                lms, handed = result.hand_landmarks[hi], result.handedness[hi]
                if decider.multi_person and owner_boxes:
                    pts_o = np.array([[l.x * w, l.y * h] for l in lms])
                    ob = hand_owner(pts_o, owner_boxes)
                    if op_idx is None or ob is None or box_to_face[ob] != op_idx:
                        others_hands += 1
                        for a_, b_ in ((0, 5), (5, 9), (9, 13), (13, 17), (17, 0), (0, 9)):
                            cv2.line(frame, tuple(map(int, pts_o[a_])), tuple(map(int, pts_o[b_])), (140, 140, 140), 1)
                        continue          # someone else's hand (or nobody's): not a command
                feats = hand_features(lms, w, h)
                if feats is None:
                    continue
                name = real_hand(handed[0].category_name)
                if name in seen:      # two detections with the same label: skip the second
                    continue
                seen.add(name)
                x = ((feats - mean) / std).astype(np.float32)
                t_m = time.perf_counter()
                with torch.no_grad():
                    logits = model(torch.tensor(x[None])).numpy()[0]
                mlp_s += time.perf_counter() - t_m
                p = softmax(logits, T)
                prev = smooth.get(name)
                s = p if prev is None else args.alpha * p + (1 - args.alpha) * prev
                smooth[name] = s
                label = int(s.argmax())
                hands[name] = (CLASSES[label], float(s[label]))
                shown_label, shown_conf = CLASSES[label], float(s[label])
                pts = np.array([[l.x * w, l.y * h] for l in lms])
                if feat["pointing"]:
                    pt = pointing_from_points(pts)
                    if pt is not None:
                        point_info[name] = pt
                        if pt["dir"] != "up":       # pointing up is the trained one-finger gesture (STAND live, FORWARD in trials)
                            hands[name] = (f"point_{pt['dir']}", pt["conf"])
                            shown_label, shown_conf = f"point {pt['dir']}", pt["conf"]
                            if args.robot_input and pcam is not None:
                                # robot camera: where on the floor is the finger pointing?
                                wl = None
                                if (getattr(result, "hand_world_landmarks", None) and hi < len(result.hand_world_landmarks)
                                        and result.hand_world_landmarks[hi] is not None):
                                    wl = np.array([[q.x, q.y, q.z] for q in result.hand_world_landmarks[hi]])
                                fd = op[0] if (op is not None and op_ok) else None
                                gt = pointing_target(pts, wl, pcam, fd, -1.0 if args.point_flip_z else 1.0,
                                                     max_range=args.goto_max)
                                if gt is not None:
                                    point_hist.append(gt)
                                    point_seen_t = time.time()
                                    if gt["kind"] == "down":
                                        hands[name] = ("point_down", pt["conf"]); shown_label = "point DOWN (lie down)"
                                    else:
                                        hands[name] = ("point_goto", pt["conf"])
                                        shown_label = f"point -> {gt['fwd']:.1f} m ahead, {gt['left']:+.1f} m left"
                                else:
                                    hands[name] = ("none", 1.0)     # out of range / unclear: not a command
                hsize = float(np.linalg.norm(pts[9] - pts[0]))
                if hsize > 1e-6:
                    ctr = pts[[0, 5, 9, 13, 17]].mean(axis=0)
                    tracker.push(name, t_read, ctr[0] / hsize, -ctr[1] / hsize)
                    trail.append((int(ctr[0]), int(ctr[1]), t_read))
                    if not args.protocol:
                        # the INDEX FINGERTIP is followed all the time (whatever the hand shape - the shape check
                        # failed too often with the finger pointed at the camera); a circle it draws is the turn
                        # the same hand may come back from a short loss with the other left/right label (a finger
                        # pointed at the camera is hard to read): continue its circle instead of starting again
                        fkey = name
                        lastk = ft_last.get(name)
                        if not args.no_hand_link and (lastk is None or t_read - lastk[0] > 0.6):
                            for k_, (tk, xk, yk, hk) in ft_last.items():
                                if (k_ != name and k_ not in fkeys_now and k_ not in seen and 0 < t_read - tk <= 0.6
                                        and np.hypot(pts[8][0] - xk, pts[8][1] - yk) < 1.5 * max(hk, hsize)):
                                    fkey = k_
                                    break
                        fkeys_now.add(fkey)
                        ft_key_of[name] = fkey
                        ft_last[fkey] = (t_read, float(pts[8][0]), float(pts[8][1]), hsize)
                        if args.per_frame_scale:      # old: each point divided by its own frame's hand size
                            ftracker.push(fkey, t_read, pts[8][0] / hsize, -pts[8][1] / hsize)
                        else:
                            ftracker.push(fkey, t_read, pts[8][0], -pts[8][1], hsize)
                        cv2.circle(frame, (int(pts[8][0]), int(pts[8][1])), 5, (255, 0, 255), 2)
                        prog = ftracker.circle_progress(fkey)
                        trace["tips"].append(f"{fkey[0]}:{pts[8][0]:.1f},{pts[8][1]:.1f},{hsize:.1f},{prog:.0f}")
                        if prog >= 120 and ftracker.recent_path(fkey) > 0.6:
                            # it is going round: not a held pose (a finger up would be STAND), and the palm's
                            # movement is not a wave / swipe
                            finger_quiet_until[name] = t_read + 0.7
                            tracker.clear(name)
                        if prog >= 90:
                            put(frame, f"circle {prog:.0f} / {ftracker.min_turn:.0f} deg", (int(pts[8][0]) + 10,
                                int(pts[8][1]) - 10), (255, 0, 255), 0.5, 1)
                        if t_read < finger_quiet_until.get(name, 0.0) and (
                                decider.motion is None or hands[name][0] not in STOP_SHAPES):
                            # (a finger pointed at the camera can look like a fist; while the robot moves a
                            # fist / palm still always stops it)
                            hands[name] = ("none", 1.0)
                            shown_label = "finger circle..."
                if feat["beckon"]:
                    beck.push(name, t_read, pts)
                # a hand on the face is not a gesture (only STOP still counts: stopping is always safe)
                on_face = hand_on_face(pts, face_boxes)
                if on_face:
                    face_touch[name] = t_read
                held = hand_holding(pts, objects) if objects else None
                if held:
                    holding_until[name] = (t_read + 0.8, held)        # the detector runs every few frames
                hu = holding_until.get(name)
                holding = hu[1] if (hu and t_read < hu[0]) else None
                hand_data[name] = (pts, [float(v) for v in smooth[name]], on_face, holding is not None)
                if holding and args.object_rule and hands[name][0] not in STOP_SHAPES:
                    # O1: a hand holding a phone / bottle / cup is busy, not commanding (an open palm = STOP
                    # still counts: stopping is always safe)
                    hands[name] = ("none", 1.0)
                    shown_label, shown_conf = f"holding {holding} (ignored)", 1.0
                if args.hand_face_rule and hands[name][0] not in ("fist", "open", "none") and on_face:
                    hands[name] = ("none", 1.0)
                    shown_label, shown_conf = "hand on face (ignored)", 1.0
                fk_ = ft_key_of.get(name, name)
                if (not args.protocol and not args.no_stillness and decider.motion is None
                        and hands[name][0] not in STOP_SHAPES and hands[name][0] != "none"
                        and not hands[name][0].startswith("point_")):
                    # S2: a held command shape must be HELD: a finger that only passes through "one" (counting,
                    # a thumb up, the start of a wave) is not STAND. STOP is exempt, and while the robot moves
                    # nothing is held back (a raised finger then means STOP). Pointing has its own check below.
                    ext_ = ftracker.extent(fk_, args.still_span)
                    if ext_ is None or ext_ > args.still_range:
                        hands[name] = ("none", 1.0)
                        shown_label = f"{shown_label} (hold still...)"
                if hands[name][0].startswith("point_"):
                    last_point[name] = t_read          # for the learned raise / lower: see below
                # pointing must be held a moment in the same direction: a finger that only passes through a
                # pointing shape (touching the face, reaching for something) is not a command
                # pointing vs drawing a circle (both use one finger): pointing = the fingertip is STILL; a fingertip
                # that moves (or just finished a circle) is drawing, never pointing
                if hands[name][0].startswith("point_") and not args.protocol and (
                        ftracker.speed(ft_key_of.get(name, name)) > 0.8 or
                        t_read < circle_done_until.get(ft_key_of.get(name, name), 0.0)):
                    hands[name] = ("none", 1.0)
                    point_since.pop(name, None)
                    shown_label = "finger moving (circle?)"
                if hands[name][0].startswith("point_"):
                    ps = point_since.get(name)
                    if ps is None or ps[0] != hands[name][0]:
                        point_since[name] = (hands[name][0], t_read)
                    if t_read - point_since[name][1] < args.point_hold:
                        shown_label = f"{shown_label} (hold...)"
                        hands[name] = ("none", 1.0)
                else:
                    point_since.pop(name, None)
                draw_hand(frame, lms, w, h)
                px, py = int(lms[0].x * w), int(lms[0].y * h)
                put(frame, f"{name[0]}: {shown_label} {shown_conf:.2f}", (max(5, px - 50), py + 28),
                    (255, 255, 0), 0.6, 2)
            trace["n"], trace["crop"] = len(seen), int(crop_box is not None)
            trace["keys"] = "+".join(f"{n}>{k}" if n != k else n for n, k in sorted(ft_key_of.items()))
            for name in list(smooth):
                if name not in seen:
                    del smooth[name]
            for name in list(tracker.tr):
                if name not in seen:
                    tracker.clear(name)
            hand_speed = max((tracker.speed(n) for n in seen), default=0.0)
            beckon_busy = False
            if args.robot_input:
                if time.time() - point_seen_t > 0.5:
                    point_hist.clear()
                point_goal = steady_target([g for g in point_hist if g["kind"] != "down"][-5:]) if point_hist else None
                if point_goal is not None:
                    decider.set_goal_candidate(point_goal[0], point_goal[1], time.time())
                    mk = pcam.project(*point_goal) if pcam else None
                    if mk:
                        cv2.circle(frame, (mk[0], mk[1]), 14, (0, 165, 255), 3)
                        cv2.drawMarker(frame, mk, (0, 165, 255), cv2.MARKER_CROSS, 22, 2)
            if feat["beckon"]:
                for n in list(beck.buf):
                    if n not in seen:
                        beck.clear(n)
                robot_moving = decider.motion is not None
                for n in seen:
                    if n in hands and beck.active(n, t_read):
                        if robot_moving and hands[n][0] in STOP_SHAPES:
                            continue    # SAFETY: while the robot moves, a palm / fist is always a STOP - even if
                                        # the hand just rose into it (which looks like the start of a "raise")
                        hands[n] = ("none", 1.0)     # fingers curling in and out: not a held palm / fist (STOP)
                # context: while the robot lies down only STAND is valid, so only "raise" may be read (a dip
                # before raising the hand must not be taken for "lower" and use up the gesture)
                bk = beck.detect(t_read, allowed={"raise"} if decider.posture == "lying" else None)
                if bk and bk["name"] in ("raise", "lower") and not args.protocol:
                    pointing = [n for n, tp in last_point.items() if t_read - tp < 0.8
                                and (bk.get("hand") in (None, n))]
                    if pointing:
                        # a hand that is POINTING (e.g. down = LIE DOWN) is not raising or lowering itself: the
                        # learned motion model never saw an upside-down pointing hand and read it as "raise"
                        note_ignored(LEARNED_TO_COMMAND[bk["name"]], bk["conf"],
                                     f"T4 the hand is pointing, not {'raising' if bk['name'] == 'raise' else 'lowering'}",
                                     t_read)
                        bk = None
                beckon_busy = bk is not None or t_read - beck.last_fire < 1.0 or \
                    any(beck.likely(n, t_read) >= 0.35 for n in seen)
                if bk and not moving_ok(bk["name"], bk.get("hand"), t_read, LEARNED_TO_COMMAND[bk["name"]], bk["conf"]):
                    bk = None
                if bk:
                    tracker.clear()
                    cmd_bk = LEARNED_TO_COMMAND[bk["name"]]
                    dyn_hold = {"cmd": cmd_bk, "left": args.stable + 1, "conf": bk["conf"]}
                    dyn_last = {"name": bk["name"], "t": time.time()}
                    print(f"{bk['name'].upper()} ({beck.source}) {bk['conf']:.2f} -> {cmd_bk}")
            if feat["dynamic"]:
                for n in seen:
                    if n in hands and tracker.speed(n) > args.static_speed:
                        if decider.motion is not None and hands[n][0] in STOP_SHAPES:
                            continue                # SAFETY: a STOP shape is never ignored while the robot moves
                        hands[n] = ("none", 1.0)    # a moving hand is not a held gesture
                dev = tracker.detect(t_read)
                if (dev and not args.protocol and not args.palm_dynamic
                        and dev["name"] not in ("swipe_up", "swipe_down", "wave")):
                    # live vocabulary: the turn is the FINGER circle; palm swipes / waves / palm circles are not
                    # commands (they came from stretching, pushing hair back, bending down)
                    note_ignored(DYNAMIC_TO_COMMAND.get(dev["name"], dev["name"]), dev["conf"],
                                 f"T3 palm {dev['name']} is not a live gesture", t_read)
                    dev = None
                if not args.protocol and (decider.session_required or args.activation):
                    # the operator-session wave: palm OR fingertips going side to side (a wrist wave moves the
                    # fingertips much more than the palm centre); at most one toggle per 3 s
                    if t_read - wave_fired["t"] > 3.0:
                        for n in seen:
                            if tracker.wave_live(n) or ftracker.wave_live(ft_key_of.get(n, n)):
                                dev = {"name": "wave", "conf": 0.97, "hand": n}
                                wave_fired["t"] = t_read
                                tracker.clear(n)
                                ftracker.clear(ft_key_of.get(n, n))
                                print(f"WAVE ({n} hand) -> OPERATOR")
                                break
                    elif dev and dev["name"] == "wave":
                        dev = None
                if not args.protocol:
                    fdev = ftracker.detect(t_read)
                    if fdev:
                        circle_done_until[fdev["hand"]] = t_read + 1.0
                        dev = fdev               # a finger circle (turn) takes the place of a palm gesture
                if dev and feat["beckon"] and ((dev["name"] == "swipe_up" and beck.has("raise")) or
                                               (dev["name"] == "swipe_down" and beck.has("lower"))):
                    dev = None            # the learned raise / lower gestures replace these two rules
                if dev and feat["beckon"] and beckon_busy and not (dev["name"] == "wave" and bk is None):
                    # a beckon moves the hand too: do not turn it into a swipe / wave / circle
                    print(f"(moving gesture {dev['name']} ignored: it looks like a beckon)")
                    dev = None
                if dev:
                    dcmd = DYNAMIC_TO_COMMAND[dev["name"]]
                    if circle_by_hand and dev["name"].startswith("circle"):
                        # live: the HAND that draws the circle picks the side (either way round):
                        # right hand -> turn right, left hand -> turn left
                        dcmd = "TURN RIGHT" if dev.get("hand") == "Right" else "TURN LEFT"
                    if not args.protocol and not moving_ok(dev["name"], dev.get("hand"), t_read, dcmd, dev["conf"]):
                        dev = None
                if dev:
                    dyn_hold = {"cmd": dcmd, "left": args.stable + 1, "conf": dev["conf"]}
                    dyn_last = {"name": dev["name"], "t": time.time()}
                    print(f"MOVING GESTURE  {dev['name']} {dev.get('hand', '')} ({dev['conf']:.2f}) -> {dyn_hold['cmd']}")
            else:
                tracker.clear()

            now = time.time()
            sens_ok = sensors.poll(now) if sensors else False
            decider.world.sim_person = bool(use_flags and sensors and sensors.person_in_zone(now))
            decider.world.sim_obstacle = bool(use_flags and sensors and sensors.obstacle_in_path(now))
            rob = sensors.last.get("robot", {}) if sensors else {}
            if decider.view_mode == "screen" and sens_ok and "view_az" in rob:
                decider.set_view(rob["view_az"], rob.get("yaw", 0.0), now)
            if use_flags and sensors and sens_ok and "people" in sensors.last:
                decider.world.people, decider.world.people_t = sensors.last["people"], now
            if use_flags and sensors and sens_ok and sensors.last.get("scan"):
                decider.world.scan, decider.world.scan_t = [tuple(x) for x in sensors.last["scan"]], now
            if surround is None and use_flags and sensors and "operator_dist" in sensors.last:
                lsx = sensors.last
                decider.set_target(sens_ok and lsx.get("operator_visible", False), lsx.get("operator_bearing", 0.0),
                                   lsx.get("operator_dist", -1.0), now)
            if runner:
                runner.sensed = {"ok": sens_ok, "person": decider.world.sim_person,
                                 "obstacle": decider.world.sim_obstacle}
            obs_cmd, conf = command_from_hands(hands)
            if obs_cmd == "STOP" and conf >= args.tau_low:
                retract["t"] = now          # the hand will come down from the palm next: not a "lower"
            if feat["beckon"] and obs_cmd == "COME":
                obs_cmd, conf = None, 0.0               # COME is the beckon now, not the two-finger pose
            moving_cmd = False
            if (feat["dynamic"] or feat["beckon"]) and dyn_hold["left"] > 0 and dyn_hold["cmd"]:
                obs_cmd, conf = dyn_hold["cmd"], dyn_hold["conf"]
                dyn_hold["left"] -= 1
                moving_cmd = True
            decider.set_attention(att["ok"], now)
            decider.set_faces([f[0] for f in faces], now,
                              operator_found=(op_idx is not None) if decider.multi_person else None)
            if feat_w is not None or intent is not None:
                fbox = op[4] if (op is not None and len(op) > 4 and op[4] is not None) else None
                if fbox is not None:
                    last_face["box"], last_face["t"] = fbox, now
                elif now - last_face["t"] < 1.0:
                    fbox = last_face["box"]
                op_found = (op_idx is not None) if decider.multi_person else bool(op_ok)
                fvec = intent_frame(hand_data, fbox, att, len(faces), op_found, decider, now, w, h)
                if feat_w is not None:
                    feat_w.writerow([f"{now:.3f}"] + [f"{v:.4f}" for v in fvec])
                if intent is not None:
                    # condition L: the learned model chooses the command; an open palm is STOP whatever it says
                    lc, lp = intent.push(now, fvec)
                    if obs_cmd == "STOP" and conf >= args.tau_low:
                        pass
                    else:
                        obs_cmd, conf, moving_cmd = lc, (lp if lc else 0.0), False
                        if lc:
                            print(f"INTENT   {lc} ({lp:.2f})")
            t3 = time.perf_counter()
            late = LAG_S if now < lag_until else 0.0      # [f] injected late frames
            events = decider.update(obs_cmd, conf, now, frame_time=t_read - late, moving=moving_cmd)
            record(events, now)
            record_state(now)
            if runner:
                record(runner.step(now, obs_cmd, conf, events), now)
            t4 = time.perf_counter()

            vx, vy, wz, label = decider.velocity(now)
            if guide is not None:
                # the simulated person inside the protective zone blocks every command (G3): the session would
                # then measure that rule only. Warn, so the simulator can be restarted with --no-patrol.
                guide.warn = ("WARNING: simulated person in the robot's zone - the robot is frozen (S1). "
                              "Restart sim.py with --no-patrol" if decider.world.sim_person else "")
                for act in guide.step(now, decider.posture):
                    if act == "drop":
                        drop_until = now + 2.0
                    elif act == "lag":
                        lag_until = now + 2.0
            if runner and not runner.robot_enabled:
                vx, vy, wz, label = 0.0, 0.0, 0.0, "STOP"
            sender.send(vx, vy, wz, label, decider.posture, decider.stand_count, decider.session_id,
                        runner.scene if runner else "world")
            robot = sensors.robot(now) if sensors else None
            injected = "LAG" if late else ""
            pipe_rows(now, obs_cmd or "-", conf, injected, vx, vy, wz, robot)
            t5 = time.perf_counter()
            frame_rows.append((f"{now:.3f}", round(frame_dt, 2), round((t1 - t0) * 1000, 2),
                               round((t2 - t1) * 1000, 2), round(mlp_s * 1000, 2),
                               round((t4 - t3) * 1000, 2), round((t5 - t0) * 1000, 2)))

            # ---- on-screen panel
            cv2.rectangle(frame, (0, 0), (w, 206), (0, 0, 0), -1)
            if obs_cmd is None:
                shown = "two different gestures: no command" if is_conflict(hands) else "-"
            elif decider.cmd_run < args.stable:
                shown = f"{obs_cmd}  {conf:.2f}  (settling {decider.cmd_run}/{args.stable})"
            else:
                tier = "HIGH" if conf >= args.tau_high else ("MEDIUM" if conf >= args.tau_low else "LOW")
                shown = f"{obs_cmd}  {conf:.2f}  {tier}"
            put(frame, f"seen: {shown}", (10, 20), (255, 255, 255), 0.6, 2)
            if decider.pending:
                left = max(0.0, args.confirm_window - (now - decider.pending["t"]))
                state, scol = (f'CONFIRM {decider.pending["cmd"]}? keep showing it - re-check in {left:.1f}s',
                               (0, 165, 255))
            elif decider.motion:
                state, scol = f'EXECUTING {decider.motion["cmd"]} (keep the gesture shown)', (0, 200, 0)
            elif now < decider.estop_until:
                state, scol = "EMERGENCY STOP", (0, 0, 255)
            elif decider.state == "STOPPED":
                state, scol = f"STOPPED - {decider.state_reason}; show a neutral hand to continue", (0, 0, 255)
            else:
                state, scol = "NEUTRAL - ready", (200, 200, 200)
            put(frame, f"state: {state}", (10, 42), scol, 0.6, 2)
            put(frame, f"posture: {decider.posture} (sent to the simulator)", (10, 64))
            wf = decider.world
            flags = (f'[p] person {"ON" if wf.person else "off"}  '
                     f'[o] obstacle {"ON" if wf.obstacle else "off"}  '
                     f'[b] bystander {"ON" if wf.bystander else "off"}  '
                     f'[l] fault {"ON" if wf.fault else "off"}  [x] e-stop')
            put(frame, flags, (10, 86), (0, 255, 255), 0.5)
            put(frame, f"tau_high {args.tau_high}  tau_low {args.tau_low}  T {T:.2f}", (10, 108),
                (180, 180, 180), 0.45)
            if args.no_attention or not decider.attention_required:
                put(frame, "attention: not required  [a] to require", (10, 130), (180, 180, 180), 0.5)
            elif att["yaw"] is None:
                put(frame, f"attention: NOT LOOKING ({att['reason']})  [a] off", (10, 130), (0, 0, 255), 0.55, 2)
            else:
                nums = f"yaw {att['yaw']:+.0f} pitch {att['pitch']:+.0f} eyes {att['eye']:.2f}"
                if decider.attentive():
                    put(frame, f"attention: LOOKING ({nums})  [a] off", (10, 130), (0, 200, 0), 0.55, 2)
                else:
                    put(frame, f"attention: NOT LOOKING - {att['reason']} ({nums})", (10, 130), (0, 0, 255), 0.55, 2)
            if args.no_attention:
                put(frame, "operator checks: off (--no-attention)", (10, 152), (180, 180, 180), 0.5)
            else:
                lost = decider.lost_seconds(now)
                if lost > 0:
                    left = max(0.0, args.watchdog_lie - lost)
                    put(frame, f"operator: LOST {lost:.1f}s - halted; lying down in {left:.0f}s",
                        (10, 152), (0, 0, 255), 0.55, 2)
                elif decider.n_in_band == 1:
                    dd = f"{decider.nearest:.1f} m" if decider.nearest is not None else "?"
                    put(frame, f"operator: 1 person in band ({dd}, band {args.min_dist}-{args.max_dist} m)",
                        (10, 152), (0, 200, 0), 0.55, 2)
                elif decider.n_in_band >= 2 and decider.multi_person and op_idx is not None:
                    put(frame, f"operator: chosen ({op[0]:.1f} m) - {decider.faces_total - 1} other person(s) "
                               f"ignored, {others_hands} other hand(s)", (10, 152), (0, 200, 0), 0.55, 2)
                elif decider.n_in_band >= 2:
                    put(frame, f"operator: {decider.n_in_band} people in the band - "
                               + ("operator not found" if decider.multi_person else "no commands"),
                        (10, 152), (0, 0, 255), 0.55, 2)
                else:
                    put(frame, "operator: nobody in the band", (10, 152), (0, 0, 255), 0.55, 2)
            if args.activation:
                if decider.session_active:
                    put(frame, "session: ACTIVE (" + ("wave" if "three" in DROPPED_SHAPES else "both hands three fingers")
                        + " to end)", (10, 174), (0, 200, 0), 0.55, 2)
                else:
                    put(frame, "session: INACTIVE - " + ("wave at the robot to start" if "three" in DROPPED_SHAPES
                                                         else "show BOTH hands with three fingers to start"),
                        (10, 174), (0, 165, 255), 0.55, 2)
            if surround is not None:
                put(frame, surr_txt, (10, 218), (0, 0, 255) if surr_bad else (0, 200, 0), 0.5, 1)
            gtxt = []
            if feat["pointing"]:
                gtxt.append("pointing: " + (", ".join(f"{n[0]} {p['dir']} ({p['conf']:.2f})"
                                                       for n, p in point_info.items()) or "-"))
            if feat["dynamic"] or feat["beckon"]:
                ago = time.time() - dyn_last["t"]
                gtxt.append(f"hand speed {hand_speed:.1f}/s" + (f" | last moving gesture: {dyn_last['name']} "
                                                                f"({ago:.0f}s ago)" if dyn_last["name"] and ago < 30 else ""))
                pts_trail = [(x, y) for x, y, tt in trail if t_read - tt < 1.5]
                for a_, b_ in zip(pts_trail, pts_trail[1:]):
                    cv2.line(frame, a_, b_, (0, 200, 255), 2)
            if gtxt:
                put(frame, "  |  ".join(gtxt), (10, 240), (255, 200, 0), 0.5, 1)
            if decider.motion is not None and decider.toggle and decider.motion.get("until") is None:
                mc = decider.motion["cmd"]
                tg = decider.target
                extra = ""
                if mc == "COME" and decider.target_source:
                    extra = (f" | operator {tg['dist']:.1f} m, {math.degrees(tg['bearing']):+.0f} deg"
                             if tg and tg["visible"] else " | looking for the operator...")
                if decider.motion.get("detour"):
                    extra += " | GOING AROUND AN OBSTACLE"
                put(frame, f"MOVING ({mc}) until STOP{extra}", (10, 262), (0, 165, 255), 0.55, 2)
            if args.camera_zone and surround is None:
                opd = f"{op[0]:.2f} m" if op else "none"
                put(frame, f"camera sensing: operator {opd} | {cam_zone_info} | zone {args.zone_m} m: "
                           f"{'PERSON IN ZONE' if decider.world.person_in_zone else 'clear'}",
                    (10, 218), (0, 0, 255) if decider.world.person_in_zone else (0, 200, 0), 0.5, 1)
            if sensors is not None:
                if sens_ok:
                    ls = sensors.last
                    put(frame, f"simulator sensors: person {ls.get('person_dist', -1):.1f} m"
                               f"{' IN ZONE' if ls.get('person_in_zone') else ''} | obstacle "
                               f"{'%.1f m AHEAD' % ls['obstacle_dist'] if ls.get('obstacle_in_path') else 'path clear'}",
                        (10, 196), (0, 0, 255) if (ls.get("person_in_zone") or ls.get("obstacle_in_path")) else (0, 200, 0),
                        0.5, 1)
                else:
                    put(frame, "simulator sensors: not received (is the simulator running with test objects?)",
                        (10, 196), (180, 180, 180), 0.5)
            for i, (e, t_ev) in enumerate(list(recent)[:6]):
                txt = f'{e["decision"]} {e["command"]}'
                if e["reason"]:
                    txt += f': {e["reason"]}'
                put(frame, txt, (10, h - 12 - 20 * i), DECISION_COLOR.get(e["decision"], (255, 255, 255)), 0.5)

            if runner or guide is not None:
                lines, col = (runner or guide).banner(now)
                y0 = 212
                cv2.rectangle(frame, (0, y0), (w, y0 + 34 * len(lines) + 10), (0, 0, 0), -1)
                for i, ln in enumerate(lines):
                    put(frame, ln, (10, y0 + 28 + 34 * i), col if i == 1 else (255, 255, 255),
                        0.85 if i == 1 else 0.6, 2 if i == 1 else 1)
            frame = np.vstack([frame, pipeline_strip(
                w, now, obs_cmd, conf, decider, last_dec, (vx, vy, wz, label), robot,
                sensors.age(now) if sensors else None, hist, injected, drop_until, lag_until, args)])
            panel, rects = draw_panel(frame.shape[0], ui_buttons(), frame.shape[1], (
                f"condition {args.condition}   robot: {'Yanshee' if yan is not None else 'simulator'}",
                "keys: x stop   q quit"))
            shown = np.hstack([frame, panel])
            view["s"] = min(1.0, args.display_max / shown.shape[1]) if args.display_max else 1.0
            if view["s"] < 1.0:
                shown = cv2.resize(shown, None, fx=view["s"], fy=view["s"], interpolation=cv2.INTER_AREA)
            cv2.imshow("gesture_controller", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if runner and key in (ord(" "), ord("r")):
                runner.key(chr(key), now)
            if guide is not None and key in (ord("n"), ord("m"), ord("g")):
                guide.key(chr(key), now)
            if key == ord("x"):
                record(decider.emergency_stop(now), now)
                record_state(now)
            elif key == ord("d"):
                drop_until = time.time() + 2.0      # simulate 2 s without camera frames
            elif key == ord("f"):
                lag_until = time.time() + 2.0       # simulate 2 s of frames that arrive 0.8 s late
            elif runner and key in (ord("p"), ord("o"), ord("b"), ord("l")):
                pass      # in evidence mode the protocol sets the simulated flags
            elif key == ord("p"):
                wf.person_in_zone = not wf.person_in_zone
            elif key == ord("o"):
                wf.obstacle_in_path = not wf.obstacle_in_path
            elif key == ord("b"):
                wf.bystander = not wf.bystander
            elif key == ord("l"):
                wf.fault = not wf.fault
            elif key == ord("a"):
                decider.attention_required = not decider.attention_required
            if click["pt"] is not None:
                px, py = click["pt"]
                click["pt"] = None
                hit = next((r for r in rects if r["enabled"] and r["x0"] <= px <= r["x1"]
                            and r["y0"] <= py <= r["y1"]), None)
                if hit is not None:
                    bid = hit["id"]
                    if bid == "estop":
                        record(decider.emergency_stop(now), now)
                        record_state(now)
                    elif bid == "session":
                        decider.session_required = not decider.session_required
                    elif bid == "attention":
                        decider.attention_required = not decider.attention_required
                    elif bid == "pointing":
                        feat["pointing"] = not feat["pointing"]
                    elif bid == "beckon":
                        feat["beckon"] = not feat["beckon"]
                        beck.clear()
                    elif bid == "lrswap":
                        decider.lateral_swap = not decider.lateral_swap
                    elif bid == "toggle":
                        decider.toggle = not decider.toggle
                    elif bid == "dynamic":
                        feat["dynamic"] = not feat["dynamic"]
                        dyn_hold = {"cmd": None, "left": 0, "conf": 0.0}
                    elif bid == "surround":
                        stop_surround() if surround is not None else start_surround()
                    elif bid == "ir" and yan is not None:
                        yan.use_ir = not yan.use_ir
                        if not yan.use_ir:
                            yan.last["obstacle_in_path"] = False
                    elif bid == "interrupt" and yan is not None:
                        yan.interrupt = not yan.interrupt
                    elif bid == "voice":
                        i = voice_modes.index(speaker.mode) if speaker.mode in voice_modes else -1
                        speaker.mode = voice_modes[(i + 1) % len(voice_modes)]
                        speaker.api = yan.api if (speaker.mode == "robot" and live_robot) else None
                        speaker.say("Voice on.", time.time() + 100) if speaker.mode != "off" else None
                    elif bid == "voice_level":
                        vstate["level"] = "confirm" if vstate["level"] == "safety" else "safety"
                    elif bid == "drop":
                        drop_until = time.time() + 2.0
                    elif bid == "lag":
                        lag_until = time.time() + 2.0
                    elif bid == "quit":
                        break
                    ui_save()

    sender.send(0.0, 0.0, 0.0, "STOP", decider.posture, decider.stand_count, decider.session_id, "world")
    if guide is not None:
        guide.close(time.time())
    if recorder is not None:
        recorder.close()
        print(f"session saved -> {session_dir}   score it: python check.py session {session_dir}")
    if args.replay:
        print(f"replay done -> {args.trial_dir}   score: python check.py session {args.trial_dir}")
    if yan:
        yan.close()
    cap.release()
    speaker.close()
    if surround is not None:
        surround.close()
    cv2.destroyAllWindows()
    log_file.close()
    if pipe_file:
        pipe_file.close()
        pres_file.close()
    if feat_file:
        feat_file.close()
    if runner:
        runner.close()
        print("\n" + runner.summary())
    if (args.protocol or args.frame_log) and frame_rows:
        tag = f"{args.condition or 'X'}_{args.participant}"
        fp = Path(args.trial_dir) / f"frames_{tag}.csv"
        fp.parent.mkdir(parents=True, exist_ok=True)
        new = not fp.exists()
        with open(fp, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["time", "dt_ms", "hand_ms", "face_ms", "mlp_ms", "decide_ms", "total_ms"])
            wr.writerows(frame_rows)
        print(f"frame timing -> {fp}")


if __name__ == "__main__":
    main()
