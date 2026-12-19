#!/usr/bin/env python3
"""Demo launcher: one window (in the browser) to start the simulator and the camera, and to switch between the
baseline and the full system C. Uses only the Python standard library.

    double-click "Demo Launcher.command"     (or:  python3 launcher.py)

The camera always uses the saved best models in models_best/ (hand shapes: HaGRID + Jester; moving gestures:
without "Pulling Hand In"), so a training run in the background cannot change what the demo shows.
Switching the mode restarts only the camera program (about 5 s); the simulator keeps running.
"""
import json
import os
import signal
import subprocess
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8765
MODELS = "models_best"
# sim.py needs go2_rl_gym (legged_gym) and deploy/deploy_mujoco (utils.py, configs): run it from there, with
# the newest sim.py from this folder
SIM_CMD = ("source ~/unitree_env/bin/activate && cd ~/go2_rl_gym/deploy/deploy_mujoco && "
           "PYTHONPATH=~/go2_rl_gym:~/go2_rl_gym/deploy/deploy_mujoco exec mjpython '{here}/sim.py' --no-patrol")
DEMO_CMD = ("source ~/gesture_env/bin/activate && cd '{here}' && "
            "exec python demo.py --condition {cond} --models {models}{extra}")
MODES = {
    "R": ("Baseline: raw", "every single frame's prediction is a command - no smoothing, no checks"),
    "A": ("Baseline: stable", "a gesture must hold for 5 frames - no confidence tiers, no safety or context rules"),
    "C": ("Our system (C)", "full system: stillness, confidence tiers, robot state, attention, safety rules"),
}

procs = {"sim": None, "demo": None}
mode = {"cond": None, "sessions": False}
logs = {"sim": deque(maxlen=200), "demo": deque(maxlen=200)}
lock = threading.Lock()


def _reader(name, p):
    for line in iter(p.stdout.readline, b""):
        txt = line.decode(errors="replace").rstrip()
        if any(x in txt for x in ("inference_feedback_manager", "landmark_projection", "W0000", "I0000",
                                  "gl_context", "XNNPACK", "Source Location")):
            continue
        logs[name].append(time.strftime("%H:%M:%S ") + txt)


def sim_pids():
    """The simulator runs in its own Terminal window (its 3D viewer needs that); find it by its command line."""
    try:
        out = subprocess.run(["pgrep", "-f", "sim.py --no-patrol"], capture_output=True, text=True).stdout
        return [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:
        return []


def sim_start():
    if sim_pids():
        logs["sim"].append(time.strftime("%H:%M:%S ") + ">>> already running")
        return
    cmd = SIM_CMD.format(here=HERE).replace("exec ", "")
    script = cmd.replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'tell application "Terminal" to do script "{script}"',
                    "-e", 'tell application "Terminal" to activate'], capture_output=True)
    logs["sim"].append(time.strftime("%H:%M:%S ") + ">>> opened in a new Terminal window (its output is there)")


def sim_stop():
    for pid in sim_pids():
        try:
            os.kill(pid, signal.SIGINT)
        except Exception:
            pass
    logs["sim"].append(time.strftime("%H:%M:%S ") + ">>> stop sent")


def running(name):
    if name == "sim":
        return bool(sim_pids())
    p = procs[name]
    return p is not None and p.poll() is None


def start(name, cmd):
    stop(name)
    logs[name].append(time.strftime("%H:%M:%S ") + ">>> starting")
    p = subprocess.Popen(["/bin/zsh", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         start_new_session=True)
    procs[name] = p
    threading.Thread(target=_reader, args=(name, p), daemon=True).start()


def stop(name):
    p = procs[name]
    if p is None or p.poll() is not None:
        procs[name] = None
        return
    try:
        os.killpg(p.pid, signal.SIGINT)          # like Ctrl-C: the programs save their logs and close the camera
        p.wait(timeout=6)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    procs[name] = None
    logs[name].append(time.strftime("%H:%M:%S ") + ">>> stopped")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Gesture demo</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a66;--line:#e3e1dc;--acc:#1f6feb;--ok:#1a7f37;--bad:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#211f1e;--ink:#ecebe8;--mute:#a19f9a;--line:#34322f;
--acc:#4c8dff;--ok:#3fb950;--bad:#f85149}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin-bottom:14px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
#modes{align-items:stretch}
button{font:inherit;padding:10px 16px;border-radius:9px;border:1px solid var(--line);background:var(--card);
color:var(--ink);cursor:pointer}button:hover{border-color:var(--acc)}
button.mode{flex:1;min-width:200px;text-align:left;padding:14px}
button.mode b{display:block;font-size:16px}button.mode span{color:var(--mute);font-size:13px}
button.on{border:2px solid var(--acc);background:color-mix(in srgb,var(--acc) 10%,var(--card))}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--bad);margin-right:6px}
.dot.ok{background:var(--ok)}.lbl{color:var(--mute);font-size:13px;text-transform:uppercase;letter-spacing:.04em;
margin-bottom:8px}
pre{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px;height:220px;overflow:auto;
font-size:12px;margin:8px 0 0;white-space:pre-wrap}
.stop{color:var(--bad)}
</style></head><body><main>
<h1>Gesture control demo</h1><p class="sub">Unitree Go2 simulator &middot; camera &middot; best models (models_best)</p>
<div class="card"><div class="lbl">Simulator</div><div class="row">
<span id="simst"><span class="dot"></span>stopped</span>
<button onclick="act('sim_start')">Start simulator</button>
<button class="stop" onclick="act('sim_stop')">Stop</button></div></div>
<div class="card"><div class="lbl">Camera &amp; mode (click a mode to start / switch)</div>
<div class="row" id="modes"></div>
<div class="row" style="margin-top:10px"><span id="demost"><span class="dot"></span>camera off</span>
<button class="stop" onclick="act('demo_stop')">Stop camera</button>
<button id="sess" onclick="act('sessions')">Operator sessions: off</button></div>
<p class="sub" style="margin:10px 0 0;font-size:13px">With operator sessions on, commands work only after the
operator WAVES at the robot (while looking at it); a second wave ends the session.</p></div>
<div class="card"><div class="lbl">Camera program output</div><pre id="dlog"></pre>
<div class="lbl" style="margin-top:12px">Simulator output</div><pre id="slog"></pre></div>
<div class="row"><button class="stop" onclick="act('all_stop')">Stop everything</button></div>
</main><script>
const MODES=__MODES__;
const m=document.getElementById('modes');
for(const [k,[t,d]] of Object.entries(MODES)){const b=document.createElement('button');b.className='mode';b.id='m'+k;
b.innerHTML='<b>'+t+'</b><span>'+d+'</span>';b.onclick=()=>act('mode_'+k);m.appendChild(b);}
async function act(a){await fetch('/act?'+a,{method:'POST'});refresh();}
function fill(id,lines){const e=document.getElementById(id);const end=e.scrollTop+e.clientHeight>=e.scrollHeight-5;
e.textContent=lines.join('\\n');if(end)e.scrollTop=e.scrollHeight;}
async function refresh(){try{const s=await (await fetch('/status')).json();
document.getElementById('simst').innerHTML='<span class="dot'+(s.sim?' ok':'')+'"></span>'+(s.sim?'running':'stopped');
document.getElementById('demost').innerHTML='<span class="dot'+(s.demo?' ok':'')+'"></span>'+
 (s.demo?'camera on: '+MODES[s.cond][0]:'camera off');
for(const k in MODES)document.getElementById('m'+k).classList.toggle('on',s.demo&&s.cond===k);
const sb=document.getElementById('sess');sb.textContent='Operator sessions: '+(s.sessions?'ON (wave to start)':'off');
sb.classList.toggle('on',s.sessions);
fill('dlog',s.dlog);fill('slog',s.slog);}catch(e){}}
setInterval(refresh,1000);refresh();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/status"):
            with lock:
                st = {"sim": running("sim"), "demo": running("demo"), "cond": mode["cond"],
                      "sessions": mode["sessions"],
                      "dlog": list(logs["demo"])[-120:], "slog": list(logs["sim"])[-60:]}
            return self._send(200, json.dumps(st), "application/json")
        page = PAGE.replace("__MODES__", json.dumps({k: list(v) for k, v in MODES.items()}))
        return self._send(200, page, "text/html; charset=utf-8")

    def do_POST(self):
        a = self.path.split("?", 1)[-1]
        with lock:
            if a == "sim_start":
                sim_start()
            elif a == "sim_stop":
                sim_stop()
            elif a.startswith("mode_") and a[5:] in MODES:
                mode["cond"] = a[5:]
                stop("demo")
                time.sleep(1.0)                      # let the camera be released before reopening it
                start("demo", DEMO_CMD.format(here=HERE, cond=mode["cond"], models=MODELS,
                                              extra=" --activation" if mode["sessions"] else ""))
            elif a == "sessions":
                mode["sessions"] = not mode["sessions"]
                if running("demo") and mode["cond"]:          # apply it: restart the camera in the same mode
                    stop("demo")
                    time.sleep(1.0)
                    start("demo", DEMO_CMD.format(here=HERE, cond=mode["cond"], models=MODELS,
                                                  extra=" --activation" if mode["sessions"] else ""))
            elif a == "demo_stop":
                stop("demo")
            elif a == "all_stop":
                stop("demo")
                sim_stop()
        return self._send(200, "{}", "application/json")


def main():
    if not os.path.isdir(os.path.join(HERE, MODELS)):
        raise SystemExit(f"no {MODELS}/ folder next to launcher.py")
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Demo launcher at {url}  (close this window or press Ctrl-C to stop everything)")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop("demo")
        sim_stop()


if __name__ == "__main__":
    main()
