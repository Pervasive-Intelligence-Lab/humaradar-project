"""The page and the program behind it: place the radar, give a motion, simulate the radar image.

    python serve.py [--port 8000] [--host 127.0.0.1] [--device cuda|cpu] [--tx wide|measured]
                    [--smplx-model DIR [--smplx-python PYTHON] [--kimodo-python PYTHON]]
    -> http://127.0.0.1:8000

The page works in three steps:
  1  Radar        the transmitter and the receive array are dragged in the view, or their coordinates are typed
  2  Motion       a sentence that Kimodo turns into a motion, a motion file (.npz, humaradar/motion.py) or an example
  3  Radar image  this program simulates the radar for that set-up; the page plays the image on the body
The sentence needs Kimodo (https://github.com/nv-tlabs/kimodo) and the SMPL-X body model on this machine:
  --smplx-model    the folder that holds smplx/SMPLX_NEUTRAL.npz
  --smplx-python   a Python with the smplx package (it runs tools/smplx_to_motion.py; default: this Python)
  --kimodo-python  the Python of an environment in which Kimodo is installed (it runs tools/kimodo_generate.py)
With --smplx-model alone the page also takes SMPL-X parameters as a file, such as the *_amass.npz of Kimodo's own
command line. Without any of them it takes motion files and examples.
What the page adds is kept in work/ (motions and results); the folder can be deleted at any time.
Without this program the page still plays the examples (python -m http.server --directory viewer).
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

import humaradar
from humaradar import motion as hm
from humaradar import viewer as hv
from simulate import PLACE_KEYS, place_motion, simulate_motion

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
MINE = "My motions"
MAX_BYTES = 2 << 30
KEEP_RESULTS = 40                                   # results kept in work/results (the oldest go first)
LIMIT = dict(xy=10.0, height=[0.0, 4.0], clear=0.3, seconds=[1.0, 10.0], text=300)     # metres, seconds, characters
STATE = dict(busy=False, task="", name="", stage="", frame=0, frames=0)
LOCK = threading.Lock()
CFG, EXAMPLES = {}, {}
RADAR = humaradar.Radar()                           # the measured set-up, for the page and for placing bodies


# ---- the motions the page added (work/) ----------------------------------------------------------------------------
def mine():
    f = WORK / "motions.json"
    return json.loads(f.read_text()) if f.exists() else []


def save_mine(entries):
    WORK.mkdir(exist_ok=True)
    (WORK / "motions.json").write_text(json.dumps(entries, indent=1))


def new_id(stem, replace=False):
    """An id for a motion of the page: my_<stem>. replace: an earlier motion of the page under this id gives way;
    otherwise a number is added until the id is free."""
    base = "my_" + (re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")[:40] or "motion")
    taken = set(EXAMPLES) | (set() if replace else {e["id"] for e in mine()})
    name, n = base, 1
    while name in taken:
        n += 1
        name = f"{base}_{n}"
    return name


def drop_results(name):
    for f in (WORK / "results").glob(f"{name}__*.bin"):
        f.unlink(missing_ok=True)


def add_motion(path, name, label, origin, prompt=None):
    """Take a motion file into work/: checked, placed in the scene, its body written for the page. Returns its entry."""
    mo = hm.load(path)
    V, parts, how = place_motion(RADAR, hm.PARTS, mo, CFG["place"])
    for sub in ("motions", "preview", "results"):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    text = mo.prompt if prompt is None else prompt
    hv.write_motion(WORK / "preview" / f"{name}.bin", V, mo.faces, None, RADAR, mo.fps, text, label, extra=how)
    drop_results(name)
    shutil.copyfile(path, WORK / "motions" / f"{name}.npz")
    entry = dict(id=name, label=label, prompt=text, origin=origin, frames=int(len(V)), fps=float(mo.fps),
                 seconds=round(len(V) / mo.fps, 2), stamp=f"{int(time.time() * 1000):x}")
    save_mine([e for e in mine() if e["id"] != name] + [entry])
    return entry


def remove_motion(name):
    left = [e for e in mine() if e["id"] != name]
    if len(left) == len(mine()):
        raise ValueError("this motion was not added on the page")
    save_mine(left)
    drop_results(name)
    (WORK / "preview" / f"{name}.bin").unlink(missing_ok=True)
    (WORK / "motions" / f"{name}.npz").unlink(missing_ok=True)
    return dict(removed=name)


# ---- step 2: a sentence -> a motion (Kimodo, then the SMPL-X body), or a file -------------------------------------------
def run_tool(cmd, stage, seconds, watch=None, hint=""):
    """Run one of tools/ in its own Python; a RuntimeError carries what it said when it fails. hint: added to the
    message when it took too long."""
    STATE.update(stage=stage)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                         env=env, cwd=str(WORK / "tmp"))
    late = []
    timer = threading.Timer(seconds, lambda: (late.append(1), p.kill()))
    timer.start()
    lines = []
    try:
        for line in p.stdout:
            line = line.strip()
            if line:
                lines.append(line[-400:])
                if watch and watch[0] in line:
                    STATE.update(stage=watch[1])
        code = p.wait()
    finally:
        timer.cancel()
    if code:
        if late:
            raise RuntimeError(f"it took longer than {seconds:g} s and was stopped{hint}")
        said = [x for x in lines if x.startswith("error:")] or lines[-1:] or [f"it stopped with code {code}"]
        raise RuntimeError(said[-1].removeprefix("error:").strip())


def build_body(params, motion):
    run_tool([CFG["smplx_python"], ROOT / "tools" / "smplx_to_motion.py", params, motion, "--model", CFG["smplx_model"]],
             "Building the body", 300)


def take_file(path, stem):
    """A file given to the page: a motion file, or SMPL-X parameters, which get their body first."""
    try:
        holds = set(np.load(path, allow_pickle=False).files)
    except Exception:
        holds = set()                                            # add_motion says what is wrong with it
    if "local_rot_mats" in holds:
        raise ValueError("this is Kimodo's own format: take the file it writes next to it, the one that ends in _amass.npz")
    params = {"trans", "root_orient", "pose_body"} <= holds
    stem = stem.removesuffix("_amass") if params else stem
    name, label = new_id(stem, replace=True), stem.replace("_", " ")[:80] or "motion"
    if not params:
        return add_motion(path, name, label, "file")
    if not CFG["smplx_model"]:
        raise ValueError("this file holds SMPL-X parameters: start serve.py with --smplx-model to use it")
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as d:
        build_body(path, Path(d) / "motion.npz")
        return add_motion(Path(d) / "motion.npz", name, label, "file")


def generate(text, seconds):
    if not CFG["kimodo"]:
        raise ValueError("text input is off: start serve.py with --kimodo-python and --smplx-model")
    text = " ".join(str(text).split())
    if not 3 <= len(text) <= LIMIT["text"]:
        raise ValueError(f"describe the motion in one sentence (at most {LIMIT['text']} characters)")
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = float("nan")
    lo, hi = LIMIT["seconds"]
    if not lo <= seconds <= hi:
        raise ValueError(f"a motion lasts {lo:g} to {hi:g} seconds")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()                                 # the text encoder needs the GPU's memory
    seed = int(time.time()) % 100000
    (WORK / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as d:
        params, motion = Path(d) / "params.npz", Path(d) / "motion.npz"
        run_tool([CFG["kimodo"], ROOT / "tools" / "kimodo_generate.py", text, params, "--seconds", seconds, "--seed", seed],
                 "Kimodo is loading", 600, watch=("model loaded", "Kimodo is generating the motion"),
                 hint="; on its first run Kimodo downloads about 17 GB: run tools/kimodo_generate.py once by hand first")
        build_body(params, motion)
        label = text if len(text) <= 60 else text[:57].rstrip() + "..."
        return dict(add_motion(motion, new_id(" ".join(text.split()[:6])), label, "text", prompt=text), seed=seed)


# ---- step 3: the radar image of a motion for a set-up --------------------------------------------------------------------
def position(name, p):
    """A position the page sent: three finite numbers inside the scene, [x, y, z] in metres."""
    try:
        p = [float(v) for v in p]
    except (TypeError, ValueError):
        p = []
    if len(p) != 3 or not np.isfinite(p).all():
        raise ValueError(f"the {name} needs three numbers: x, y and height in metres")
    h, (h0, h1) = p[2] - RADAR.floor_z, LIMIT["height"]
    if max(abs(p[0]), abs(p[1])) > LIMIT["xy"] + 1e-6 or not h0 - 1e-6 <= h <= h1 + 1e-6:
        raise ValueError(f"the {name} must stand within {LIMIT['xy']:g} m of the origin, {h0:g} to {h1:g} m above the floor")
    return p


def source(name):
    """The motion behind an id: its file, its placement options, its transmit antenna, its label, prompt and group."""
    if name in EXAMPLES:
        opt = EXAMPLES[name]
        if not opt["path"].exists():
            raise ValueError(f"the motion file of this example ({opt['file']}) is not on this machine: its image exists for the "
                             "measured set-up only")
        return (opt["path"], {k: opt[k] for k in PLACE_KEYS if k in opt}, CFG["tx_arg"] or opt.get("tx", "wide"), opt["label"],
                opt.get("prompt"), opt["group"])
    for e in mine():
        if e["id"] == name:
            return WORK / "motions" / f"{name}.npz", CFG["place"], CFG["tx"], e["label"], e["prompt"], MINE
    raise ValueError("this motion is not known here: only the examples and the motions added on the page can be simulated")


def simulate(name, tx, rx):
    tx, rx = position("transmitter", tx), position("receiver", rx)
    radar = humaradar.Radar().place(tx=tx, rx=rx)
    path, place, kind, label, prompt, group = source(name)
    shipped = ROOT / "viewer" / "data" / f"{name}.bin"
    if name in EXAMPLES and radar.is_measured and kind == EXAMPLES[name].get("tx", "wide") and shipped.exists():
        return dict(url=f"data/{name}.bin", kept=True)           # the example's own image
    key = hashlib.sha1(json.dumps([radar.describe(), kind]).encode()).hexdigest()[:10]
    out = WORK / "results" / f"{name}__{key}.bin"
    if out.exists():
        os.utime(out)
        return dict(url=f"work/results/{out.name}", kept=True)
    mo = hm.load(path)
    placed = place_motion(radar, hm.PARTS, mo, place)
    body = placed[0][::max(1, len(placed[0]) // 40), ::11].reshape(-1, 3).astype(np.float64)
    for who, p in (("transmitter", radar.tx), ("receiver", radar.rx)):
        gap = float(np.linalg.norm(body - p, axis=1).min())
        if gap < LIMIT["clear"]:
            raise ValueError(f"the {who} is {gap:.2f} m from the body: move it at least {LIMIT['clear']:g} m away")
    sim = humaradar.Simulator(tx=kind, device=CFG["device"], radar=radar)
    entry, res, head = simulate_motion(sim, mo, out.parent, label, group, name=out.stem, prompt=prompt, placed=placed,
                                       progress=lambda j, n, s: STATE.update(frame=j, frames=n))
    for old in sorted(out.parent.glob("*.bin"), key=lambda f: f.stat().st_mtime)[:-KEEP_RESULTS]:
        old.unlink(missing_ok=True)
    return dict(url=f"work/results/{out.name}", kept=False, frames=head["n_frames"], seconds=res.info["seconds"],
                no_echo_frames=len(head["no_echo_frames"]), delay_bins=head["delay_bins"])


def status():
    m = RADAR.measured
    return dict(ok=True, device=CFG["device"], text=bool(CFG["kimodo"]), tx_kind=CFG["tx"], floor=RADAR.floor_z,
                centre=[float(v) for v in RADAR.centre], limits=LIMIT,
                measured=dict(tx=[float(v) for v in m["tx"]], rx=[float(v) for v in m["rx"]], tx_heading=m["tx_heading"],
                              rx_heading=m["rx_heading"]), **STATE)


class Answer:
    """The answer to a request that may take long. So that nobody on the way gives up waiting, the header goes out after
    HOLD seconds, then a blank every HOLD seconds (blanks in front of JSON do not matter). An error that comes after the
    header carries the status 200: the page looks for "error" in the answer."""
    HOLD = 30

    def __init__(self, handler):
        self.handler, self.begun, self.lock, self.ready = handler, False, threading.Lock(), threading.Event()
        threading.Thread(target=self.hold, daemon=True).start()

    def hold(self):
        while not self.ready.wait(self.HOLD):
            with self.lock:
                if self.ready.is_set():
                    return
                try:
                    if not self.begun:
                        self.begun = True
                        self.handler.begin(200)
                    self.handler.wfile.write(b" ")
                    self.handler.wfile.flush()
                except OSError:                                  # the page is gone; what it asked for is still made
                    return

    def send(self, code, obj):
        self.ready.set()
        with self.lock:
            try:
                if self.begun:
                    self.handler.wfile.write(json.dumps(obj).encode())
                else:
                    self.handler.reply(code, obj)
            except OSError:
                pass


class Handler(SimpleHTTPRequestHandler):
    def begin(self, code, length=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.begin(code, len(body))
        self.wfile.write(body)

    def translate_path(self, path):
        m = re.fullmatch(r"/work/(preview|results)/([A-Za-z0-9_-]+\.bin)", urlparse(path).path)
        return str(WORK / m.group(1) / m.group(2)) if m else super().translate_path(path)

    def end_headers(self):
        p = self.path.split("?")[0]
        if p.endswith((".html", "/", "index.json")) or p.startswith("/work/"):    # the page, its menu and what it adds: never cached
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/status":
            return self.reply(200, status())
        if p == "/api/motions":
            return self.reply(200, dict(group=MINE, motions=mine()))
        return super().do_GET()

    def refuse(self, code, error):
        """Answer a request that is not taken. Its body is read first (up to 64 MB): a sender still busy sending
        would not get the answer."""
        try:
            left = min(int(self.headers.get("Content-Length") or 0), 64 << 20)
        except ValueError:
            left = 0
        while left > 0:
            chunk = self.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            left -= len(chunk)
        self.reply(code, dict(error=error))

    def receive(self, limit, f=None):
        """The request's body: written into the file f, or returned as bytes. None after the answer that refuses it."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if not 0 < n <= limit:
            self.refuse(400, "the request carries no data, or too much")
            return None
        buf, left = f or io.BytesIO(), n
        while left:
            chunk = self.rfile.read(min(left, 1 << 20))
            if not chunk:
                return None
            buf.write(chunk)
            left -= len(chunk)
        if f:
            f.flush()
            return True
        return buf.getvalue()

    def do_POST(self):
        u = urlparse(self.path)
        task = u.path.rsplit("/", 1)[1]
        if u.path not in ("/api/motion", "/api/generate", "/api/simulate", "/api/remove"):
            return self.refuse(404, "unknown address")
        if self.headers.get("X-HumaRadar") != "1":               # the page sends it; a page of another site cannot
            return self.refuse(403, "send the header X-HumaRadar: 1")
        (WORK / "tmp").mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".npz", dir=WORK / "tmp") as up:
            data = self.receive(MAX_BYTES, up) if task == "motion" else self.receive(1 << 20)     # all of it before the answer
            if data is None:
                return
            req = {}
            if task != "motion":
                try:
                    req = json.loads(data)
                    assert isinstance(req, dict)
                except Exception:
                    return self.reply(400, dict(error="the request is not JSON"))
            if not LOCK.acquire(blocking=False):
                return self.reply(409, dict(error="busy with another motion: wait until it is done"))
            answer = Answer(self)
            try:
                STATE.update(busy=True, task=task, name="", stage="", frame=0, frames=0)
                if task == "motion":
                    stem = Path(parse_qs(u.query).get("name", ["motion"])[0]).stem
                    STATE.update(name=stem)
                    out = take_file(up.name, stem)
                elif task == "generate":
                    STATE.update(name=str(req.get("text", ""))[:80])
                    out = generate(req.get("text", ""), req.get("seconds", 5))
                elif task == "simulate":
                    STATE.update(name=str(req.get("motion", ""))[:80])
                    out = simulate(str(req.get("motion", "")), req.get("tx"), req.get("rx"))
                else:
                    out = remove_motion(str(req.get("motion", "")))
                answer.send(200, out)
            except (ValueError, RuntimeError) as e:              # a file that is not a motion, a tool that failed, ...
                answer.send(400, dict(error=str(e)[:400]))
            except Exception as e:
                answer.send(500, dict(error=f"{type(e).__name__}: {e}"[:400]))
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()                     # between tasks the GPU's memory is for others
                STATE.update(busy=False, task="", stage="")
                LOCK.release()

    def log_message(self, fmt, *args):
        if "/api/status" not in str(args[0] if args else ""):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tx", default=None, choices=("wide", "measured"))
    ap.add_argument("--config", default=str(ROOT / "motions.json"))
    ap.add_argument("--kimodo-python", default="")
    ap.add_argument("--smplx-python", default=sys.executable)
    ap.add_argument("--smplx-model", default="")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()) if Path(a.config).exists() else {}
    defaults = dict(cfg.get("defaults", {}))
    for m in cfg.get("motions", []):
        opt = {**defaults, **m}
        f = Path(opt["file"])
        EXAMPLES[f.stem] = dict(opt, path=f if f.is_absolute() else Path(a.config).resolve().parent / f)
    if a.kimodo_python and not a.smplx_model:
        ap.error("text input needs --smplx-model as well as --kimodo-python")
    full = lambda p: os.path.abspath(os.path.expanduser(p)) if p else p  # noqa: E731   (the tools run in another folder)
    a.kimodo_python, a.smplx_python, a.smplx_model = full(a.kimodo_python), full(a.smplx_python), full(a.smplx_model)
    if a.smplx_model:
        for p in filter(None, (a.kimodo_python, a.smplx_python)):
            if not Path(p).is_file():
                ap.error(f"there is no Python at {p}")
        if not list(Path(a.smplx_model).glob("smplx/SMPLX_NEUTRAL.*")):
            ap.error(f"{a.smplx_model} does not hold smplx/SMPLX_NEUTRAL.npz")
    CFG.update(device=a.device or ("cuda" if torch.cuda.is_available() else "cpu"), tx_arg=a.tx, tx=a.tx or defaults.get("tx", "wide"),
               place={k: defaults[k] for k in PLACE_KEYS if k in defaults}, kimodo=a.kimodo_python,
               smplx_python=a.smplx_python, smplx_model=a.smplx_model)
    srv = ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(ROOT / "viewer")))
    print(f"HumaRadar on http://{a.host}:{a.port}  (simulating on {CFG['device']}; text input {'on' if CFG['kimodo'] else 'off'}; "
          "Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
