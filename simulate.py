"""Simulate the radar for motion sequences and put them on the viewer page.

    python simulate.py                              every motion listed in motions.json
    python simulate.py --only walking,wave          some of them
    python simulate.py --motion my_motion.npz --label "My motion" [--group "My motions"]
                                                    one more motion file: simulated and added to the page's menu
    python simulate.py --remove my_motion           take a motion off the page (its file in viewer/data is deleted)
    options: --config FILE (default motions.json)   --responses DIR (also save every frame's per-element responses)
             --device cuda|cpu   --tx wide|measured   --out DIR (default viewer/data)
             --tx-pos=X,Y,Z  --rx-pos=X,Y,Z   the transmitter and the receive array stand elsewhere (metres, the
                                              frame of humaradar.Radar: the floor is at z = -1.527); each faces the
                                              centre of the scene

motions.json: "defaults" and, per motion, "file" (see humaradar/motion.py for the format), "label", "group" and any of
the placement options x_mid, heading, centre, spot_over, spot, ground (humaradar.motion.place) and tx.
Motions that were added to the page (--motion, or through the page itself) stay on it when the listed ones are
simulated again. Then open the page: python serve.py  ->  http://127.0.0.1:8000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import humaradar
from humaradar import motion as hm
from humaradar import viewer as hv

ROOT = Path(__file__).resolve().parent
PLACE_KEYS = ("x_mid", "heading", "centre", "spot_over", "spot", "ground")


def place_motion(radar, part_names, mo, place=None):
    """A motion in the radar's frame: its vertices [T, V, 3], the part label of each vertex and what the placement did."""
    parts = mo.parts if mo.parts is not None else humaradar.part_labels(mo.verts.shape[1])
    if parts is None:
        raise ValueError(f"a mesh of {mo.verts.shape[1]} vertices needs its part labels: add parts [V] (0 ... 15: "
                         f"{', '.join(part_names)}) to the motion file")
    V, how = hm.place(mo, radar.floor_z, parts, part_names, **(place or {}))
    return V, parts, how


def simulate_motion(sim, mo, out, label, group, place=None, name=None, prompt=None, responses="", progress=None, placed=None):
    """Place one motion in front of the radar, simulate it and write its file for the page (<out>/<name>.bin).
    placed: the result of place_motion, if it was called before. Returns the page's menu entry, the simulator's result
    and the file's header."""
    name = name or mo.name
    V, parts, how = placed or place_motion(sim.radar, sim.material.parts, mo, place)
    res = sim.run(V, mo.faces, parts, keep_responses=bool(responses), progress=progress)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    head = hv.write_motion(out / f"{name}.bin", V, mo.faces, res, sim.radar, mo.fps, mo.prompt if prompt is None else prompt, label,
                           extra=dict(tx_kind=sim.tx_kind, window=res.info["window"], delay_bins=res.info["delay_bins"], **how))
    if responses:
        Path(responses).mkdir(parents=True, exist_ok=True)
        np.savez(Path(responses) / f"{name}_responses.npz", responses=res.responses, fps=mo.fps, delay_path_m=sim.radar.path,
                 tx=sim.radar.tx, rx=sim.radar.rx, elements=sim.radar.elem, verts=V, faces=mo.faces)
    return dict(file=name, group=group, label=label, prompt=head["prompt"], seconds=round(len(V) / mo.fps, 2)), res, head


def position(text):
    """ "x,y,z" (metres) -> three numbers."""
    try:
        p = [float(v) for v in text.split(",")]
    except ValueError:
        p = []
    if len(p) != 3 or not np.isfinite(p).all():
        raise argparse.ArgumentTypeError("a position is three numbers x,y,z in metres")
    return p


def read_menu(out):
    index = Path(out) / "index.json"
    return json.loads(index.read_text()) if index.exists() else {"groups": [], "motions": []}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "motions.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--motion", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--group", default="My motions")
    ap.add_argument("--remove", default="")
    ap.add_argument("--responses", default="")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tx", default=None, choices=("wide", "measured"))
    ap.add_argument("--out", default=str(ROOT / "viewer" / "data"))
    ap.add_argument("--tx-pos", type=position, default=None)
    ap.add_argument("--rx-pos", type=position, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    cfg = json.loads(Path(a.config).read_text())
    defaults = dict(cfg.get("defaults", {}))
    listed = [Path(m["file"]).stem for m in cfg["motions"]]
    known = read_menu(out)
    if a.remove:
        gone = set(filter(None, a.remove.split(",")))
        for name in gone:
            (out / f"{name}.bin").unlink(missing_ok=True)
        jobs, base = [], None
    elif a.motion:                                             # one more motion beside the listed ones
        if Path(a.motion).stem in listed:
            ap.error(f"a motion named {Path(a.motion).stem} is listed in {a.config}: give the file another name")
        jobs = [dict(file=a.motion, label=a.label or Path(a.motion).stem.replace("_", " "), group=a.group)]
        base = Path.cwd()
    else:
        only = set(filter(None, a.only.split(",")))
        if only - set(listed):
            ap.error(f"not listed in {a.config}: {', '.join(sorted(only - set(listed)))}")
        jobs = [m for m in cfg["motions"] if not only or Path(m["file"]).stem in only]
        base = Path(a.config).resolve().parent
    names = {Path(j["file"]).stem for j in jobs}
    entries = [e for e in known["motions"] if e["file"] not in names]      # what is on the page stays on it
    groups = list(cfg.get("groups", [])) + [g for g in known["groups"] if g not in cfg.get("groups", [])]
    sims = {}
    for job in jobs:
        opt = {**defaults, **job}
        tx = a.tx or opt.get("tx", "wide")
        if tx not in sims:
            sims[tx] = humaradar.Simulator(tx=tx, device=a.device, radar=humaradar.Radar().place(tx=a.tx_pos, rx=a.rx_pos))
        sim = sims[tx]
        mo = hm.load((base / opt["file"]) if not Path(opt["file"]).is_absolute() else opt["file"])
        t0 = time.time()
        entry, res, head = simulate_motion(
            sim, mo, out, opt["label"], opt["group"], {k: opt[k] for k in PLACE_KEYS if k in opt}, prompt=opt.get("prompt"),
            responses=a.responses,
            progress=lambda j, n, s: print(f"\r  {mo.name}: frame {j} / {n} ({s:.0f} s)", end="", flush=True) if j % 10 == 0 or j == n else None)
        entries.append(entry)
        print(f"\r  {mo.name}: {head['n_frames']} frames, {res.info['samples']} surface samples, image peak {res.peak_db.min():.1f} .. "
              f"{res.peak_db.max():.1f} dB, frames without an echo {len(head['no_echo_frames'])}, {time.time() - t0:.0f} s on {sim.device}")
    order = {n: i for i, n in enumerate(listed)}                                     # the menu follows motions.json,
    entries.sort(key=lambda e: order.get(e["file"], len(order)))                     # added motions come after
    n = hv.write_index(out, entries, groups)
    print(f"{n} motions on the page -> {out}")


if __name__ == "__main__":
    main()
