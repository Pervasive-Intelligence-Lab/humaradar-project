"""Files for the viewer page (viewer/index.html): one self-contained file per motion and the menu's index.

<id>.bin = zlib( uint32 length of the header | header (JSON, padded with spaces to a multiple of 4 bytes)
                 | body: int16 millimetres, the first frame absolute, then frame-to-frame differences [T, V, 3]
                 | padding to a multiple of 4 bytes | triangles (uint16, or uint32 for more than 65535 vertices)
                 | image: uint8 [ix, iy, iz, 0.1 dB below the frame's peak] per voxel, frame after frame )
A frame whose image peak is less than 8 dB above the peak of a noise-only image, or whose selection reached the voxel
limit, has no echo above the noise: it gets no image (the body is still drawn).
The header says where the antennas stood (tx, rx, tx_heading, rx_heading; measured = the measured set-up). A file
written without a result holds the body only ("image": false): the page shows it before the radar is simulated.
"""
import json
import zlib
from pathlib import Path

import numpy as np

NOISE_PEAK_DB, MARGIN_DB = -148.5, 8.0     # the image peak of a noise-only frame of this radar, and the margin above it
VERSION = 1


def write_motion(path, verts, faces, result, radar, fps=30.0, prompt="", label="", max_voxels=6000, extra=None):
    """Write <path> (a .bin) for verts [T, V, 3] in the radar's frame and the simulator's Result (None: the body only,
    no image). Returns the header."""
    V = np.asarray(verts, np.float64)
    T, nv = V.shape[:2]
    q = np.round(V * 1000).astype(np.int64)
    d = np.concatenate([q[:1], np.diff(q, axis=0)])
    assert np.abs(d).max() < 32768, "a millimetre step outside int16"
    F = np.asarray(faces, np.int64)
    fb = 2 if nv <= 65535 else 4
    lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
    if result is None:
        vox = []
        image = {"image": False, "n_vox": [0] * T, "no_echo_frames": [], "peak_db": []}
    else:
        n_vox = np.array([len(v) for v in result.voxels])
        quiet = (result.peak_db < NOISE_PEAK_DB + MARGIN_DB) | (n_vox >= max_voxels)
        vox = [v if not quiet[k] else v[:0] for k, v in enumerate(result.voxels)]
        image = {"image": True,
                 "grid": {"origin": [float(v) for v in result.grid_origin], "step": round(float(result.grid_step), 6),
                          "shape": [int(v) for v in result.grid_shape]},
                 "n_vox": [int(len(v)) for v in vox], "keep_db": float(result.keep_db),
                 "no_echo_frames": [int(k) for k in np.flatnonzero(quiet)],
                 "peak_db": [round(float(v), 2) for v in result.peak_db]}
    head = {
        "version": VERSION, "label": label, "prompt": prompt, "fps": float(fps), "n_frames": int(T), "n_vert": int(nv),
        "n_face": int(len(F)), "face_bytes": fb, **radar.describe(), "floor": float(radar.floor_z),
        "box": [[round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]], **image, **(extra or {}),
    }
    hb = json.dumps(head).encode()
    hb += b" " * ((-(4 + len(hb))) % 4)
    mesh = d.astype("<i2").tobytes()
    mesh += b"\0" * ((-len(mesh)) % 4)
    raw = np.uint32(len(hb)).astype("<u4").tobytes() + hb + mesh + F.astype("<u2" if fb == 2 else "<u4").tobytes() \
        + b"".join(np.ascontiguousarray(v).tobytes() for v in vox)
    Path(path).write_bytes(zlib.compress(raw, 9 if result is not None else 6))
    return head


def read_motion(path):
    """The header, the body [T, V, 3] (metres, as stored: whole millimetres), the triangles and the image voxels per
    frame of a file written by write_motion."""
    raw = zlib.decompress(Path(path).read_bytes())
    n = int(np.frombuffer(raw, "<u4", 1)[0])
    head = json.loads(raw[4:4 + n])
    T, nv, off = head["n_frames"], head["n_vert"], 4 + n
    d = np.frombuffer(raw, "<i2", T * nv * 3, off).reshape(T, nv, 3).astype(np.int64)
    off += T * nv * 6 + (-(T * nv * 6)) % 4
    fb = head["face_bytes"]
    faces = np.frombuffer(raw, "<u2" if fb == 2 else "<u4", head["n_face"] * 3, off).reshape(-1, 3).astype(np.int64)
    off += head["n_face"] * 3 * fb
    vox = []
    for k in head["n_vox"]:
        vox.append(np.frombuffer(raw, np.uint8, k * 4, off).reshape(-1, 4))
        off += k * 4
    assert off == len(raw)
    return head, np.cumsum(d, 0) / 1000.0, faces, vox


def write_index(folder, entries, groups=None):
    """The page's menu: entries = dicts with file (the .bin's name without the extension), group, label, prompt, seconds.
    An entry whose file is not in the folder is left out. Each entry gets "stamp", the checksum of its file: the page
    asks for the file under it, so that a motion simulated again is not taken from the browser's cache.
    Returns the number of motions in the menu."""
    kept = []
    for e in entries:
        f = Path(folder) / f"{e['file']}.bin"
        if f.exists():
            kept.append({**e, "stamp": f"{zlib.crc32(f.read_bytes()):08x}"})
    seen = list(dict.fromkeys(e["group"] for e in kept))
    groups = [g for g in (groups or []) if g in seen] + [g for g in seen if g not in (groups or [])]
    (Path(folder) / "index.json").write_text(json.dumps({"version": VERSION, "groups": groups, "motions": kept}, indent=1))
    return len(kept)
