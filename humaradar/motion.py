"""A motion sequence and its place in front of the radar.

A motion file is one .npz:
    verts   [T, V, 3]  the body's vertices per frame, metres
    faces   [F, 3]     its triangles
    fps                frames per second (default 30)
    joints  [T, J, 3]  optional: joint 0 = pelvis, 1 = left hip, 2 = right hip (the SMPL-X order), same frame as verts
    parts   [V]        optional: body part of each vertex, 0 ... 15 (needed for meshes other than SMPL-X and MHR)
    up                 optional: "y" (default: y up, the usual frame of motion data) or "z"
    prompt             optional: a text shown with the motion
The examples hold their vertices in a smaller form (pack below); load() reads both.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_A = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])    # (x left, y up, z forward) -> (x forward, y left, z up)
PARTS = ("head", "neck", "torso", "pelvis", "upper_arm_right", "upper_arm_left", "forearm_right", "forearm_left", "hand_right",
         "hand_left", "thigh_left", "thigh_right", "shin_left", "shin_right", "foot_left", "foot_right")      # labels 0 ... 15


@dataclass
class Motion:
    verts: np.ndarray
    faces: np.ndarray
    fps: float = 30.0
    joints: np.ndarray = None
    parts: np.ndarray = None
    up: str = "y"
    prompt: str = ""
    name: str = ""


def pack(verts, unit=5e-5):
    """The vertices for np.savez_compressed in about a quarter of the size: whole steps of 0.05 mm, stored as the second
    differences over the frames. Use the returned arrays in the file in place of verts."""
    q = np.round(np.asarray(verts, np.float64) / unit).astype(np.int64)
    d = np.diff(np.diff(q, axis=0, prepend=0), axis=0, prepend=0)
    if len(d) > 2 and np.abs(d[2:]).max() > 32767:
        raise ValueError("the body moves too fast between two frames to be packed")
    return dict(verts_start=d[:2].astype(np.int32), verts_steps=d[2:].astype(np.int16), verts_unit=unit)


def _unpack(z):
    d = np.concatenate([z["verts_start"], z["verts_steps"]]).astype(np.int64)
    return (np.cumsum(np.cumsum(d, 0), 0) * float(z["verts_unit"])).astype(np.float32)


def load(path):
    """Read a motion file; a ValueError says what is wrong with a file that is not one."""
    try:
        z = np.load(path, allow_pickle=False)
        names = list(z.files)
        d = {k: np.asarray(z[k]) for k in ("verts", "faces", "fps", "joints", "parts", "up", "prompt") if k in names}
        if "verts_steps" in names:
            d["verts"] = _unpack(z)
        verts, faces = d.get("verts"), d["faces"].astype(np.int64) if "faces" in d else None
    except Exception:
        raise ValueError("not a motion file: an .npz with verts [T, V, 3] and faces [F, 3] is expected") from None
    if verts is None or faces is None:
        raise ValueError(f"a motion file holds verts [T, V, 3] and faces [F, 3]; this one holds {', '.join(names) or 'nothing'}")
    if not (verts.ndim == 3 and verts.shape[2] == 3 and len(verts) and faces.ndim == 2 and faces.shape[1] == 3):
        raise ValueError(f"a motion file holds verts [T, V, 3] and faces [F, 3]; this one has {verts.shape} and {faces.shape}")
    nv = verts.shape[1]
    if not np.isfinite(verts).all() or faces.min() < 0 or faces.max() >= nv:
        raise ValueError("the vertices must be finite numbers and the triangles must index them (0 ... V - 1)")
    size = float(np.ptp(verts[0], axis=0).max())
    if not 0.3 < size < 4.0:
        raise ValueError(f"the body of the first frame is {size:.3g} long: the vertices must be in metres")
    mo = Motion(verts, faces, float(d.get("fps", 30.0)), d.get("joints"), d.get("parts"), str(d.get("up", "y")), str(d.get("prompt", "")),
                Path(path).stem)
    if mo.up not in ("y", "z") or not mo.fps > 0:
        raise ValueError('up must be "y" or "z" and fps a positive number')
    if mo.joints is not None and (mo.joints.ndim != 3 or mo.joints.shape[0] != len(verts) or mo.joints.shape[1] < 3 or mo.joints.shape[2] != 3):
        raise ValueError(f"joints must be [T, J >= 3, 3] (pelvis, left hip, right hip first); this file has {mo.joints.shape}")
    if mo.parts is not None and (mo.parts.shape != (nv,) or mo.parts.min() < 0 or mo.parts.max() > 15):
        raise ValueError("parts must be one label 0 ... 15 per vertex")
    return mo


def place(motion, floor_z, parts=None, part_names=None, x_mid=2.8, heading="face", centre="path", spot_over=3.0,
          spot="travel", ground="frame"):
    """The motion in the radar's frame (x = distance in front of the receive array, y to its left, z up).

    heading   "face": the body faces the receiver in its first frame; "travel": its net displacement points to the
              receiver (a fall towards the radar).
    centre    "path": the middle of the pelvis' path at x = x_mid, y = 0; "start": the first frame there, moved back by
              half the travel (a walk towards the receiver).
    spot_over a motion that travels further than this (metres) walks on the spot - it would leave the scene otherwise.
              spot = "travel": the pelvis' progress along the start-to-end line is removed, its sideways sway stays;
              "all": the pelvis stays over one point (curved paths).
    ground    "frame": every frame's lowest vertex on the floor; "sequence": the lowest vertex of the whole motion.
    Returns the vertices [T, V, 3] (float32) and what was done (dict).
    """
    assert heading in ("face", "travel") and centre in ("path", "start") and spot in ("travel", "all") and ground in ("frame", "sequence")
    Vk = np.asarray(motion.verts).astype(np.float64)
    J = None if motion.joints is None else np.asarray(motion.joints).astype(np.float64)
    if motion.up == "z":                                     # bring a z-up input into the y-up frame used below
        Vk = Vk @ _A
        J = None if J is None else J @ _A
    if J is None:                                            # no joints: the pelvis and the hips from the body parts
        lab = motion.parts if parts is None else parts
        if lab is None:
            from .model import part_labels
            lab = part_labels(Vk.shape[1])
        if lab is None:
            raise ValueError("a motion without joints needs the part labels of its mesh (parts)")
        lab = np.asarray(lab)
        k = {n: i for i, n in enumerate(part_names or PARTS)}
        cen = lambda n: Vk[:, lab == k[n]].mean(1)  # noqa: E731
        J = np.stack([cen("pelvis"), cen("thigh_left"), cen("thigh_right")], 1)
    Pk = J[:, 0]
    T = len(Vk)
    hz = np.array([1.0, 0.0, 1.0])
    d = (Pk[-1] - Pk[0]) * hz
    travel = float(np.linalg.norm(d))
    on_spot = heading == "face" and travel > spot_over
    hd = d
    if heading == "face":                                    # the way the first frame faces
        hd = np.cross(J[0, 1] - J[0, 2], [0.0, 1.0, 0.0]) * hz
    psi = np.pi - np.arctan2(hd[0], hd[2])
    c_, s_ = np.cos(psi), np.sin(psi)
    M = np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]]) @ _A
    o = Pk[0] * hz
    keep = 0.0 if on_spot else travel                        # the displacement the body keeps
    dh = d / max(travel, 1e-9)
    at = np.array([x_mid + keep / 2, 0.0, floor_z])
    O = np.stack([o + (dh * (((Pk[j] - Pk[0]) * hz) @ dh) if on_spot else 0.0) for j in range(T)])
    if on_spot and spot == "all":
        O = Pk * hz
    if centre == "path":
        pel = (Pk * hz - O * hz) @ M.T
        at = np.array([x_mid - (pel[:, 0].min() + pel[:, 0].max()) / 2, -(pel[:, 1].min() + pel[:, 1].max()) / 2, floor_z])
    V = np.empty(Vk.shape, np.float32)
    low = Vk[:, :, 1].min()
    for j in range(T):
        oj = O[j].copy()
        oj[1] = Vk[j, :, 1].min() if ground == "frame" else low
        V[j] = (Vk[j] - oj) @ M.T + at
    return V, dict(travel_m=round(travel, 3), on_the_spot=bool(on_spot), x_mid=float(x_mid), heading=heading, centre=centre)
