"""SMPL-X parameters -> a motion file: the step between a motion generator such as Kimodo and the simulator.

    python tools/smplx_to_motion.py PARAMS.npz MOTION.npz --model MODEL_DIR [--up y|z] [--prompt TEXT] [--device cpu|cuda]

PARAMS.npz  SMPL-X parameters: the file Kimodo's command line writes with its SMPL-X model (*_amass.npz), the output of
            tools/kimodo_generate.py, or any other file with these names:
            trans [T, 3], root_orient [T, 3], pose_body [T, 63]; optional: betas (up to 16; default the mean shape),
            pose_hand [90] or [T, 90] (left hand 45, right hand 45; default flat hands), gender (default neutral),
            fps or mocap_frame_rate (default 30), prompt
MODEL_DIR   the folder that holds smplx/SMPLX_NEUTRAL.npz, the SMPL-X body model (v1.1) of https://smpl-x.is.tue.mpg.de
            (it is not part of this package: its licence does not allow passing it on)
--up        the up axis of the parameters; default: z for a file in the AMASS layout (it carries mocap_frame_rate, as
            Kimodo's *_amass.npz does), y otherwise
Needs: pip install smplx
"""
import argparse
import sys

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("params")
    ap.add_argument("motion")
    ap.add_argument("--model", required=True)
    ap.add_argument("--up", default=None, choices=("y", "z"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    try:
        import smplx
    except ImportError:
        sys.exit("error: the smplx package is not installed in this Python (pip install smplx)")

    z = np.load(a.params, allow_pickle=False)
    if not {"trans", "root_orient", "pose_body"} <= set(z.files):
        sys.exit("error: this file holds no SMPL-X parameters (trans, root_orient, pose_body)"
                 + ("; Kimodo writes them next to it, in the file that ends in _amass.npz" if "local_rot_mats" in z.files else ""))
    up = a.up or ("z" if "mocap_frame_rate" in z.files else "y")
    get = lambda k, d=None: z[k] if k in z.files else d  # noqa: E731
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=a.device)  # noqa: E731
    T = len(z["trans"])
    betas = np.atleast_1d(np.asarray(get("betas", np.zeros(10)), np.float32)).reshape(-1)[:16]
    hand = np.asarray(get("pose_hand", np.zeros(90)), np.float32)
    hand = np.broadcast_to(hand.reshape(-1, 90), (T, 90)).copy()
    try:
        model = smplx.create(model_path=a.model, model_type="smplx", gender=str(get("gender", "neutral")), use_pca=False,
                             flat_hand_mean=True, num_betas=len(betas), batch_size=T).to(a.device)
    except (OSError, AssertionError, ValueError, KeyError) as e:
        sys.exit(f"error: the SMPL-X model could not be read from {a.model}/smplx ({e})")
    if model.num_betas < len(betas):
        sys.exit(f"error: the SMPL-X model in {a.model}/smplx is an old one with {model.num_betas} shape numbers, this motion needs "
                 f"{len(betas)}: download SMPL-X v1.1 from https://smpl-x.is.tue.mpg.de")
    with torch.no_grad():
        out = model(betas=t(betas)[None].expand(T, -1), global_orient=t(z["root_orient"]), body_pose=t(z["pose_body"]),
                    left_hand_pose=t(hand[:, :45]), right_hand_pose=t(hand[:, 45:]), transl=t(z["trans"]))
    fps = float(get("fps", get("mocap_frame_rate", 30.0)))
    prompt = str(get("prompt", "")) if a.prompt is None else a.prompt
    np.savez(a.motion, verts=out.vertices.cpu().numpy().astype(np.float32), faces=np.asarray(model.faces, np.int32),
             joints=out.joints[:, :22].cpu().numpy().astype(np.float32), fps=fps, up=up, prompt=prompt)
    print(f"{a.motion}: {T} frames at {fps:g} per second, {out.vertices.shape[1]} vertices")


if __name__ == "__main__":
    main()
