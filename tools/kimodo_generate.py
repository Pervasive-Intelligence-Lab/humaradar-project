"""A sentence -> a motion, with Kimodo (https://github.com/nv-tlabs/kimodo): the SMPL-X parameters that
tools/smplx_to_motion.py turns into a motion file for the simulator.

    python tools/kimodo_generate.py "A person waves with the right hand." PARAMS.npz [--seconds 5] [--seed 0]
                                    [--steps 100] [--device cuda] [--model kimodo-smplx-rp]

Run it with the Python of an environment in which Kimodo is installed. Its SMPL-X model is used (the body the
simulator knows), at 30 frames per second, without constraints. The first run downloads Kimodo's models (about 17 GB;
request access to them first, see README.md). Loading takes about 20 s, a motion a few seconds. The text encoder takes
about 17 GB on the GPU; with TEXT_ENCODER_DEVICE=cpu in the environment it runs on the CPU and 3 GB are enough, and when
Kimodo's own encoder service (kimodo_textencoder) is running, that one is used and nothing has to be loaded.
PARAMS.npz: trans [T, 3], root_orient [T, 3], pose_body [T, 63], betas [16], pose_hand [90], gender, fps, prompt, seed,
            in Kimodo's frame (y up, metres, floor at y = 0).
"""
import argparse
import os
import socket
import sys
import time
from urllib.parse import urlparse


def gpu_memory_needed():
    """The free GPU memory (GB) Kimodo needs: 17 with its text encoder on the GPU, 3 when that runs elsewhere."""
    if os.environ.get("TEXT_ENCODER_DEVICE", "").lower() == "cpu":
        return 3.0
    url = urlparse(os.environ.get("TEXT_ENCODER_URL") or "http://127.0.0.1:9550/")       # where Kimodo looks for its service
    try:
        socket.create_connection((url.hostname, url.port or 80), 1).close()
        return 3.0
    except OSError:
        return 17.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text")
    ap.add_argument("params")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="kimodo-smplx-rp")
    a = ap.parse_args()
    text = " ".join(a.text.split())
    if not text:
        sys.exit("error: the text is empty")
    if not 1.0 <= a.seconds <= 10.0:
        sys.exit("error: a motion lasts 1 to 10 seconds")

    import numpy as np
    import torch

    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            sys.exit("error: no GPU is available to this Python, and Kimodo needs one")
        free, need = torch.cuda.mem_get_info()[0] / 2 ** 30, gpu_memory_needed()
        if free < need:
            sys.exit(f"error: the GPU has {free:.0f} GB free and Kimodo needs about {need:.0f} GB"
                     + ("; with TEXT_ENCODER_DEVICE=cpu in front of the command it needs 3 GB" if need > 3 else ""))
    try:
        from kimodo import load_model
        from kimodo.assets import skeleton_asset_path
        from kimodo.exports.smplx import get_amass_parameters
        from kimodo.tools import seed_everything
    except ImportError as e:
        sys.exit(f"error: Kimodo is not installed in this Python ({e})")

    t0 = time.time()
    model = load_model(a.model, device=a.device, default_family="Kimodo")
    fps = float(model.fps)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    seed_everything(a.seed)
    T = int(round(a.seconds * fps))
    out = model([text], T, num_denoising_steps=a.steps, constraint_lst=[], return_numpy=True, post_processing=False)
    trans, orient, body = get_amass_parameters(out["local_rot_mats"], out["root_positions"], model.skeleton, z_up=False)
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    np.savez(a.params, trans=f32(trans[0]), root_orient=f32(orient[0]), pose_body=f32(body[0]),
             betas=f32(np.load(skeleton_asset_path("smplx22", "beta.npy")))[:16],
             pose_hand=f32(np.load(skeleton_asset_path("smplx22", "mean_hands.npy"))), gender="neutral", fps=fps,
             prompt=text, seed=a.seed)
    print(f"{a.params}: {T} frames at {fps:g} per second ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
