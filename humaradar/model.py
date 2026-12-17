"""The simulator: a body mesh per frame -> the radar's per-element responses and its image.

    sim = Simulator()                                  # the weights and the radar that come with the package
    out = sim.run(verts, faces)                        # verts [T, V, 3] in the radar's frame (see motion.place)
    out.responses[t]   complex [delay, element]        (only with keep_responses=True)
    out.voxels[t]      the image of frame t: [n, 4] uint8 = grid index (ix, iy, iz), 0.1 dB below the frame's peak
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import physics
from .radar import ASSETS, DAS, Radar, Synth, grid_around

PART_FILES = {18439: "parts_mhr.npy", 10475: "parts_smplx.npy"}     # the body topologies whose part labels come along


def part_labels(n_vertices):
    """The 16 body-part labels of a known topology (MHR: 18439 vertices, SMPL-X: 10475), or None."""
    name = PART_FILES.get(int(n_vertices))
    return None if name is None else np.load(ASSETS / name).astype(np.int64)


class Material:
    """The learned surface of the body: per body part a reflectivity scale against the skin's Fresnel reflectivity, the
    rms slope and the rms height of its roughness (assets/weights_*.json; see its "readable" table)."""

    def __init__(self, path=None):
        z = json.loads(Path(ASSETS / "weights_walking.json" if path is None else path).read_text())
        self.parts = list(z["parts"])
        ls = np.asarray(z["log_scale"], float) - float(z["log_scale_mean"])       # zero mean over the body
        L, beta = float(z["max_scale_db"]) / 10 * np.log(10), 5.0
        self.log_scale = L - np.log1p(np.exp(beta * (L - ls))) / beta           # capped softly at a perfect reflector
        self.slope_raw, self.rough_raw = np.asarray(z["slope_raw"], float), np.asarray(z["rough_raw"], float)
        self.max_height = float(z["max_height_m"])
        self.diffuse_gain = 10 ** (float(z["diffuse_gain_db"]) / 10)
        self.eps = complex(*z["eps_skin"])                                       # the skin's permittivity at 28.5 GHz

    def on_vertices(self, labels, device):
        """Per-vertex log reflectivity scale, rms slope and rms height (m) for part labels [V]."""
        lab = np.asarray(labels).astype(np.int64)
        assert lab.min() >= 0 and lab.max() < len(self.parts), "part labels must be 0 ... 15"
        t = lambda a: torch.as_tensor(a[lab], dtype=torch.float32, device=device)  # noqa: E731
        return t(self.log_scale), 0.05 + 1.45 * torch.sigmoid(t(self.slope_raw)), self.max_height * torch.sigmoid(t(self.rough_raw))


@dataclass
class Result:
    grid_origin: np.ndarray            # the image grid's first voxel centre [3] (m)
    grid_step: float                   # voxel size (m)
    grid_shape: tuple                  # voxels along x, y, z
    peak_db: np.ndarray                # [T] the image's peak power (dB, the sounder's units)
    voxels: list                       # per frame [n, 4] uint8: ix, iy, iz, 0.1 dB below the frame's peak
    responses: np.ndarray = None       # [T, delay, element] complex64, if kept
    keep_db: float = 12.0
    info: dict = field(default_factory=dict)


class Simulator:
    """tx: "wide" = the transmit antenna without its roll-off in elevation, so that the whole body is lit (the antenna
    of the set-up lights a band about 9 degrees high around head height); "measured" = the antenna as it is.
    radar: a Radar, e.g. Radar().place(tx=..., rx=...) for antennas that stand elsewhere; the Simulator reads where
    they stand when it is made. spacing: distance between the surface samples (m). sensor: add the residual element
    errors and the receiver noise. window: "radar" = the measured delay window, "body" = lengthened where the body's
    echo needs it, "auto" = "radar" in the measured set-up and "body" when the antennas were moved.
    """

    def __init__(self, weights=None, radar=None, tx="wide", device=None, spacing=2.5e-3, sensor=True, window="auto"):
        assert tx in ("wide", "measured"), tx
        assert window in ("auto", "radar", "body"), window
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.radar = radar if isinstance(radar, Radar) else Radar(radar)
        self.material = weights if isinstance(weights, Material) else Material(weights)
        self.tx_kind, self.spacing, self.sensor = tx, float(spacing), bool(sensor)
        self.window = ("radar" if self.radar.is_measured else "body") if window == "auto" else window
        r, dev = self.radar, self.device
        self.g_tx = physics.Pattern(*r.tx_pattern, r.tx, r.tx_heading, r.tx_tilt, dev)
        if tx == "wide":
            self.g_tx = physics.WideElevation(self.g_tx)
        self.g_rx = physics.Pattern(*r.rx_pattern, r.rx, r.rx_heading, 0.0, dev)
        self.tx = torch.as_tensor(r.tx, dtype=torch.float32, device=dev)
        self.rx = torch.as_tensor(r.rx, dtype=torch.float32, device=dev)
        self.synth = Synth(r, dev)

    def body(self, verts, faces, parts=None, seed=0):
        """Fix the surface samples, their material and their random phases for a motion verts [T, V, 3]."""
        verts = np.asarray(verts)
        labels = part_labels(verts.shape[1]) if parts is None else np.asarray(parts)
        if labels is None:
            raise ValueError(f"no part labels for a mesh of {verts.shape[1]} vertices: pass parts [V] with values 0 ... 15 "
                             f"({', '.join(self.material.parts)})")
        assert len(labels) == verts.shape[1], "one part label per vertex"
        surface = physics.Surface(verts, faces, self.spacing, device=self.device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        phase = torch.exp(2j * np.pi * torch.rand(len(surface), generator=g)).to(torch.complex64).to(self.device)
        return surface, self.material.on_vertices(labels, self.device), phase

    @torch.no_grad()
    def response(self, body, V):
        """The clean response [delay, element] (numpy complex64, model units) of one frame's vertices V [V, 3]."""
        surface, (log_scale, slope, rms_height), phase = body
        m = self.material
        idx, P, a_coh, a_inc = physics.scatter(surface, V, self.tx, self.rx, self.g_tx, self.g_rx, self.radar.k0, m.eps,
                                               log_scale, slope, rms_height, m.diffuse_gain)
        return self.synth(P, (a_coh + a_inc * phase[idx]).to(torch.complex64)).cpu().numpy()

    def measured(self, Y, frame=0):
        """A clean response in the sounder's units, with the sensor layer if it is on (the noise draw of this frame)."""
        Y = self.radar.sounder_units(Y.astype(np.complex64)[None])
        return (self.radar.sensor(Y, seed=7, noise_seed=7000 + frame) if self.sensor else Y.astype(np.complex64))[0]

    def run(self, verts, faces, parts=None, seed=0, image=True, keep_responses=False, keep_db=12.0, max_voxels=6000,
            grid_step=0.04, grid_margin=0.5, grid_stride=1, progress=None):
        """Simulate a motion: verts [T, V, 3] (metres, the radar's frame), faces [F, 3].

        image: the delay-and-sum image of every frame on a grid around the whole motion; each frame keeps the voxels
        within keep_db of its peak (at most max_voxels, the strongest first). keep_responses: also return every
        frame's per-element response. progress: called with (frame, frames, seconds)."""
        verts = np.asarray(verts, np.float32)
        t0 = time.time()
        if self.window == "body":                                # the delay axis for this body
            self.radar.fit_window(verts.reshape(-1, 3)[::7])
            self.synth = Synth(self.radar, self.device)
        body = self.body(verts, faces, parts, seed)
        out = Result(None, grid_step, None, np.zeros(len(verts)), [], keep_db=keep_db,
                     info=dict(samples=len(body[0]), tx=self.tx_kind, sensor=self.sensor, seed=seed, window=self.window,
                               delay_bins=len(self.radar.path)))
        if image:
            axes, shape, Q = grid_around(verts.reshape(-1, 3)[::grid_stride].astype(float), grid_step, grid_margin)
            if max(shape) > 256:
                raise ValueError(f"the motion spans {shape} voxels of {grid_step} m; the image format holds 256 per axis")
            das = DAS(self.radar, Q, self.device)
            out.grid_origin, out.grid_shape = np.array([a[0] for a in axes]), shape
            out.grid_step = float(axes[0][1] - axes[0][0])
        resp = []
        for j, V in enumerate(verts):
            S = self.measured(self.response(body, V), j)
            if keep_responses:
                resp.append(S)
            if image:
                p = 10 * np.log10(np.nan_to_num(das.power(S), nan=0.0) + 1e-30)
                rel = p.max() - p
                sel = np.flatnonzero(rel <= keep_db)
                sel = sel[np.argsort(rel[sel])][:max_voxels]
                ix, iy, iz = np.unravel_index(sel, shape)
                out.voxels.append(np.stack([ix, iy, iz, np.round(rel[sel] * 10)], 1).astype(np.uint8))
                out.peak_db[j] = float(p.max())
            if progress:
                progress(j + 1, len(verts), time.time() - t0)
        if keep_responses:
            out.responses = np.stack(resp)
        out.info["seconds"] = round(time.time() - t0, 1)
        return out
