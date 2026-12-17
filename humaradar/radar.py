"""The radar: a 28.5 GHz bistatic channel sounder with one transmit antenna and a 256-element receive array.

Radar      the fixed numbers of the set-up (assets/radar.npz): positions, antenna patterns, delay axis, system pulse,
           absolute calibration, receiver noise.
Synth      per-element responses of point scatterers: element e's response to a path of length d (Tx -> scatterer -> e)
           is a P(D - d) exp(-jk d), with D the delay axis (bistatic path length), a the path's complex amplitude and P
           the system pulse (the sounder correlates a 2 GHz PN sequence, so P is ~15 cm wide in path length).
DAS        near-field delay-and-sum image: each element is read at its own bistatic delay to the voxel, the carrier
           phase is undone, and the elements are averaged.
"""
from pathlib import Path

import numpy as np
import torch

ASSETS = Path(__file__).resolve().parent.parent / "assets"
UP = 8                                    # the synthesis grid is UP times finer than the delay axis (2.3 mm)


class Radar:
    """The radar's fixed numbers and where its two antennas stand. World frame: x forward, y left, z up (metres). In
    the measured set-up the receive array's phase centre is the origin and the array looks along x.

    place() moves the antennas; a Radar starts in the measured set-up. The delay axis (path) is the measured window in
    the measured set-up; fit_window() lengthens it for a body the measured window does not hold."""

    def __init__(self, path=None):
        z = np.load(ASSETS / "radar.npz" if path is None else path)
        assert float(z["rx_heading_deg"]) == 0.0
        self.measured = dict(tx=z["tx"].astype(np.float64), tx_heading=float(z["tx_heading_deg"]),
                             rx=z["rx"].astype(np.float64), rx_heading=0.0)
        self.elem_local = z["elem"] - z["rx"]                                  # the elements in the array's own frame [256, 3]
        self.tx_tilt = float(z["tx_tilt_deg"])
        self.tx_pattern = (z["tx_az"], z["tx_el"], z["tx_gain"])
        self.rx_pattern = (z["rx_az"], z["rx_el"], z["rx_gain"])
        self.path_measured = z["delay_path_m"]                                 # the measured delay window [246]
        self.noise_measured = z["noise_power"]                                 # receiver noise per element and delay bin
        self.pulse = (z["pulse_x"], z["pulse_p"])                              # the system pulse on offsets x (m)
        self.los_k_db = float(z["los_k_db"])                                   # model units -> the sounder's units
        self.noise_weight = z["noise_weight"]                                  # relative noise power of each element
        self.elem_err = (float(z["elem_err_amp_db"]), float(z["elem_err_phase_deg"]))   # rms of the residual element errors
        self.floor_z = float(z["floor_z"])
        self.k0 = 2 * np.pi * float(z["fc_hz"]) / float(z["c0"])
        # the point both antennas of the measured set-up are aimed at: where their boresights cross
        tx, th = self.measured["tx"], np.deg2rad(self.measured["tx_heading"])
        self.centre = np.array([tx[0] - tx[1] / np.tan(th), 0.0])
        self.place()

    def place(self, tx=None, rx=None, tx_heading=None, rx_heading=None):
        """Stand the transmitter and the receive array at tx and rx [3] (metres; None = where they were measured).
        tx_heading, rx_heading: the azimuth each one faces (degrees from x towards y). Left out, an antenna that
        was moved faces the centre of the scene (self.centre) and one that was not keeps its measured heading."""
        m = self.measured
        self.tx = m["tx"].copy() if tx is None else np.asarray(tx, np.float64).reshape(3)
        self.rx = m["rx"].copy() if rx is None else np.asarray(rx, np.float64).reshape(3)
        face = lambda p, moved, h0: h0 if not moved else float(np.rad2deg(np.arctan2(self.centre[1] - p[1], self.centre[0] - p[0])))  # noqa: E731
        self.tx_heading = float(tx_heading) if tx_heading is not None else face(self.tx, not np.allclose(self.tx, m["tx"], atol=1e-6), m["tx_heading"])
        self.rx_heading = float(rx_heading) if rx_heading is not None else face(self.rx, not np.allclose(self.rx, m["rx"], atol=1e-6), m["rx_heading"])
        th = np.deg2rad(self.rx_heading)
        rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        self.elem = self.rx + self.elem_local @ rz.T                            # [256, 3]
        self.path, self.noise_power = self.path_measured, self.noise_measured
        return self

    @property
    def is_measured(self):
        """Whether the antennas stand and face as in the measured set-up."""
        m = self.measured
        return bool(np.allclose(self.tx, m["tx"], atol=1e-6) and np.allclose(self.rx, m["rx"], atol=1e-6)
                    and abs(self.tx_heading - m["tx_heading"]) < 1e-6 and abs(self.rx_heading - m["rx_heading"]) < 1e-6)

    def fit_window(self, points, margin=0.6):
        """Lengthen the delay axis so that it holds the echo of a body at points [N, 3]: the measured window, continued
        with the same step as far as the body's paths (transmitter -> point -> array) and a margin need. The receiver
        noise of the added bins is the median of the measured ones. Returns True if bins were added."""
        P = np.asarray(points, np.float64).reshape(-1, 3)
        d = np.linalg.norm(P - self.tx, axis=1) + np.linalg.norm(P - self.rx, axis=1)
        p0, dd, n = self.path_measured[0], self.path_measured[1] - self.path_measured[0], len(self.path_measured)
        before = max(0, int(np.ceil((p0 - (d.min() - margin)) / dd)))
        before = min(before, int(np.floor(p0 / dd)))                            # no path shorter than zero
        after = max(0, int(np.ceil(((d.max() + margin) - self.path_measured[-1]) / dd)))
        if not before and not after:
            self.path, self.noise_power = self.path_measured, self.noise_measured
            return False
        self.path = p0 + dd * np.arange(-before, n + after)
        med = np.float32(np.median(self.noise_measured))
        self.noise_power = np.concatenate([np.full(before, med, np.float32), self.noise_measured, np.full(after, med, np.float32)])
        return True

    def describe(self):
        """The set-up as plain numbers (for a file's header)."""
        r = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        return dict(tx=r(self.tx), rx=r(self.rx), tx_heading=round(self.tx_heading, 4), rx_heading=round(self.rx_heading, 4),
                    measured=self.is_measured)

    def sounder_units(self, Y):
        """A simulated response in the sounder's units (the direct path's absolute calibration)."""
        return Y * np.sqrt(10 ** (self.los_k_db / 10))

    def element_errors(self, seed=7):
        """One fixed draw of the elements' residual complex gains [E] (what the array calibration leaves)."""
        a_db, p_deg = self.elem_err
        g = np.random.default_rng(seed)
        n = len(self.elem)
        return (10 ** (g.normal(0, a_db, n) / 20) * np.exp(1j * np.deg2rad(g.normal(0, p_deg, n)))).astype(np.complex64)

    def sensor(self, Y, seed=7, noise_seed=0):
        """Y [T, delay, E] (sounder units) -> Y x the residual element errors + receiver noise. seed fixes the element
        draw, noise_seed the noise."""
        rng = np.random.default_rng(noise_seed)
        s = np.sqrt(np.asarray(self.noise_power)[None, :, None] * self.noise_weight[None, None, :] / 2)
        n = s * (rng.standard_normal(Y.shape) + 1j * rng.standard_normal(Y.shape))
        return (Y * self.element_errors(seed)[None, None, :] + n).astype(np.complex64)


class Synth:
    """Per-element response [delay, E] of point scatterers. Each scatterer's amplitude times exp(-jk d) is split
    linearly between the two nearest points of the fine grid, then convolved with the pulse and read out on the delay
    axis."""

    def __init__(self, radar, device="cpu"):
        x, P = radar.pulse
        self.k0, self.device, self.n_path = radar.k0, device, len(radar.path)
        self.d0, self.dd = radar.path[0], radar.path[1] - radar.path[0]
        self.J = (len(P) - 1) // 2
        self.tx = torch.as_tensor(radar.tx, dtype=torch.float32, device=device)
        self.E = torch.as_tensor(radar.elem, dtype=torch.float32, device=device)
        self.n = self.n_path * UP + 2 * self.J                          # fine grid, margin J on both sides
        self.start = self.d0 - self.J * self.dd / UP
        L = self.n + len(P) - 1
        self.L = 1 << (L - 1).bit_length()
        self.Pf = torch.fft.fft(torch.as_tensor(P, dtype=torch.complex64, device=device), self.L)

    def __call__(self, pts, amp, chunk=16384):
        """pts [N, 3], amp [N] complex -> response [delay, E] (torch complex64)."""
        dev = self.device
        pts = torch.as_tensor(pts, dtype=torch.float32, device=dev)
        amp = torch.as_tensor(amp, dtype=torch.complex64, device=dev)
        nE = self.E.shape[0]
        Y = torch.zeros(self.n * nE, dtype=torch.complex64, device=dev)
        col = torch.arange(nE, device=dev)
        for s in range(0, len(pts), chunk):
            q = pts[s:s + chunk]
            d = torch.linalg.norm(q - self.tx, dim=-1)[:, None] + torch.linalg.norm(q[:, None] - self.E[None], dim=-1)
            u = (d - self.start) / (self.dd / UP)
            i0 = u.floor()
            i, w, ok = i0.long().clamp(0, self.n - 2), (u - i0).float(), (i0 >= 0) & (i0 < self.n - 1)
            c = amp[s:s + chunk][:, None] * torch.exp(-1j * (self.k0 * d).float()) * ok
            idx = (i * nE + col[None]).reshape(-1)
            Y.index_add_(0, idx, ((1 - w) * c).reshape(-1))
            Y.index_add_(0, idx + nE, (w * c).reshape(-1))
        Y = torch.fft.ifft(torch.fft.fft(Y.view(self.n, nE), self.L, dim=0) * self.Pf[:, None], dim=0)
        return Y[2 * self.J + torch.arange(self.n_path, device=dev) * UP]


def grid_around(points, step=0.04, margin=0.5):
    """A Cartesian voxel grid around points [N, 3]: its three axes, its shape and its voxel centres [M, 3] (x slowest)."""
    lo, hi = points.min(0) - margin, points.max(0) + margin
    axes = [np.arange(a, b + step / 2, step) for a, b in zip(lo, hi)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return axes, tuple(len(a) for a in axes), np.stack([X, Y, Z], -1).reshape(-1, 3)


class DAS:
    """Delay-and-sum operator for fixed voxels Q [M, 3]."""

    def __init__(self, radar, Q, device="cpu", chunk=20000):
        tx = torch.as_tensor(radar.tx, dtype=torch.float64, device=device)
        E = torch.as_tensor(radar.elem, dtype=torch.float64, device=device)
        d0, dd, n_path = radar.path[0], radar.path[1] - radar.path[0], len(radar.path)
        ins, ii, ww, pp = [], [], [], []
        for s in range(0, len(Q), chunk):                      # in pieces: the float64 distances are the largest arrays
            q = torch.as_tensor(Q[s:s + chunk], dtype=torch.float64, device=device)
            d = torch.linalg.norm(q - tx, dim=-1)[:, None] + torch.linalg.norm(q[:, None] - E[None], dim=-1)
            u = (d - d0) / dd
            i = u.floor().long().clamp(0, n_path - 2)
            ins.append(((u > 0) & (u < n_path - 1)).all(1))
            ii.append(i)
            ww.append((u - i).float())
            pp.append(torch.exp(1j * (radar.k0 * d).float()).to(torch.complex64))
        self.inside, self.i, self.w, self.ph = torch.cat(ins), torch.cat(ii), torch.cat(ww), torch.cat(pp)
        self.col = torch.arange(E.shape[0], device=device)[None].expand_as(self.i)
        self.n_elem, self.device = E.shape[0], device

    def power(self, x):
        """DAS power [M] of one frame x [delay, E]; NaN for voxels outside the delay window."""
        B = torch.as_tensor(x, dtype=torch.complex64, device=self.device)
        z = ((1 - self.w) * B[self.i, self.col] + self.w * B[self.i + 1, self.col]) * self.ph
        p = ((z.sum(1).abs() ** 2).double() / self.n_elem ** 2).cpu().numpy()
        p[~self.inside.cpu().numpy()] = np.nan
        return p
