"""Scattering of the body surface: physical optics plus a rough-surface (microfacet) term.

Amplitude of a surface element dA at r (e^{+jwt}, Tx -> r -> receive element):
    a = (jk / 4 pi) dA F sqrt(G_tx G_rx) / (|r - tx| |r - rx|),  phase exp(-jk path) added by radar.Synth
with F the Kirchhoff (tangent-plane) far-field term for the transmitted and received polarisations and the skin's
Fresnel coefficients on the local tangent plane.
A rough surface (rms height sigma_h, rms slope m) keeps the coherent fraction
    chi = exp(-(k sigma_h (cos_i + cos_s))^2 / 2)
of that field; the rest of the power, 1 - chi^2, is scattered incoherently as a Cook-Torrance microfacet lobe
(Beckmann slope distribution with rms slope m, Fresnel at the microfacet, Smith shadowing-masking):
    sigma0 = pi F D G per unit area, amplitude sqrt(sigma0 dA / 4 pi) sqrt(G_tx G_rx) / (r_i r_s)
with one fixed random phase per surface sample (a texture that moves with the body).
Every surface the transmitter lights is integrated.
"""
import numpy as np
import torch


def fresnel_te(cos_i, eps):
    """Perpendicular (TE) reflection coefficient for incidence cosine cos_i; eps = eps' - j eps'' (e^{+jwt})."""
    root = torch.sqrt(torch.as_tensor(eps, dtype=torch.complex64, device=cos_i.device) - (1 - cos_i ** 2))
    return (cos_i - root) / (cos_i + root)


def fresnel_tm(cos_i, eps):
    """Parallel (TM) reflection coefficient (-> +1 for a perfect conductor)."""
    e = torch.as_tensor(eps, dtype=torch.complex64, device=cos_i.device)
    root = torch.sqrt(e - (1 - cos_i ** 2))
    return (e * cos_i - root) / (e * cos_i + root)


def _cross(a, b):
    """Cross product of [N, 3] tensors (real or complex)."""
    return torch.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                        a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def pol_basis(k):
    """Vertical and horizontal polarisation unit vectors [N, 3] of waves travelling along the unit vectors k [N, 3]:
    h = z x k / |z x k|, v = h x k."""
    z = torch.zeros_like(k)
    z[:, 2] = 1.0
    h = _cross(z, k)
    h = h / h.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return _cross(h, k), h


def reflect_pol(e, k_i, n, eps):
    """A plane wave of unit polarisation e [N, 3] travelling along k_i, reflected by the tangent plane with unit normal
    n (k_i . n < 0) and permittivity eps: the TE part along s = k_i x n / |.|, the TM part along p = s x k.
    Returns k_r, e_r (complex)."""
    cos_i = -(k_i * n).sum(1)
    s = _cross(k_i, n)
    sn = s.norm(dim=1, keepdim=True)
    s = torch.where(sn > 1e-6, s / sn.clamp_min(1e-12), pol_basis(k_i)[1])        # normal incidence: any s
    p_i = _cross(s, k_i)
    k_r = k_i + 2 * cos_i[:, None] * n
    p_r = _cross(s, k_r)
    ec = e.to(torch.complex64)
    e_r = (fresnel_te(cos_i, eps)[:, None] * (e * s).sum(1, keepdim=True) * s
           + fresnel_tm(cos_i, eps)[:, None] * (e * p_i).sum(1, keepdim=True) * p_r)
    return k_r, e_r.to(ec.dtype)


def po_vector(e_i, k_i, k_s, n, eps):
    """Kirchhoff tangent-plane far-field vector per sample for the unit incident polarisation e_i: total surface fields
    E = e_i + e_r, eta H = k_i x e_i + k_r x e_r; currents eta J = n x eta H, M = -n x E; F = k_s x (k_s x eta J + M)."""
    k_r, e_r = reflect_pol(e_i, k_i, n, eps)
    ec = e_i.to(torch.complex64)
    E = ec + e_r
    H = _cross(k_i.to(torch.complex64), ec) + _cross(k_r.to(torch.complex64), e_r)
    nc = n.to(torch.complex64)
    J, M = _cross(nc, H), -_cross(nc, E)
    ks = k_s.to(torch.complex64)
    return _cross(ks, _cross(ks, J) + M)


def smith_g1(cos_v, m):
    """Smith shadowing-masking term for a Beckmann surface of rms slope m (Walter et al. 2007 rational fit)."""
    a = cos_v / (m * torch.sqrt((1 - cos_v ** 2).clamp_min(1e-12)))
    g = (3.535 * a + 2.181 * a ** 2) / (1 + 2.276 * a + 2.577 * a ** 2)
    return torch.where(a < 1.6, g, torch.ones_like(g))


class Pattern:
    """Antenna power pattern on an azimuth x elevation grid (degrees, the antenna's own frame), bilinear lookup,
    normalised to its peak; directions beyond the grid take the edge value. tilt_deg: boresight elevation (up > 0)."""

    def __init__(self, az, el, gain, origin, heading_deg, tilt_deg=0.0, device="cpu"):
        self.az, self.el = np.asarray(az, np.float64), np.asarray(el, np.float64)
        self.G = torch.as_tensor(np.asarray(gain), dtype=torch.float32, device=device)
        self.origin = torch.as_tensor(np.asarray(origin), dtype=torch.float32, device=device)
        self.heading, self.tilt = float(heading_deg), float(tilt_deg)

    def __call__(self, P, tilt_deg=None):
        d = P - self.origin
        az = torch.remainder(torch.rad2deg(torch.atan2(d[:, 1], d[:, 0])) - self.heading + 180, 360) - 180
        el = torch.rad2deg(torch.atan2(d[:, 2], torch.hypot(d[:, 0], d[:, 1]))) - \
            (self.tilt if tilt_deg is None else tilt_deg)
        u = ((az - self.az[0]) / (self.az[1] - self.az[0])).clamp(0, len(self.az) - 1 - 1e-4)
        v = ((el - self.el[0]) / (self.el[1] - self.el[0])).clamp(0, len(self.el) - 1 - 1e-4)
        i, j = u.long(), v.long()
        wu, wv = u - i, v - j
        G = self.G
        return ((1 - wu) * (1 - wv) * G[i, j] + wu * (1 - wv) * G[i + 1, j] + (1 - wu) * wv * G[i, j + 1]
                + wu * wv * G[i + 1, j + 1])


class WideElevation:
    """A transmit pattern without its roll-off in elevation: every point is looked up at the boresight's elevation, so
    the whole height of the body is lit the same (a what-if antenna; the azimuth pattern is unchanged)."""

    def __init__(self, pattern):
        self.p = pattern

    def __call__(self, P, tilt_deg=None):
        d = P - self.p.origin
        h = torch.hypot(d[:, 0], d[:, 1])
        tilt = self.p.tilt if tilt_deg is None else tilt_deg
        Q = torch.stack([P[:, 0], P[:, 1], self.p.origin[2] + h * float(np.tan(np.deg2rad(tilt)))], 1)
        return self.p(Q, tilt_deg)


class Surface:
    """Dense sample points on a mesh of fixed topology: every face is split into n^2 equal sub-triangles (n from its
    longest edge over all frames, spacing <= h) and sampled at their centroids. Positions use Phong tessellation (each
    sample pulled towards the tangent planes at the face's vertices, weight alpha), so that coarse flat faces do not
    act as small mirrors; normals are interpolated vertex normals."""

    def __init__(self, verts_all, faces, h=2.5e-3, alpha=0.75, device="cpu"):
        F = np.asarray(faces)
        edge = np.max([np.linalg.norm(verts_all[:, F[:, a]] - verts_all[:, F[:, b]], axis=-1).max(0)
                       for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
        n = np.maximum(np.ceil(edge / h).astype(int), 1)
        face, s, t, w = [], [], [], []
        for m in np.unique(n):
            ii, jj = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
            up = ii + jj <= m - 1
            dn = ii + jj <= m - 2
            st = np.r_[np.c_[ii[up] + 1 / 3, jj[up] + 1 / 3], np.c_[ii[dn] + 2 / 3, jj[dn] + 2 / 3]] / m
            idx = np.nonzero(n == m)[0]
            face.append(np.repeat(idx, len(st)))
            s.append(np.tile(st[:, 0], len(idx)))
            t.append(np.tile(st[:, 1], len(idx)))
            w.append(np.full(len(idx) * len(st), 1.0 / m ** 2))
        cat = lambda x, dt: torch.as_tensor(np.concatenate(x), dtype=dt, device=device)  # noqa: E731
        self.face, self.s, self.t, self.w = cat(face, torch.long), cat(s, torch.float32), cat(t, torch.float32), \
            cat(w, torch.float32)
        self.F = torch.as_tensor(F, dtype=torch.long, device=device)
        self.alpha, self.device = alpha, device

    def __len__(self):
        return len(self.face)

    def sample(self, V):
        """Vertices [V, 3] -> sample positions [M, 3], unit normals [M, 3], areas [M]."""
        V = torch.as_tensor(V, dtype=torch.float32, device=self.device)
        F = self.F
        fn = torch.linalg.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        vn = torch.zeros_like(V)
        for k in range(3):
            vn.index_add_(0, F[:, k], fn)
        vn = vn / vn.norm(dim=1, keepdim=True).clamp_min(1e-12)
        f, s, t = self.face, self.s[:, None], self.t[:, None]
        b = (1 - s - t, s, t)
        Vk = [V[F[f, k]] for k in range(3)]
        Nk = [vn[F[f, k]] for k in range(3)]
        P = b[0] * Vk[0] + b[1] * Vk[1] + b[2] * Vk[2]
        if self.alpha:
            Q = sum(b[k] * (P - ((P - Vk[k]) * Nk[k]).sum(1, keepdim=True) * Nk[k]) for k in range(3))
            P = (1 - self.alpha) * P + self.alpha * Q
        N = b[0] * Nk[0] + b[1] * Nk[1] + b[2] * Nk[2]
        N = N / N.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return P, N, 0.5 * fn.norm(dim=1)[f] * self.w

    def interpolate(self, values, idx):
        """Per-vertex values [V] at the surface samples idx (barycentric)."""
        F = self.F[self.face[idx]]
        s, t = self.s[idx], self.t[idx]
        w = torch.stack([1 - s - t, s, t], 1)
        return (values[F] * w).sum(1)


def scatter(surface, V, tx, rx, g_tx, g_rx, k0, eps, log_scale, slope, rms_height, diffuse_gain=1.0, pol="VV"):
    """The lit samples of the body at vertices V and the two parts of their amplitudes.

    log_scale, slope, rms_height: per-vertex material (natural log of the reflectivity scale against the skin's
    Fresnel reflectivity, rms slope of the microfacet lobe, rms height in metres). pol: transmit then receive
    polarisation ("V" / "H"). Returns the samples' indices into the surface [M'], their positions [M', 3], the coherent
    amplitudes [M'] (complex) and the magnitudes of the incoherent amplitudes [M'] (real): a sample's amplitude is
    a_coh + a_inc x its random phase.
    """
    P, N, dA = surface.sample(V)
    di = P - tx
    r_i = di.norm(dim=1)
    ds = rx - P
    r_s = ds.norm(dim=1)
    cos_i = -(di * N).sum(1) / r_i
    cos_s = (ds * N).sum(1) / r_s
    idx = torch.nonzero(cos_i > 0)[:, 0]                           # every surface the transmitter lights
    P, N, dA, r_i, r_s = P[idx], N[idx], dA[idx], r_i[idx], r_s[idx]
    cos_i, cos_s, di, ds = cos_i[idx], cos_s[idx], di[idx], ds[idx]
    k_i, k_s = di / r_i[:, None], ds / r_s[:, None]
    e_i = pol_basis(k_i)[0 if pol[0] == "V" else 1]
    e_s = pol_basis(k_s)[0 if pol[1] == "V" else 1].to(torch.complex64)
    bracket = (e_s * po_vector(e_i, k_i, k_s, N, eps)).sum(1)
    g = torch.sqrt(g_tx(P) * g_rx(P)) / (r_i * r_s)
    amp = (1j * k0 / (4 * np.pi)) * dA * g * bracket
    scale = torch.exp(surface.interpolate(log_scale, idx))
    sl = surface.interpolate(slope, idx)
    rh = surface.interpolate(rms_height, idx)
    amp = amp * torch.sqrt(scale)
    chi = torch.exp(-0.5 * (k0 * rh * (cos_i + cos_s.clamp(min=0))) ** 2)
    wi, wo = -di / r_i[:, None], ds / r_s[:, None]              # towards the Tx, towards the Rx
    hv = wi + wo
    hv = hv / hv.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos_h = (hv * N).sum(1).clamp(1e-6, 1)
    m2 = sl ** 2
    D = torch.exp(-(1 - cos_h ** 2) / (cos_h ** 2 * m2)) / (np.pi * m2 * cos_h ** 4)
    Fm = (e_s * reflect_pol(e_i, k_i, hv, eps)[1]).sum(1).abs() ** 2      # the microfacet mirrors k_i onto the Rx
    G = smith_g1(cos_i, sl) * smith_g1(cos_s.clamp(min=1e-6), sl) * (cos_s > 0)
    sigma0 = np.pi * Fm * D * G * scale
    a2 = sigma0 * dA / (4 * np.pi) * (1 - chi ** 2)
    return idx, P, chi * amp, torch.sqrt(a2 * diffuse_gain) * g
