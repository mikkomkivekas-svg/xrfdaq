"""Fast spectrum analysis for in-line use.

Two fit modes, both sub-millisecond for a ~200-bin region:

* LineFit  - xrfit-style: Gaussian lines at tabulated energies with widths from a detector
             resolution model, plus a polynomial background. Areas are linear parameters, so each
             frame is one weighted linear least-squares solve (design matrix built once).
* PeakFit  - one free Gaussian (area, centroid, width) on a linear background, for checking a
             single peak's position and resolution. Gauss-Newton from a moment-based start.

A Calibration maps the chosen signal (rate or ratio) to a quantity (e.g. g/m2 Si) and compares
it with a reference/target value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.special import erf

SQ2PI = math.sqrt(2 * math.pi)
FWHM_PER_SIGMA = 2.354820045

# ---- line library (keV, relative intensity within the group) ---------------------------------
# Kb/Ka ratios are approximate; for a 5 kV excitation of light elements they are small anyway.
LINES: dict[str, list[tuple[str, float, float]]] = {
    "C":  [("Ka", 0.2770, 1.0)],
    "N":  [("Ka", 0.3924, 1.0)],
    "O":  [("Ka", 0.5249, 1.0)],
    "F":  [("Ka", 0.6768, 1.0)],
    "Na": [("Ka", 1.0410, 1.0), ("Kb", 1.0711, 0.01)],
    "Mg": [("Ka", 1.2536, 1.0), ("Kb", 1.3022, 0.013)],
    "Al": [("Ka", 1.4867, 1.0), ("Kb", 1.5575, 0.015)],
    "Si": [("Ka", 1.7398, 1.0), ("Kb", 1.8359, 0.03)],
    "P":  [("Ka", 2.0137, 1.0), ("Kb", 2.1391, 0.04)],
    "S":  [("Ka", 2.3078, 1.0), ("Kb", 2.4640, 0.06)],
    "Cl": [("Ka", 2.6224, 1.0), ("Kb", 2.8156, 0.08)],
    "Ar": [("Ka", 2.9577, 1.0), ("Kb", 3.1905, 0.10)],
    "K":  [("Ka", 3.3138, 1.0), ("Kb", 3.5896, 0.11)],
    "Ca": [("Ka", 3.6917, 1.0), ("Kb", 4.0127, 0.12)],
    "Ti": [("Ka", 4.5109, 1.0), ("Kb", 4.9318, 0.13)],
    "Fe": [("Ka", 6.4038, 1.0), ("Kb", 7.0580, 0.13)],
    "Rh-L": [("Ll", 2.3767, 0.04), ("La", 2.6968, 1.0), ("Lb1", 2.8344, 0.45),
             ("Lb2", 3.0013, 0.08), ("Lg1", 3.1436, 0.04)],
}


def peak_energy(element: str) -> float:
    return max(LINES[element], key=lambda l: l[2])[1]


# ---- energy calibration and resolution --------------------------------------------------------

@dataclass
class EnergyCal:
    offset_kev: float = 0.0          # E(keV) = offset + gain*ch + quad*ch^2
    gain_kev: float = 0.005
    quad: float = 0.0
    noise_ev: float = 120.0          # electronic noise FWHM (eV); depends on peaking time
    fano: float = 0.115

    def energy(self, ch):
        ch = np.asarray(ch, dtype=float)
        return self.offset_kev + self.gain_kev * ch + self.quad * ch * ch

    def channel(self, e_kev):
        e = np.asarray(e_kev, dtype=float)
        if self.quad == 0:
            return (e - self.offset_kev) / self.gain_kev
        a, b, c = self.quad, self.gain_kev, self.offset_kev - e
        return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)

    def fwhm_kev(self, e_kev):
        e_ev = np.asarray(e_kev, dtype=float) * 1000
        return np.sqrt(self.noise_ev ** 2 + FWHM_PER_SIGMA ** 2 * 3.66 * self.fano * e_ev) / 1000

    @classmethod
    def from_device(cls, gain_raw: float, offset_bins: float, noise_ev: float = 120.0):
        g = 27.305 / max(gain_raw, 1)                 # keV/bin; 5461 -> 5 eV/bin (approximate)
        return cls(offset_kev=-offset_bins * g, gain_kev=g, noise_ev=noise_ev)

    @classmethod
    def two_point(cls, ch1, e1, ch2, e2, noise_ev=120.0):
        g = (e2 - e1) / (ch2 - ch1)
        return cls(offset_kev=e1 - g * ch1, gain_kev=g, noise_ev=noise_ev)


# ---- results ----------------------------------------------------------------------------------

@dataclass
class LineResult:
    element: str
    area: float
    sigma: float
    rate: float = 0.0           # counts per live second
    rate_sigma: float = 0.0


@dataclass
class FitResult:
    lines: dict[str, LineResult]
    background: np.ndarray        # coefficients
    chi2r: float
    model: np.ndarray             # model counts over the ROI
    roi: tuple[int, int]          # channel slice [lo, hi)
    elapsed_us: float = 0.0


# ---- line fit ---------------------------------------------------------------------------------

def _gauss_bins(edges_kev: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Exact Gaussian integral over bin edges (robust for narrow peaks / coarse bins)."""
    z = (edges_kev - mu) / (sigma * math.sqrt(2))
    c = 0.5 * (1 + erf(z))
    return np.diff(c)


@dataclass
class LineFitConfig:
    elements: list[str] = field(default_factory=lambda: ["Al", "Si"])
    roi_kev: tuple[float, float] = (1.2, 2.2)
    bg_order: int = 1               # 0 constant, 1 linear, 2 quadratic, -1 none
    energy_shift_kev: float = 0.0   # small global shift (from auto-tune)


class LineFit:
    """Fixed-shape multi-line fit. Build once per (calibration, config, nbins); call per frame."""

    def __init__(self, cal: EnergyCal, cfg: LineFitConfig, nbins: int):
        self.cal, self.cfg, self.nbins = cal, cfg, nbins
        lo = int(max(0, math.floor(float(cal.channel(cfg.roi_kev[0])))))
        hi = int(min(nbins, math.ceil(float(cal.channel(cfg.roi_kev[1]))) + 1))
        if hi - lo < 5:
            raise ValueError("fit region too small for the current energy calibration")
        self.lo, self.hi = lo, hi
        ch = np.arange(lo, hi)
        edges = cal.energy(np.arange(lo, hi + 1) - 0.5)
        x = cal.energy(ch)
        xc = (x - x.mean()) / max(np.ptp(x), 1e-9)
        cols, names = [], []
        for el in cfg.elements:
            shape = np.zeros(hi - lo)
            for _, e, rel in LINES[el]:
                e = e + cfg.energy_shift_kev
                s = float(cal.fwhm_kev(e)) / FWHM_PER_SIGMA
                shape += rel * _gauss_bins(edges, e, s)
            norm = sum(r for _, _, r in LINES[el])
            cols.append(shape / norm)              # area parameter = counts in all lines of el
            names.append(el)
        for k in range(cfg.bg_order + 1):
            cols.append(xc ** k)
        self.A = np.column_stack(cols)
        self.names = names
        self.nl = len(names)

    def fit(self, spectrum: np.ndarray, live_time: float | None = None) -> FitResult:
        import time
        t0 = time.perf_counter()
        y = np.asarray(spectrum[self.lo:self.hi], dtype=float)
        A = self.A
        # pass 1: weights from smoothed data; pass 2: weights from model (Poisson, no bias at low counts)
        w = 1.0 / np.maximum(np.convolve(y, np.ones(5) / 5, mode="same"), 1.0)
        for _ in range(2):
            Aw = A * w[:, None]
            M = A.T @ Aw
            p = np.linalg.solve(M, Aw.T @ y)
            m = A @ p
            w = 1.0 / np.maximum(m, 1.0)
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        dof = max(1, len(y) - len(p))
        chi2r = float(np.sum((y - m) ** 2 * w) / dof)
        lines = {}
        for i, n in enumerate(self.names):
            s = math.sqrt(max(cov[i, i], 0.0))
            r = LineResult(n, float(p[i]), s)
            if live_time and live_time > 0:
                r.rate, r.rate_sigma = r.area / live_time, s / live_time
            lines[n] = r
        return FitResult(lines, p[self.nl:], chi2r, m, (self.lo, self.hi),
                         (time.perf_counter() - t0) * 1e6)

    def autotune(self, spectrum: np.ndarray) -> tuple[float, float]:
        """Refine global energy shift and noise FWHM on a well-counted spectrum (nonlinear, ~10 ms).
        Returns (shift_keV, noise_eV) and leaves the caller to rebuild the fit."""
        from scipy.optimize import least_squares
        y = np.asarray(spectrum[self.lo:self.hi], float)
        base_noise = self.cal.noise_ev

        def resid(q):
            cal = EnergyCal(self.cal.offset_kev, self.cal.gain_kev, self.cal.quad, q[1], self.cal.fano)
            cfg = LineFitConfig(self.cfg.elements, self.cfg.roi_kev, self.cfg.bg_order, q[0])
            lf = LineFit(cal, cfg, self.nbins)
            Aw = lf.A / np.sqrt(np.maximum(y, 1))[:, None]
            p, *_ = np.linalg.lstsq(Aw, y / np.sqrt(np.maximum(y, 1)), rcond=None)
            return Aw @ p - y / np.sqrt(np.maximum(y, 1))

        r = least_squares(resid, [self.cfg.energy_shift_kev, base_noise],
                          bounds=([-0.1, 20.0], [0.1, 400.0]), diff_step=[1e-3, 1e-2])
        return float(r.x[0]), float(r.x[1])


# ---- single free peak --------------------------------------------------------------------------

@dataclass
class PeakResult:
    area: float
    area_sigma: float
    centroid_kev: float
    centroid_sigma: float
    fwhm_ev: float
    fwhm_sigma: float
    bg: tuple[float, float]
    chi2r: float
    ok: bool
    elapsed_us: float = 0.0


def fit_peak(spectrum: np.ndarray, cal: EnergyCal, roi_kev: tuple[float, float], iters: int = 15) -> PeakResult:
    """Gaussian + linear background with free area, centroid and width (Gauss-Newton)."""
    import time
    t0 = time.perf_counter()
    lo = int(max(0, math.floor(float(cal.channel(roi_kev[0])))))
    hi = int(min(len(spectrum), math.ceil(float(cal.channel(roi_kev[1]))) + 1))
    y = np.asarray(spectrum[lo:hi], float)
    x = cal.energy(np.arange(lo, hi))
    dx = float(np.mean(np.diff(x))) if len(x) > 1 else cal.gain_kev
    n = len(y)
    if n < 6 or y.sum() <= 0:
        return PeakResult(0, 0, float("nan"), 0, float("nan"), 0, (0, 0), float("nan"), False)
    # start: linear background through the ROI ends, moments of the excess
    k = max(2, n // 10)
    b0, b1 = np.polyfit(np.r_[x[:k], x[-k:]], np.r_[y[:k], y[-k:]], 1)
    ex = np.clip(y - (b0 * x + b1), 0, None)
    a = ex.sum()
    mu = float((ex * x).sum() / a) if a > 0 else float(x[np.argmax(y)])
    s = float(math.sqrt(max((ex * (x - mu) ** 2).sum() / a, dx * dx))) if a > 0 else 3 * dx
    s = min(max(s, dx), np.ptp(x) / 3)
    p = np.array([max(a, 1.0), mu, s, b0, b1])
    w = 1.0 / np.maximum(y, 1.0)
    ok = True
    for _ in range(iters):
        A_, m_, s_, c0, c1 = p
        g = np.exp(-0.5 * ((x - m_) / s_) ** 2) / (s_ * SQ2PI) * dx
        model = A_ * g + c0 * x + c1
        J = np.column_stack([g, A_ * g * (x - m_) / s_ ** 2,
                             A_ * g * (((x - m_) ** 2) / s_ ** 3 - 1 / s_), x, np.ones(n)])
        Jw = J * w[:, None]
        H = J.T @ Jw + 1e-9 * np.eye(5)
        step = np.linalg.solve(H, Jw.T @ (y - model))
        p = p + step
        p[2] = abs(p[2]) if p[2] != 0 else dx
        w = 1.0 / np.maximum(model, 1.0)
        if abs(step[1]) < 1e-6 and abs(step[2]) < 1e-6:
            break
    else:
        ok = False
    A_, m_, s_, c0, c1 = p
    g = np.exp(-0.5 * ((x - m_) / s_) ** 2) / (s_ * SQ2PI) * dx
    model = A_ * g + c0 * x + c1
    J = np.column_stack([g, A_ * g * (x - m_) / s_ ** 2,
                         A_ * g * (((x - m_) ** 2) / s_ ** 3 - 1 / s_), x, np.ones(n)])
    try:
        cov = np.linalg.inv(J.T @ (J * w[:, None]))
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err, ok = np.full(5, np.nan), False
    chi2r = float(np.sum((y - model) ** 2 * w) / max(1, n - 5))
    ok = ok and x[0] < m_ < x[-1] and A_ > 0
    return PeakResult(float(A_), float(err[0]), float(m_), float(err[1]),
                      float(s_ * FWHM_PER_SIGMA * 1000), float(err[2] * FWHM_PER_SIGMA * 1000),
                      (float(c0), float(c1)), chi2r, bool(ok), (time.perf_counter() - t0) * 1e6)


# ---- calibration / reference comparison ------------------------------------------------------

@dataclass
class Calibration:
    """quantity = f(signal).  signal = rate of `element` (cps) or its ratio to `normalize_by`."""
    name: str = "Si"
    unit: str = "g/m²"
    element: str = "Si"
    normalize_by: str = ""                 # "" = none, or an element in the fit (e.g. "Rh-L", "Ar")
    model: str = "linear"                  # linear | quadratic | power | table
    coeffs: list[float] = field(default_factory=lambda: [0.0, 1.0])
    points: list[tuple[float, float]] = field(default_factory=list)   # (signal, known quantity)
    target: float | None = None
    tolerance: float | None = None         # absolute, in `unit`

    def signal(self, lines: dict[str, LineResult]) -> tuple[float, float]:
        r = lines.get(self.element)
        if r is None:
            return float("nan"), float("nan")
        if not self.normalize_by:
            return r.rate, r.rate_sigma
        d = lines.get(self.normalize_by)
        if d is None or d.area <= 0:
            return float("nan"), float("nan")
        v = r.area / d.area
        rel = math.hypot(r.sigma / r.area if r.area else 0, d.sigma / d.area)
        return v, abs(v) * rel

    def evaluate(self, s: float) -> float:
        c = self.coeffs
        if self.model == "linear":
            return c[0] + c[1] * s
        if self.model == "quadratic":
            return c[0] + c[1] * s + c[2] * s * s
        if self.model == "power":
            return c[0] * np.sign(s) * abs(s) ** c[1]
        if self.model == "table":
            pts = sorted(self.points)
            if len(pts) < 2:
                return float("nan")
            xs, ys = zip(*pts)
            if s < xs[0]:        # linear extrapolation outside the table
                i, j = 0, 1
            elif s > xs[-1]:
                i, j = -2, -1
            else:
                return float(np.interp(s, xs, ys))
            return float(ys[i] + (s - xs[i]) * (ys[j] - ys[i]) / (xs[j] - xs[i]))
        raise ValueError(self.model)

    def derivative(self, s: float) -> float:
        h = max(abs(s) * 1e-4, 1e-9)
        return (self.evaluate(s + h) - self.evaluate(s - h)) / (2 * h)

    def quantity(self, lines) -> tuple[float, float, float, float]:
        """Returns (signal, signal_sigma, quantity, quantity_sigma)."""
        s, ss = self.signal(lines)
        if not math.isfinite(s):
            return s, ss, float("nan"), float("nan")
        q = self.evaluate(s)
        return s, ss, q, abs(self.derivative(s)) * ss

    def status(self, q: float) -> str:
        if self.target is None or not math.isfinite(q):
            return ""
        if self.tolerance is None:
            return f"{(q - self.target) / self.target * 100:+.1f} %" if self.target else ""
        d = q - self.target
        return "OK" if abs(d) <= self.tolerance else ("HIGH" if d > 0 else "LOW")

    def fit_from_points(self):
        """Least-squares coefficients from the reference points (linear/quadratic/power)."""
        if len(self.points) < 2:
            raise ValueError("need at least two reference points")
        xs, ys = (np.array(v, float) for v in zip(*self.points))
        if self.model == "linear":
            b, a = np.polyfit(xs, ys, 1)
            self.coeffs = [float(a), float(b)]
        elif self.model == "quadratic":
            if len(xs) < 3:
                raise ValueError("quadratic needs three points")
            c, b, a = np.polyfit(xs, ys, 2)
            self.coeffs = [float(a), float(b), float(c)]
        elif self.model == "power":
            m = (xs > 0) & (ys > 0)
            b, la = np.polyfit(np.log(xs[m]), np.log(ys[m]), 1)
            self.coeffs = [float(math.exp(la)), float(b)]
        return self.coeffs

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["points"] = [tuple(p) for p in d.get("points", [])]
        return cls(**d)
