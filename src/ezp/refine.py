"""The fine search: a candidate period is searched again on the light curve itself.

A Fourier series with ``harmonics`` terms is fitted to every band by itself (the bands share the period,
not the shape), weighted by the errors. The score of a frequency is the share of the weighted variance the
fit explains, 1 - chi2 / chi2 of a constant per band. Plain numpy, no GPU.
"""

from __future__ import annotations

import numpy as np

from ezp.lightcurve import LightCurve


def score_curve(lc: LightCurve, freq: np.ndarray, harmonics: int = 4) -> np.ndarray:
    """The score (0 to 1) at every trial frequency (1 / days)."""
    freq = np.asarray(freq, dtype=np.float64)
    chi2, chi0 = np.zeros(len(freq)), 0.0
    k = np.arange(1, harmonics + 1)
    t_ref = lc.time[0]
    for t, y, e in lc.bands().values():
        if len(t) < 2:
            continue
        w = 1.0 / np.maximum(e, 1e-4) ** 2
        y = y - np.sum(w * y) / np.sum(w)
        c0 = float(np.sum(w * y * y))
        chi0 += c0
        if len(t) < 2 * harmonics + 4:  # too few points for the fit: this band only gets a constant
            chi2 += c0
            continue
        ph = 2 * np.pi * freq[:, None, None] * (t - t_ref)[None, :, None] * k[None, None, :]  # [F, N, H]
        X = np.concatenate([np.ones((len(freq), len(t), 1)), np.cos(ph), np.sin(ph)], axis=2)  # [F, N, 2H+1]
        Xw = X * w[None, :, None]
        A = np.einsum("fnp,fnq->fpq", Xw, X) + 1e-9 * np.eye(2 * harmonics + 1)
        b = np.einsum("fnp,n->fp", Xw, y)
        chi2 += c0 - np.einsum("fp,fp->f", b, np.linalg.solve(A, b[..., None])[..., 0])
    if chi0 <= 0:
        return np.zeros(len(freq))
    return np.clip(1.0 - chi2 / chi0, 0.0, 1.0)


def fine_search(lc: LightCurve, period: float, width: float = 0.01, oversample: int = 20, harmonics: int = 4,
                max_trials: int = 4000) -> tuple[float, float]:  # fmt: skip
    """The best period within ``width`` (a fraction) of ``period`` and its score.

    The step in frequency is 1 / (oversample x the length of the light curve), so the true peak cannot fall
    between two trials. The best trial is moved off the grid with a parabola through three points.
    """
    f0 = 1.0 / period
    step = 1.0 / (oversample * max(lc.span, period))
    n = int(min(max(np.ceil(width * f0 / step), 2), max_trials // 2))
    freq = f0 + step * np.arange(-n, n + 1)
    freq = freq[freq > 0]
    s = score_curve(lc, freq, harmonics)
    i = int(np.argmax(s))
    f, best = freq[i], float(s[i])
    if 0 < i < len(s) - 1:
        a, b, c = s[i - 1], s[i], s[i + 1]
        den = a - 2 * b + c
        if den < 0:
            shift = 0.5 * (a - c) / den
            f, best = f + shift * step, float(b - 0.25 * (a - c) * shift)
    return 1.0 / f, min(best, 1.0)


RATIOS = {"half": 0.5, "double": 2.0, "third": 1 / 3, "triple": 3.0}


def relation(period: float, ref: float, tol: float = 0.01) -> str:
    """How ``period`` relates to ``ref``: best (the same), half, double, third, triple or other."""
    r = period / ref
    if abs(r - 1) <= tol:
        return "best"
    for name, x in RATIOS.items():
        if abs(r / x - 1) <= tol:
            return name
    return "other"
