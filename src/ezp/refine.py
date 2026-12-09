"""The fine search: a candidate period is searched again on the light curve itself.

A Fourier series with ``harmonics`` terms is fitted to every band by itself (the bands share the period,
not the shape), weighted by the errors. The score of a frequency is the share of the weighted variance the
fit explains, 1 - chi2 / chi2 of a constant per band. Plain numpy, no GPU.
"""

from __future__ import annotations

import numpy as np

from ezp.lightcurve import LightCurve

CELLS = 400_000  # trial frequencies x points handled at once (memory)


def score_curve(lc: LightCurve, freq: np.ndarray, harmonics: int = 4) -> np.ndarray:
    """The score (0 to 1) at every trial frequency (1 / days)."""
    freq = np.asarray(freq, dtype=np.float64)
    chi2, chi0 = np.zeros(len(freq)), 0.0
    n_par = 2 * harmonics + 1
    ridge = 1e-9 * np.eye(n_par)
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
        wy = w * y
        step = max(1, CELLS // len(t))
        for a in range(0, len(freq), step):
            f = freq[a : a + step]
            ph = 2 * np.pi * f[:, None] * (t - t_ref)[None, :]  # [F, N]
            Xt = np.empty((len(f), n_par, len(t)))  # rows: 1, cos(k ph) for k = 1..H, sin(k ph) for k = 1..H
            Xt[:, 0] = 1.0
            c1, s1 = np.cos(ph), np.sin(ph)
            Xt[:, 1], Xt[:, harmonics + 1] = c1, s1
            for j in range(2, harmonics + 1):  # cos and sin of j ph from those of (j - 1) ph: no new cos or sin calls
                Xt[:, j] = Xt[:, j - 1] * c1 - Xt[:, harmonics + j - 1] * s1
                Xt[:, harmonics + j] = Xt[:, harmonics + j - 1] * c1 + Xt[:, j - 1] * s1
            A = (Xt * w) @ Xt.transpose(0, 2, 1) + ridge  # [F, P, P]
            b = Xt @ wy  # [F, P]
            chi2[a : a + step] += c0 - np.einsum("fp,fp->f", b, np.linalg.solve(A, b[..., None])[..., 0])
    if chi0 <= 0:
        return np.zeros(len(freq))
    return np.clip(1.0 - chi2 / chi0, 0.0, 1.0)


def fine_search(lc: LightCurve, period: float, width: float = 0.01, oversample: int = 20, harmonics: int = 4,
                half_width: float | None = None, max_trials: int = 4000, moves: int = 3) -> tuple[float, float]:  # fmt: skip
    """The best period near ``period`` and its score.

    The range searched, in frequency, is ``half_width`` on each side when it is given (1 / days; a method
    that knows how well it places a candidate gives this, so few trials are needed), else the fraction
    ``width`` of the frequency. The step is 1 / (oversample x the length of the light curve), so the true
    peak cannot fall between two trials. When the best trial is at the edge of the range, the range is moved
    there and searched again, at most ``moves`` times. The best trial is then moved off the grid with a
    parabola through three points.
    """
    f0 = 1.0 / period
    step = 1.0 / (oversample * max(lc.span, period))
    half = width * f0 if half_width is None else half_width
    n = int(min(max(np.ceil(half / step), 2), max_trials // 2))
    for _ in range(moves + 1):
        freq = f0 + step * np.arange(-n, n + 1)
        freq = freq[freq > 0]
        s = score_curve(lc, freq, harmonics)
        i = int(np.argmax(s))
        if 0 < i < len(s) - 1:
            break
        f0 = freq[i]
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
