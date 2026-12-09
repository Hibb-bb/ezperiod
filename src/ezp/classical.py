"""Classical candidate methods. Each takes a LightCurve and returns periods, best first.

Every method also says how well it places a candidate: ``placed(lc)`` is the largest distance, in
frequency (1 / days), between a candidate and the true peak. The fine search then looks only that far.
"""

from __future__ import annotations

import numpy as np

from ezp.lightcurve import LightCurve


def placed(lc: LightCurve) -> float:
    """A peak of a periodogram of the whole light curve is about 1 / length wide, and the grids here have
    at least two trials per 1 / length. So a candidate is within half of 1 / length of its peak."""
    return 0.5 / max(lc.span, 1e-6)


def _peaks(freq: np.ndarray, power: np.ndarray, top: int, p_max: float, min_sep: float = 0.01) -> list[float]:
    """The ``top`` highest local peaks as periods, then the double of each (for a star with two alike dips
    per cycle the strongest peak is at half the true period)."""
    if len(power) < 3:
        return []
    idx = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    if len(idx) > 50 * top:
        idx = idx[np.argpartition(power[idx], -50 * top)[-50 * top :]]
    out: list[float] = []
    for i in idx[np.argsort(power[idx])[::-1]]:
        p = 1.0 / freq[i]
        if all(abs(p / q - 1) > min_sep for q in out):
            out.append(float(p))
        if len(out) == top:
            break
    doubles = [2 * p for p in out if 2 * p <= p_max and all(abs(2 * p / q - 1) > min_sep for q in out)]
    return out + doubles


def _fast_len(n: int) -> int:
    """The smallest number >= n of the form 2^a 3^b 5^c (a fast length for the FFT)."""
    best = 1 << (n - 1).bit_length()
    m5 = 1
    while m5 < best:
        m = m5
        while m < best:
            q = -(-n // m)  # the power of two must be at least this
            x = m << (q - 1).bit_length()
            best = min(best, x)
            m *= 3
        m5 *= 5
    return best


def fft_periodogram(lc: LightCurve, p_min: float, p_max: float, top: int = 5, oversample: float = 2.0, grid: float = 2.0) -> list[float]:
    """Peaks of a weighted periodogram, computed with one FFT for all bands together.

    Every band has its weighted mean taken off. The points are put on a regular time grid of
    1 / (2 x grid x the highest frequency) days (so a point is moved by at most half a cell: at the highest
    frequency this costs about a fifth of the power with grid = 2, less below), and the power is
    |sum of w y exp(-2 pi i f t)|^2. This is the classical periodogram, not Lomb-Scargle: the two differ
    only at the lowest frequencies and for very few points. Good for finding candidates; the fine search
    gives the period."""
    span = lc.span
    if span <= 0:
        return []
    wy = np.empty(len(lc))
    for b in np.unique(lc.band):
        m = lc.band == b
        w = 1.0 / np.maximum(lc.err[m], 1e-4) ** 2
        wy[m] = w * (lc.mag[m] - np.sum(w * lc.mag[m]) / np.sum(w))
    dt = p_min / (2.0 * grid)
    n = _fast_len(int(np.ceil(oversample * span / dt)) + 1)
    cells = np.rint((lc.time - lc.time[0]) / dt).astype(np.int64)
    power = np.abs(np.fft.rfft(np.bincount(cells, weights=wy, minlength=n))) ** 2
    freq = np.arange(len(power)) / (n * dt)
    keep = (freq >= 1.0 / p_max) & (freq <= 1.0 / p_min)
    return _peaks(freq[keep], power[keep], top, p_max)


def lomb_scargle(lc: LightCurve, p_min: float, p_max: float, top: int = 5, oversample: int = 5) -> list[float]:
    """Peaks of a Lomb-Scargle periodogram (astropy), summed over the bands. Exact, about ten times slower
    than ``fft_periodogram``."""
    from astropy.timeseries import LombScargle

    step = 1.0 / (oversample * max(lc.span, 1e-6))
    freq = np.arange(1.0 / p_max, 1.0 / p_min, step)
    if len(freq) < 3:
        return []
    power = np.zeros(len(freq))
    for t, y, e in lc.bands().values():
        if len(t) >= 5:
            power += len(t) * LombScargle(t, y, e).power(freq, assume_regular_frequency=True)
    return _peaks(freq, power, top, p_max)
