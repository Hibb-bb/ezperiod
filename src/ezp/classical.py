"""Classical candidate methods. Each takes a LightCurve and returns periods, best first."""

from __future__ import annotations

import numpy as np

from ezp.lightcurve import LightCurve


def lomb_scargle(lc: LightCurve, p_min: float, p_max: float, top: int = 5, oversample: int = 5, min_sep: float = 0.01) -> list[float]:
    """Peaks of a Lomb-Scargle periodogram, summed over the bands. Every peak also proposes its double:
    for a star with two alike dips per cycle the strongest peak is at half the true period."""
    from astropy.timeseries import LombScargle

    step = 1.0 / (oversample * max(lc.span, 1e-6))
    freq = np.arange(1.0 / p_max, 1.0 / p_min, step)
    if len(freq) < 3:
        return []
    power = np.zeros(len(freq))
    for t, y, e in lc.bands().values():
        if len(t) >= 5:
            power += len(t) * LombScargle(t, y, e).power(freq)
    peaks = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    out: list[float] = []
    for i in peaks[np.argsort(power[peaks])[::-1]]:
        p = 1.0 / freq[i]
        if all(abs(p / q - 1) > min_sep for q in out):
            out.append(float(p))
        if len(out) == top:
            break
    doubles = [2 * p for p in out if 2 * p <= p_max and all(abs(2 * p / q - 1) > min_sep for q in out)]
    return out + doubles
