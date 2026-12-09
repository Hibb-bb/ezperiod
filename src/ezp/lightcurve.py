"""One light curve, checked and split by band. Every method takes this, not raw arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LightCurve:
    """Times in days, brightness in magnitudes, errors in magnitudes, one band label per point."""

    time: np.ndarray
    mag: np.ndarray
    err: np.ndarray
    band: np.ndarray  # strings; "" when the light curve has one band

    @classmethod
    def from_arrays(cls, time, mag, err=None, band=None) -> "LightCurve":
        t = np.asarray(time, dtype=np.float64)
        y = np.asarray(mag, dtype=np.float64)
        if t.ndim != 1 or t.shape != y.shape:
            raise ValueError(f"time and mag must be 1-D and of the same length, got {t.shape} and {y.shape}")
        e = np.full(len(t), 1.0) if err is None else np.asarray(err, dtype=np.float64)
        b = np.full(len(t), "", dtype=object) if band is None else np.asarray(band, dtype=object).astype(str)
        if e.shape != t.shape or b.shape != t.shape:
            raise ValueError("err and band must have the length of time")
        ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0)
        order = np.argsort(t[ok], kind="stable")
        return cls(t[ok][order], y[ok][order], e[ok][order], b[ok][order].astype(str))

    def __len__(self) -> int:
        return len(self.time)

    @property
    def span(self) -> float:
        return float(self.time[-1] - self.time[0]) if len(self) else 0.0

    def bands(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """``{band: (time, mag, err)}``."""
        return {str(b): (self.time[self.band == b], self.mag[self.band == b], self.err[self.band == b]) for b in np.unique(self.band)}
