"""The learned candidates: placeholder.

The plan, as four steps that each get their own function so a new model only replaces ``encode``:

1. ``cut(lc, windows)``      the light curve as windows of the chosen lengths (days), at most N points each
2. ``encode(windows)``       one pass of the encoder: a score for every period bin, per window
3. ``combine(scores)``       one score curve per star from its windows
4. ``peaks(curve, top)``     the candidate periods

Weights are downloaded on first use and cached; the result records their version.
Nothing here works yet: the model of the research repo (romae-lc) is not final.
"""

from __future__ import annotations

from ezp.lightcurve import LightCurve

WEIGHTS_VERSION = None  # set when the first weights are released


def model_candidates_many(lcs: list[LightCurve], p_min: float, p_maxs: list[float], top: int = 5, windows=(250.0,),
                          device: str = "cpu", **_) -> list[list[float]]:  # fmt: skip
    """The candidates of many light curves at once: this is where the windows of all the stars of a call
    will go through the encoder in shared passes."""
    raise NotImplementedError('method="model" is not available yet: no released weights. Use method="fft" or "ls".')
