"""The two functions most users need."""

from __future__ import annotations

from typing import Callable, Iterable

from ezp.classical import lomb_scargle
from ezp.lightcurve import LightCurve
from ezp.model import WEIGHTS_VERSION, model_candidates
from ezp.presets import PRESETS
from ezp.refine import fine_search, relation
from ezp.result import Candidate, PeriodResult

# name -> function(lc, p_min, p_max, top, **preset) -> periods, best first
METHODS: dict[str, Callable] = {
    "ls": lambda lc, p_min, p_max, top, **_: lomb_scargle(lc, p_min, p_max, top),
    "model": lambda lc, p_min, p_max, top, windows=(250.0,), device="cpu", **_: model_candidates(lc, p_min, p_max, top, windows, device),
}


def find_period(time, mag, err=None, band=None, *, method: str = "ls", preset: str = "balanced", p_min: float = 0.02,
                p_max: float | None = None, min_points: int = 20, min_score: float = 0.2, margin: float = 0.02,
                seeds: Iterable[float] = (), device: str = "cpu") -> PeriodResult:  # fmt: skip
    """The period of one light curve.

    time, mag, err: days, magnitudes, magnitudes. band: one label per point, or None for one band.
    method: "ls" (multi-band Lomb-Scargle) or "model" (the learned encoder; not available yet).
    preset: "fast", "balanced" or "best".
    p_min, p_max: the range searched, in days. p_max defaults to half the length of the light curve, at most 500.
    min_score: below this score of the best candidate the star is reported as not periodic. Not tuned yet.
    margin: a candidate at 1/2 or 1/3 of the best period is chosen instead if its score is within this of the best.
    seeds: extra periods to try, for example a catalogue period.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {preset!r}")
    cfg = PRESETS[preset]
    lc = time if isinstance(time, LightCurve) else LightCurve.from_arrays(time, mag, err, band)
    notes = dict(preset=preset, weights=WEIGHTS_VERSION if method == "model" else None)
    if len(lc) < min_points or lc.span <= 0:
        return PeriodResult(None, 0.0, False, [], method, len(lc), notes | dict(reason="too few points"))
    p_max = min(lc.span / 2, 500.0) if p_max is None else p_max
    proposed = [(float(p), method) for p in METHODS[method](lc, p_min, p_max, cfg["top"], windows=cfg["windows"], device=device)]
    proposed += [(float(p), "seed") for p in seeds]
    found: list[tuple[float, float, float, str]] = []  # period, score, seed, source
    for seed, source in proposed:
        p, s = fine_search(lc, seed, oversample=cfg["oversample"], harmonics=cfg["harmonics"])
        if all(abs(p / q[0] - 1) > 0.003 for q in found):
            found.append((p, s, seed, source))
    if not found:
        return PeriodResult(None, 0.0, False, [], method, len(lc), notes | dict(reason="no candidate"))
    found.sort(key=lambda q: -q[1])
    best = found[0]
    for q in sorted(found, key=lambda q: q[0]):  # shortest first: a multiple of the true period fits as well as it
        if relation(q[0], best[0]) in ("half", "third") and q[1] >= best[1] - margin:
            best = q
            break
    # A fit with H terms at P / 2 reaches the same fine detail as one with 2 H terms at P. So with H terms at
    # both, a star with two narrow, unlike dips fits better at half its period. Ask the longer one again with
    # as many terms as make the two fits equally fine, and take it if it is then clearly better.
    for q in sorted(found, key=lambda q: q[0]):
        times = {"double": 2, "triple": 3}.get(relation(q[0], best[0]))
        if times and len(lc) >= 8 * times * cfg["harmonics"]:
            p, s = fine_search(lc, q[0], oversample=cfg["oversample"], harmonics=times * cfg["harmonics"])
            if s > best[1] + margin:
                best = (p, s, q[2], q[3])
                found = [best if x is q else x for x in found]
                break
    ranked = [best] + [q for q in found if q is not best]
    cands = [Candidate(p, s, seed, source, relation(p, best[0])) for p, s, seed, source in ranked]
    periodic = best[1] >= min_score
    return PeriodResult(best[0] if periodic else None, best[1], periodic, cands, method, len(lc), notes)


def find_periods(lightcurves: Iterable, **kwargs) -> list[PeriodResult]:
    """``find_period`` for many light curves. Each item: a LightCurve or a tuple (time, mag[, err[, band]]).

    One star at a time for now. With method="model" this is where the windows of many stars will share
    encoder passes.
    """
    return [find_period(x, None, **kwargs) if isinstance(x, LightCurve) else find_period(*x, **kwargs) for x in lightcurves]
