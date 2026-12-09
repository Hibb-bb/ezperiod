"""The two functions most users need."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

from ezp import classical
from ezp.lightcurve import LightCurve
from ezp.model import WEIGHTS_VERSION, model_candidates_many
from ezp.presets import PRESETS
from ezp.refine import fine_search, relation
from ezp.result import Candidate, PeriodResult


def _each(fn: Callable) -> Callable:
    """A method that takes one light curve, as one that takes many."""
    return lambda lcs, p_min, p_maxs, top, **_: [fn(lc, p_min, p_max, top) for lc, p_max in zip(lcs, p_maxs)]


# name -> (candidates of MANY light curves, how well a candidate is placed in frequency or None).
# A method gets all light curves of a call at once, so a model can put the windows of many stars into
# shared passes. ``placed`` None: the fine search looks within 1 % of the candidate.
METHODS: dict[str, tuple[Callable, Callable | None]] = {
    "fft": (_each(classical.fft_periodogram), classical.placed),
    "ls": (_each(classical.lomb_scargle), classical.placed),
    "model": (model_candidates_many, None),
}


PER_STAR = {"fft", "ls"}  # methods without a shared pass over many stars


def _whole_chunk(job) -> list[PeriodResult]:
    items, seeds, kw = job
    return find_periods(items, seeds=seeds, **kw)


def _p_max(lc: LightCurve, p_max: float | None) -> float:
    return min(lc.span / 2, 500.0) if p_max is None else p_max


def _empty(lc, method, notes, reason) -> PeriodResult:
    return PeriodResult(None, 0.0, False, [], method, len(lc) if lc is not None else 0, notes | dict(reason=reason))


def _choose(lc: LightCurve, proposed: list[tuple[float, str, float | None]], cfg: dict, method: str, notes: dict,
            min_score: float, margin: float) -> PeriodResult:  # fmt: skip
    """The fine search of every proposed period (period, source, how well it is placed) and the choice."""
    found: list[tuple[float, float, float, str]] = []  # period, score, seed, source
    for seed, source, half in proposed:
        p, s = fine_search(lc, seed, oversample=cfg["oversample"], harmonics=cfg["harmonics"], half_width=half)
        if all(abs(p / q[0] - 1) > 0.003 for q in found):
            found.append((p, s, seed, source))
    if not found:
        return _empty(lc, method, notes, "no candidate")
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
            p, s = fine_search(lc, q[0], oversample=cfg["oversample"], harmonics=times * cfg["harmonics"], half_width=0.5 / lc.span)
            if s > best[1] + margin:
                best = (p, s, q[2], q[3])
                found = [best if x is q else x for x in found]
                break
    ranked = [best] + [q for q in found if q is not best]
    cands = [Candidate(p, s, seed, source, relation(p, best[0])) for p, s, seed, source in ranked]
    periodic = best[1] >= min_score
    return PeriodResult(best[0] if periodic else None, best[1], periodic, cands, method, len(lc), notes)


def _refine_chunk(job) -> list[PeriodResult]:
    """One chunk of stars in a worker process. A star that fails gives a result with the reason."""
    out = []
    for lc, proposed, args in job:
        try:
            out.append(_choose(lc, proposed, *args))
        except Exception as e:  # noqa: BLE001
            out.append(_empty(lc, args[1], args[2], f"error: {type(e).__name__}: {e}"))
    return out


def find_periods(lightcurves: Iterable, *, method: str = "fft", preset: str = "balanced", p_min: float = 0.02,
                 p_max: float | None = None, min_points: int = 20, min_score: float = 0.2, margin: float = 0.02,
                 seeds: Iterable[Iterable[float]] | None = None, device: str = "cpu", n_jobs: int = 1,
                 chunk: int = 64) -> list[PeriodResult]:  # fmt: skip
    """The period of many light curves: one result per light curve, in the same order.

    lightcurves: each a LightCurve or a tuple (time, mag[, err[, band]]).
    method: "fft" (one FFT per star; fast), "ls" (Lomb-Scargle; exact, slower) or "model" (not available yet).
    preset: "fast", "balanced" or "best".
    p_min, p_max: the range searched, in days. p_max defaults to half the length of the light curve, at most 500.
    min_score: below this score of the best candidate the star is reported as not periodic. Not tuned yet.
    margin: a candidate at 1/2 or 1/3 of the best period is chosen instead if its score is within this of the best.
    seeds: for every light curve, extra periods to try (for example a catalogue period).
    n_jobs: processes for the fine search. 1 = in this process. Under Dask or LSDB keep 1: they run the
        pieces in parallel themselves.
    A light curve that cannot be read, or that fails, gives a result with ``periodic = False`` and the reason in
    ``notes["reason"]``. One bad star does not stop the others.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {preset!r}")
    items = list(lightcurves)
    extra = [()] * len(items) if seeds is None else [tuple(s) for s in seeds]
    if len(extra) != len(items):
        raise ValueError("seeds must have one entry per light curve")
    if n_jobs > 1 and method in PER_STAR and len(items) > chunk:
        # a method that works star by star: whole chunks go to the workers, candidates and fine search both
        kw = dict(method=method, preset=preset, p_min=p_min, p_max=p_max, min_points=min_points, min_score=min_score,
                  margin=margin, device=device, n_jobs=1, chunk=chunk)  # fmt: skip
        parts = [(items[a : a + chunk], extra[a : a + chunk], kw) for a in range(0, len(items), chunk)]
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            return [r for part in pool.map(_whole_chunk, parts) for r in part]
    cfg = PRESETS[preset]
    propose, placed = METHODS[method]
    notes = dict(preset=preset, weights=WEIGHTS_VERSION if method == "model" else None)
    args = (cfg, method, notes, min_score, margin)

    results: list[PeriodResult | None] = [None] * len(items)
    lcs: list[LightCurve | None] = [None] * len(items)
    for i, x in enumerate(items):
        try:
            lcs[i] = x if isinstance(x, LightCurve) else LightCurve.from_arrays(*x)
        except Exception as e:  # noqa: BLE001
            results[i] = _empty(None, method, notes, f"error: {type(e).__name__}: {e}")
            continue
        if len(lcs[i]) < min_points or lcs[i].span <= 0:
            results[i] = _empty(lcs[i], method, notes, "too few points")
    todo = [i for i in range(len(items)) if results[i] is None]

    # stage 1: candidates, all stars of the call together
    cands = propose([lcs[i] for i in todo], p_min, [_p_max(lcs[i], p_max) for i in todo], cfg["top"],
                    windows=cfg["windows"], device=device)  # fmt: skip
    jobs = []
    for i, periods in zip(todo, cands):
        half = placed(lcs[i]) if placed else None
        proposed = [(float(p), method, half) for p in periods] + [(float(p), "seed", None) for p in extra[i]]
        jobs.append((lcs[i], proposed, args))

    # stage 2: the fine search, star by star, in this process or in several
    chunks = [jobs[a : a + chunk] for a in range(0, len(jobs), chunk)]
    if n_jobs > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            done = [r for part in pool.map(_refine_chunk, chunks) for r in part]
    else:
        done = [r for part in chunks for r in _refine_chunk(part)]
    for i, r in zip(todo, done):
        results[i] = r
    return results  # type: ignore[return-value]


def find_period(time, mag=None, err=None, band=None, *, seeds: Iterable[float] = (), **kwargs) -> PeriodResult:
    """The period of one light curve.

    time, mag, err: days, magnitudes, magnitudes. band: one label per point, or None for one band.
    ``time`` may also be a LightCurve. The keywords are those of ``find_periods``; ``seeds`` are extra periods
    to try for this star. Bad input raises here (``find_periods`` reports it in the result instead).
    """
    lc = time if isinstance(time, LightCurve) else LightCurve.from_arrays(time, mag, err, band)
    return find_periods([lc], seeds=[tuple(seeds)], **kwargs)[0]
