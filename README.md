# ezp

ez period: easy period finding.

Find the period of a variable star from its light curve. The light curve may be irregular and may have
several bands.

**State: a layout with a working classical path.** The learned model is not wired in yet. See
`docs/DESIGN.md` for what is real and what is a placeholder.

```python
import ezp

result = ezp.find_period(time, mag, err, band)   # band: names like "g", or None for one band
result.period        # best period, days
result.candidates    # ranked: period, score, relation to the best (half, double, ...)
result.periodic      # False when no candidate fits the light curve well enough
```

Many stars at once, from a table with one light curve per cell (nested-pandas, LSDB):

```python
periods = ezp.find_periods_nested(table, column="lc")

# with LSDB, over a whole catalogue in parallel:
periods = catalog.map_partitions(
    ezp.find_periods_nested, column="lc", keep=["id"], meta=ezp.result_meta(keep={"id": "int64"})
).compute()
```

## How it works

1. **Candidates.** A method proposes a few periods. `method="fft"` (the default) is a periodogram from
   one FFT per star. `method="ls"` is an exact multi-band Lomb-Scargle, about 20 times slower.
   `method="model"` is the learned encoder (placeholder).
2. **Fine search.** Every candidate is searched again on the light curve itself with a Fourier fit per
   band. This gives the last digits and a score between 0 and 1.
3. **Choice.** The best score wins. A period at 1/2 or 1/3 of it wins instead if it fits almost as well.

## Speed

On one CPU core, `method="fft"`, made-up stars with 100 to 1500 points in two bands over 800 to 2200
days, periods from 0.05 to 200 days:

| preset | time per star | period right to 1 % |
|---|---|---|
| fast | 10 ms | 0.99 |
| balanced | 18 ms | 0.98 |
| best | 24 ms | 0.98 |

Many stars: `ezp.find_periods(stars, n_jobs=16)` runs chunks of stars in 16 processes (1.4 ms per star
on 16 cores). A star that fails does not stop the others: its result has `periodic = False` and the
reason in `notes["reason"]`.

## Install

```
pip install -e .            # numpy and astropy only
pip install -e ".[model]"   # with torch, for the learned candidates
```

## Licence

MIT. Developed within the NSF-Simons SkAI Institute.
