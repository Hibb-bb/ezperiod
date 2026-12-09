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
# with LSDB:  catalog.map_partitions(ezp.find_periods_nested, column="lc")
```

## How it works

1. **Candidates.** A method proposes a few periods. `method="ls"` is a multi-band Lomb-Scargle
   (works today). `method="model"` is the learned encoder (placeholder).
2. **Fine search.** Every candidate is searched again on the light curve itself with a Fourier fit per
   band. This gives the last digits and a score between 0 and 1.
3. **Choice.** The best score wins. A period at 1/2 or 1/3 of it wins instead if it fits almost as well.

## Install

```
pip install -e .            # numpy and astropy only
pip install -e ".[model]"   # with torch, for the learned candidates
```

## Licence

MIT. Developed within the NSF-Simons SkAI Institute.
