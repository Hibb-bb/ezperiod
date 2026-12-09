# Design and state

## What is real and what is a placeholder (2026-12-09)

| Part | File | State |
|---|---|---|
| Input checks, bands | `lightcurve.py` | Works |
| Result object, table row, fold plot | `result.py` | Works. `confidence` raises: not calibrated yet |
| Fine search (Fourier fit per band) | `refine.py` | Works, numpy only |
| Classical candidates (multi-band Lomb-Scargle) | `classical.py` | Works |
| Main functions | `api.py` | Work with `method="ls"` |
| Tables with a light curve per cell | `nested.py` | Works on a pandas table; not yet run with nested-pandas or LSDB |
| Learned candidates | `model.py` | Placeholder, raises |
| Speed presets | `presets.py` | The numbers are placeholders |

## Rules

1. Inference only. No training code.
2. Required: numpy and astropy. torch, pandas and matplotlib are optional.
3. Every stage can be called alone (`fine_search` on a period the user already has).
4. One interface for a candidate method: light curve in, periods out. A new model replaces `model.py` only.
5. Every result records the method, the preset and the weights version.

## Open, before a first release

- Wire the encoder (cut, encode, combine, peaks) and release weights.
- A tested rule for "not periodic". `min_score = 0.2` is a guess.
- A calibrated confidence.
- Batch the windows of many stars into shared encoder passes; one GPU per Dask worker with LSDB.
- Speed: the fine search takes about 3 s per star in the tests. It needs fewer trials or a faster fit.


## A finding from building this

With the same number of Fourier terms, a star with two narrow, unlike dips fits better at half its period
(score 0.90 against 0.89 with 4 terms; 0.98 with 8 terms at the full period). `api.find_period` asks the
double again with twice the terms. The research repo's `period/fine.py` does not do this.
