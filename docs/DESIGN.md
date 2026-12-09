# Design and state

## What is real and what is a placeholder (2026-12-09)

| Part | File | State |
|---|---|---|
| Input checks, bands | `lightcurve.py` | Works |
| Result object, table row, fold plot | `result.py` | Works. `confidence` raises: not calibrated yet |
| Fine search (Fourier fit per band) | `refine.py` | Works, numpy only |
| Classical candidates (one-FFT periodogram, Lomb-Scargle) | `classical.py` | Work |
| Main functions, many stars in processes, errors per star | `api.py` | Work with `method="fft"` and `"ls"` |
| Tables with a light curve per cell | `nested.py` | Works. Tested with nested-pandas 0.6.10 and LSDB 0.7.3 (`map_partitions`) |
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
- Speed on real light curves (measured on made-up stars only: 18 ms per star on one core).


## A finding from building this

With the same number of Fourier terms, a star with two narrow, unlike dips fits better at half its period
(score 0.90 against 0.89 with 4 terms; 0.98 with 8 terms at the full period). `api.find_period` asks the
double again with twice the terms. The research repo's `period/fine.py` does not do this.

## Why it is fast (0.0.2)

0.0.1 took 4.3 s per star. Three changes, same accuracy:

1. Candidates from one FFT for all bands (points put on a regular time grid), not a Lomb-Scargle per band.
2. A method says how well it places a candidate (half of 1 / length, in frequency). The fine search looks
   only that far: about 20 trials, not up to 4000. If the best trial is at the edge, the range moves.
3. The fit builds cos and sin of the higher terms from the first, and uses matrix products.
