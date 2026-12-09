"""Tables with one light curve per cell (nested-pandas, and so LSDB)."""

from __future__ import annotations

from ezp.api import find_periods


RESULT_COLUMNS = dict(period="float64", score="float64", periodic="bool", method="object", n_points="int64",
                      period_2="float64", score_2="float64", relation_2="object", reason="object")  # fmt: skip


def result_meta(keep=()):
    """An empty table with the columns ``find_periods_nested`` returns. Dask and LSDB ask for it:
    ``catalog.map_partitions(find_periods_nested, meta=result_meta())``. ``keep``: ``{column: dtype}`` of the
    columns kept from the input (see ``find_periods_nested``)."""
    import pandas as pd

    cols = dict(keep) | RESULT_COLUMNS if isinstance(keep, dict) else RESULT_COLUMNS
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in cols.items()})


def find_periods_nested(table, column: str = "lc", time: str = "mjd", mag: str = "mag", err: str | None = "magerr",
                        band: str | None = "band", keep=(), **kwargs):  # fmt: skip
    """One row of results per row of ``table``, on the same index.

    ``table``: a nested-pandas NestedFrame (or one partition of an LSDB catalogue), where ``table[column]``
    holds the light curves and ``time``, ``mag``, ``err``, ``band`` name the fields inside it.
    With LSDB:  ``catalog.map_partitions(find_periods_nested, column="lc")``.
    ``keep``: columns of ``table`` to copy into the result, for example the star's id (LSDB replaces the
    index by a sky index, so an id that is a column would be lost otherwise).
    Other keywords go to ``find_periods``.
    """
    import pandas as pd

    def arrays(cell):
        lc = cell if isinstance(cell, pd.DataFrame) else pd.DataFrame(cell)
        return (lc[time].to_numpy(), lc[mag].to_numpy(), lc[err].to_numpy() if err else None, lc[band].to_numpy() if band else None)

    rows = [r.to_row() for r in find_periods([arrays(c) for c in table[column]], **kwargs)]
    out = pd.DataFrame(rows, index=table.index, columns=list(RESULT_COLUMNS)).astype(RESULT_COLUMNS)
    for c in reversed(list(keep)):
        out.insert(0, c, table[c].to_numpy())
    return out
