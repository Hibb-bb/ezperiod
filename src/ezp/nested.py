"""Tables with one light curve per cell (nested-pandas, and so LSDB)."""

from __future__ import annotations

from ezp.api import find_period


def find_periods_nested(table, column: str = "lc", time: str = "mjd", mag: str = "mag", err: str | None = "magerr",
                        band: str | None = "band", **kwargs):  # fmt: skip
    """One row of results per row of ``table``, on the same index.

    ``table``: a nested-pandas NestedFrame (or one partition of an LSDB catalogue), where ``table[column]``
    holds the light curves and ``time``, ``mag``, ``err``, ``band`` name the fields inside it.
    With LSDB:  ``catalog.map_partitions(find_periods_nested, column="lc")``.
    Other keywords go to ``find_period``.
    """
    import pandas as pd

    rows = []
    for cell in table[column]:
        lc = cell if isinstance(cell, pd.DataFrame) else pd.DataFrame(cell)
        r = find_period(lc[time].to_numpy(), lc[mag].to_numpy(), lc[err].to_numpy() if err else None,
                        lc[band].to_numpy() if band else None, **kwargs)  # fmt: skip
        rows.append(r.to_row())
    cols = ["period", "score", "periodic", "method", "n_points", "period_2", "score_2", "relation_2"]
    return pd.DataFrame(rows, index=table.index, columns=cols)
