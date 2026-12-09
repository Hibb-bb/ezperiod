import numpy as np
import pytest

import ezp
from ezp.refine import fine_search, relation


def star(period, n=300, span=900.0, shape="sine", noise=0.02, seed=0, bands=("g", "r")):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, span, n))
    ph = (t / period) % 1.0
    if shape == "sine":
        y = 0.3 * np.sin(2 * np.pi * ph)
    else:  # two dips per cycle, the second shallower
        y = 0.5 * np.exp(-0.5 * ((ph - 0.25) / 0.04) ** 2) + 0.3 * np.exp(-0.5 * ((ph - 0.75) / 0.04) ** 2)
    band = rng.choice(bands, n)
    y = y + np.where(band == bands[0], 0.0, 0.4) + rng.normal(0, noise, n)
    return t, y, np.full(n, noise), band


@pytest.mark.parametrize("period", [0.31, 2.7, 41.0])
def test_sine(period):
    r = ezp.find_period(*star(period))
    assert r.periodic and abs(r.period / period - 1) < 1e-3 and r.score > 0.9
    assert r.candidates[0].relation == "best" and r.method == "fft"


def test_two_dips_gets_the_full_period():
    # narrow dips: with the same number of Fourier terms the half period fits better (0.90 against 0.89)
    r = ezp.find_period(*star(1.37, n=600, shape="dips"))
    assert abs(r.period / 1.37 - 1) < 1e-3
    assert "half" in {c.relation for c in r.candidates}


def test_noise_is_not_periodic():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 900, 300))
    r = ezp.find_period(t, rng.normal(0, 0.02, 300), np.full(300, 0.02))
    assert not r.periodic and r.period is None and r.score < 0.2


def test_too_few_points():
    r = ezp.find_period([1.0, 2.0, 3.0], [1.0, 1.1, 1.0])
    assert not r.periodic and r.notes["reason"] == "too few points"


def test_fine_search_and_relation():
    lc = ezp.LightCurve.from_arrays(*star(5.0))
    p, s = fine_search(lc, 5.03)
    assert abs(p / 5.0 - 1) < 1e-3 and s > 0.9
    assert [relation(x, 2.0) for x in (2.0, 1.0, 4.0, 6.0, 2.5)] == ["best", "half", "double", "triple", "other"]


def test_seed_from_a_catalogue():
    r = ezp.find_period(*star(2.7), seeds=[2.71])
    assert any(c.source == "seed" for c in r.candidates) or abs(r.period / 2.7 - 1) < 1e-3


def test_model_and_confidence_are_not_built():
    with pytest.raises(NotImplementedError):
        ezp.find_period(*star(2.7), method="model")
    with pytest.raises(NotImplementedError):
        ezp.find_period(*star(2.7)).confidence


def test_many_and_table():
    pd = pytest.importorskip("pandas")
    stars = [star(p, seed=i) for i, p in enumerate((0.5, 3.0))]
    rs = ezp.find_periods(stars)
    assert [abs(r.period / p - 1) < 1e-3 for r, p in zip(rs, (0.5, 3.0))] == [True, True]
    cells = [pd.DataFrame(dict(mjd=t, mag=y, magerr=e, band=b)) for t, y, e, b in stars]
    table = pd.DataFrame(dict(lc=cells), index=[11, 22])
    out = ezp.find_periods_nested(table)
    assert list(out.index) == [11, 22] and np.allclose(out.period, [0.5, 3.0], rtol=1e-3)


def test_table_keeps_columns_and_meta():
    pd = pytest.importorskip("pandas")
    t, y, e, b = star(3.0)
    table = pd.DataFrame(dict(star_id=[7], lc=[pd.DataFrame(dict(mjd=t, mag=y, magerr=e, band=b))]))
    out = ezp.find_periods_nested(table, keep=["star_id"])
    meta = ezp.result_meta(keep={"star_id": "int64"})
    assert list(out.columns) == list(meta.columns) and out.star_id.iloc[0] == 7
    assert dict(out.dtypes.astype(str)) == dict(meta.dtypes.astype(str))


def test_with_nested_pandas_and_lsdb():
    """The real packages, when they are installed (pip install nested-pandas lsdb)."""
    pd = pytest.importorskip("pandas")
    npd = pytest.importorskip("nested_pandas")
    lsdb = pytest.importorskip("lsdb")
    periods = [0.5, 3.0]
    obj = pd.DataFrame(dict(id=[10, 11], ra=[10.0, 200.0], dec=[5.0, -30.0])).set_index("id")
    src = pd.concat([pd.DataFrame(dict(id=i, mjd=t, mag=y, magerr=e, band=b)) for i, (t, y, e, b) in zip(obj.index, map(star, periods))]).set_index("id")
    nf = npd.NestedFrame(obj).add_nested(src, "lc")
    assert np.allclose(ezp.find_periods_nested(nf).period, periods, rtol=1e-3)
    cat = lsdb.from_dataframe(nf.reset_index(), ra_column="ra", dec_column="dec")
    res = cat.map_partitions(ezp.find_periods_nested, keep=["id"], meta=ezp.result_meta(keep={"id": "int64"})).compute()
    assert np.allclose(res.sort_values("id").period, periods, rtol=1e-3) and sorted(res.id) == [10, 11]


@pytest.mark.parametrize("method", ["fft", "ls"])
def test_methods_agree(method):
    for p, shape in ((0.083, "sine"), (0.31, "dips"), (7.7, "sine"), (120.0, "sine")):
        r = ezp.find_period(*star(p, n=500, span=1500.0, shape=shape), method=method)
        assert abs(r.period / p - 1) < 1e-3, (method, p, r.period)


def test_many_in_processes_and_a_bad_star():
    stars = [star(p, seed=i) for i, p in enumerate((0.5, 3.0, 1.2, 9.0))]
    bad = (np.arange(50.0), np.arange(49.0))  # lengths differ
    one = ezp.find_periods(stars + [bad], chunk=2)
    many = ezp.find_periods(stars + [bad], chunk=2, n_jobs=2)
    assert [r.period for r in one] == [r.period for r in many]
    assert not one[-1].periodic and one[-1].notes["reason"].startswith("error: ValueError")
    assert np.allclose([r.period for r in one[:4]], (0.5, 3.0, 1.2, 9.0), rtol=1e-3)
    with pytest.raises(ValueError):
        ezp.find_period(*bad)
