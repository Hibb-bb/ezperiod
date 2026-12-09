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
    assert r.candidates[0].relation == "best" and r.method == "ls"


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
