import numpy as np
import pytest

from measurement.spc import western_electric, xbar_r


def test_xbar_r_limits_and_capability():
    rng = np.random.default_rng(0)
    vals = list(10 + rng.normal(0, 0.02, 200))
    r = xbar_r(vals, 5, lsl=9.9, usl=10.1)
    assert len(r.xbar) == 40
    assert r.sigma == pytest.approx(0.02, rel=0.2)
    assert r.cp == pytest.approx(0.2 / (6 * r.sigma)) and r.cp > 1.3
    assert r.lcl_x < r.center < r.ucl_x
    assert "Cpk" in r.summary_tr()
    assert xbar_r([1.0, 2.0, 3.0], 5) is None
    with pytest.raises(ValueError):
        xbar_r(vals, 1)


def test_western_electric_rules():
    pts = [0.0] * 3 + [5.0] + [0.1] * 9 + [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    v = dict((r, i) for i, r in western_electric(pts, 0.05, 1.0, -1.0))
    assert v["3σ dışı"] == 3
    assert "9 nokta aynı tarafta" in v
    assert v["6 nokta sürekli artan"] == len(pts) - 1


def test_shift_is_flagged():
    rng = np.random.default_rng(1)
    vals = list(10 + rng.normal(0, 0.01, 100)) + list(10.05 + rng.normal(0, 0.01, 50))
    r = xbar_r(vals, 5)
    assert any(k == "3σ dışı" for _, k in r.violations)
