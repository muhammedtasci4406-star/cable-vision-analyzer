import pytest

from measurement.two_direction import TwoDirectionMeasurement


def test_two_direction_mean_ovality_uncertainty():
    t = TwoDirectionMeasurement()
    assert t.next_angle == 0 and not t.complete and t.result() is None
    t.add(10.0, "mm", 0.06, "K1")
    assert t.next_angle == 90 and "Sıradaki: 90°" in t.summary_tr()
    t.add(10.2, "mm", 0.08, "K1")
    r = t.result()
    assert r["mean"] == pytest.approx(10.1) and r["difference"] == pytest.approx(0.2)
    assert r["ovality_pct"] == pytest.approx(100 * 0.2 / 10.1)
    assert r["expanded_uncertainty"] == pytest.approx(0.05)
    assert "ovalite %1,98" in t.summary_tr()
    with pytest.raises(ValueError):
        t.add(10.0, "mm", 0.1, "K1")
    t.reset()
    assert t.next_angle == 0


def test_two_direction_rejects_mixed_units_and_scale_change():
    t = TwoDirectionMeasurement()
    with pytest.raises(ValueError):
        t.add(None, "mm")
    t.add(300.0, "px")
    with pytest.raises(ValueError):
        t.add(10.0, "mm")
    t2 = TwoDirectionMeasurement()
    t2.add(10.0, "mm", 0.1, "A")
    with pytest.raises(ValueError, match="Ölçek"):
        t2.add(10.0, "mm", 0.1, "B")
    t3 = TwoDirectionMeasurement()
    t3.add(300.0, "px")
    t3.add(310.0, "px")
    assert t3.result()["expanded_uncertainty"] is None and t3.result()["unit"] == "px"
