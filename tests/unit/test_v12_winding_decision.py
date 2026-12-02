"""Aşama 5.3: yeni sargı sınıfları ve UNKNOWN kararı."""

from __future__ import annotations

import numpy as np
import pytest

from core.status import MeasurementStatus
from core.types import WindingClass
from dataset_tools.tasks import TASKS
from winding.analysis import CLASS_TR
from winding.decision import DecisionPolicy, choose_threshold, decide


def test_enum_backward_compatible_and_extended():
    for v in ("SPIRAL", "PARALLEL_AXIAL", "PARALLEL_RING", "CROSS_WOUND", "BRAIDED", "UNKNOWN"):
        assert WindingClass(v).value == v
    for v in ("TWISTED_PAIR", "CONCENTRIC", "FOIL_SHIELD"):
        assert WindingClass(v) in CLASS_TR
    # Görev sözlüğündeki her sargı sınıfı (PLAIN hariç) enum'da var
    for c in TASKS["winding_cls"].classes:
        if c != "PLAIN":
            WindingClass(c)


def test_confident_prediction_is_low_confidence_until_validated():
    r = decide({"BRAIDED": 0.86, "CROSS_WOUND": 0.08, "SPIRAL": 0.06})
    assert r.label is WindingClass.BRAIDED and r.status is MeasurementStatus.LOW_CONFIDENCE
    rv = decide({"BRAIDED": 0.86, "CROSS_WOUND": 0.08}, DecisionPolicy(model_validated=True))
    assert rv.label is WindingClass.BRAIDED and rv.status is MeasurementStatus.OK


@pytest.mark.parametrize("scores, why", [
    ({"SPIRAL": 0.45, "BRAIDED": 0.30, "PLAIN": 0.25}, "eşik"),
    ({"BRAIDED": 0.62, "CROSS_WOUND": 0.55}, "fark"),
    ([("TOTALLY_NEW", 0.9), ("SPIRAL", 0.1)], "sözlükte yok"),
])
def test_unknown_not_forced(scores, why):
    r = decide(scores, DecisionPolicy(model_validated=True))
    assert r.label is WindingClass.UNKNOWN and r.status is MeasurementStatus.LOW_CONFIDENCE
    assert any(why in n for n in r.notes)


def test_plain_is_not_a_winding_class():
    r = decide({"PLAIN": 0.9, "SPIRAL": 0.05})
    assert r.label is None and r.status is MeasurementStatus.NOT_VISIBLE
    assert decide({}).status is MeasurementStatus.NOT_ATTEMPTED
    with pytest.raises(ValueError):
        DecisionPolicy(threshold=1.5)


def test_choose_threshold():
    s = np.array([0.95, 0.9, 0.85, 0.7, 0.6, 0.55, 0.5, 0.4])
    c = np.array([1, 1, 1, 1, 0, 1, 0, 0], bool)
    r = choose_threshold(s, c, max_error=0.0)
    assert r["threshold"] == pytest.approx(0.61, abs=0.011) and r["coverage"] == pytest.approx(0.5)
    assert choose_threshold(np.array([0.9]), np.array([False]), max_error=0.0)["threshold"] is None
