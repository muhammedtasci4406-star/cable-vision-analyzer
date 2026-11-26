import math
from datetime import datetime

import pytest

from core.status import STATUS_MESSAGES_TR, MeasurementStatus
from core.types import (
    AnalysisResult,
    ClassificationResult,
    MeasuredValue,
    ScoreType,
    WindingClass,
)


def test_all_status_codes_from_spec_exist_with_turkish_message():
    expected = {
        "OK", "LOW_CONFIDENCE", "INVALID", "NOT_CALIBRATED", "CALIBRATION_MISMATCH",
        "NOT_VISIBLE", "NOT_APPLICABLE", "QUALITY_FAILED", "CABLE_NOT_FOUND",
        "MODEL_UNAVAILABLE", "NOT_ATTEMPTED",
    }
    assert {s.value for s in MeasurementStatus} == expected
    assert set(STATUS_MESSAGES_TR) == set(MeasurementStatus)
    assert all(m.strip() for m in STATUS_MESSAGES_TR.values())


def test_only_ok_and_low_confidence_carry_values():
    assert {s for s in MeasurementStatus if s.has_value} == {
        MeasurementStatus.OK, MeasurementStatus.LOW_CONFIDENCE}


def test_measured_value_px_without_calibration_is_allowed():
    v = MeasuredValue(412.3, "px", MeasurementStatus.OK, "subpixel_edge", n_samples=50)
    assert v.value == 412.3


def test_mm_value_requires_calibration_id():
    with pytest.raises(ValueError, match="Kalibrasyon"):
        MeasuredValue(5.1, "mm", MeasurementStatus.OK, "subpixel_edge")
    v = MeasuredValue(5.1, "mm", MeasurementStatus.OK, "subpixel_edge", calibration_id="CAL-1")
    assert v.calibration_id == "CAL-1"


@pytest.mark.parametrize("status", [s for s in MeasurementStatus if not s.has_value])
def test_unmeasured_value_can_never_be_zero(status):
    with pytest.raises(ValueError):
        MeasuredValue(0.0, "mm", status, "x", calibration_id="CAL-1")
    v = MeasuredValue.not_measured(status, "ellipse_fit")
    assert v.value is None and v.status is status and v.notes


@pytest.mark.parametrize("bad", [None, math.nan, math.inf])
def test_ok_requires_finite_value(bad):
    with pytest.raises(ValueError):
        MeasuredValue(bad, "px", MeasurementStatus.OK, "x")


def test_expanded_uncertainty_consistency():
    MeasuredValue(1.0, "px", MeasurementStatus.OK, "x",
                  std_uncertainty=0.1, expanded_uncertainty=0.2, coverage_factor=2.0)
    with pytest.raises(ValueError, match="U = k"):
        MeasuredValue(1.0, "px", MeasurementStatus.OK, "x",
                      std_uncertainty=0.1, expanded_uncertainty=0.3, coverage_factor=2.0)
    with pytest.raises(ValueError, match="kapsam"):
        MeasuredValue(1.0, "px", MeasurementStatus.OK, "x", expanded_uncertainty=0.3)
    with pytest.raises(ValueError):
        MeasuredValue(1.0, "px", MeasurementStatus.OK, "x", std_uncertainty=-0.1)


def test_unknown_unit_rejected():
    with pytest.raises(ValueError):
        MeasuredValue(1.0, "inch", MeasurementStatus.OK, "x")


def test_classification_rules():
    # doğrulanmamış yöntem kesin (OK) etiket veremez
    with pytest.raises(ValueError, match="Doğrulanmamış"):
        ClassificationResult(WindingClass.BRAIDED, MeasurementStatus.OK, "rules",
                             score=0.8, score_type=ScoreType.RULE_SCORE)
    c = ClassificationResult(WindingClass.BRAIDED, MeasurementStatus.LOW_CONFIDENCE, "rules",
                             score=0.8, score_type=ScoreType.RULE_SCORE)
    assert c.score_type is ScoreType.RULE_SCORE
    with pytest.raises(ValueError, match="Skor"):
        ClassificationResult(WindingClass.SPIRAL, MeasurementStatus.LOW_CONFIDENCE, "rules", score=0.5)
    none = ClassificationResult(None, MeasurementStatus.MODEL_UNAVAILABLE, "none")
    assert none.label is None
    with pytest.raises(ValueError):
        ClassificationResult(WindingClass.SPIRAL, MeasurementStatus.MODEL_UNAVAILABLE, "none")


def test_parallel_subtypes_are_separate_labels():
    assert WindingClass.PARALLEL_AXIAL is not WindingClass.PARALLEL_RING


def test_analysis_result_is_immutable():
    r = AnalysisResult("A1", datetime.now(), None, None, None,
                       MeasurementStatus.NOT_ATTEMPTED, "0.1.0")
    with pytest.raises(Exception):
        r.analysis_id = "B"  # type: ignore[misc]
