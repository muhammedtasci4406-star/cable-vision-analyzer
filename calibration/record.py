"""Kalibrasyon kaydı (JSON) ve kamera ayarı eşleşme kontrolü.

Bir kalibrasyon yalnızca alındığı koşullarda geçerlidir: aynı çözünürlük, aynı odak/yakınlaştırma
(otomatik odak kapalı), aynı görünüş (yan / uç kesit) ve aynı çalışma mesafesi. Uyuşmazlıkta ölçüm
``CALIBRATION_MISMATCH`` olur ve mm üretilmez.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from calibration.intrinsics import IntrinsicCalibration
from calibration.scale import PinRegression
from core.status import MeasurementStatus

# Değişirse ölçeği geçersiz kılan kamera özellikleri (OpenCV adlarıyla) ve izin verilen fark
CRITICAL_PROPERTIES: dict[str, float] = {"focus": 0.0, "zoom": 0.0, "autofocus": 0.0}
VIEWS = ("SIDE", "ROUND")


@dataclass
class CalibrationRecord:
    calibration_id: str
    view: str                                        # SIDE (yan görünüş) | ROUND (uç kesit / dairesel)
    camera: dict                                     # camera_id, backend, width, height, properties
    regression: PinRegression
    intrinsics: IntrinsicCalibration | None = None
    distance_mm: float | None = None                 # kamera ↔ ölçüm düzlemi (perspektif artığı için)
    operator: str = ""
    reference_instrument: str = ""                   # ör. "kalibre pim seti, sertifika no …"
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    notes: str = ""

    def age_days(self, now: datetime | None = None) -> float | None:
        """Kaydın yaşı (gün). Tarih okunamazsa None."""
        try:
            t = datetime.fromisoformat(self.created)
        except (TypeError, ValueError):
            return None
        now = now or datetime.now().astimezone()
        if t.tzinfo is None:
            t = t.astimezone()
        return (now - t).total_seconds() / 86400.0

    def __post_init__(self) -> None:
        if self.view not in VIEWS:
            raise ValueError(f"Görünüş {VIEWS} içinden olmalı")

    @staticmethod
    def new_id(view: str) -> str:
        return f"KAL-{view}-{datetime.now():%Y%m%d-%H%M%S}"

    def as_dict(self) -> dict:
        return {"format_version": 1, "calibration_id": self.calibration_id, "view": self.view, "camera": self.camera,
                "regression": self.regression.as_dict(),
                "intrinsics": self.intrinsics.as_dict() if self.intrinsics else None,
                "distance_mm": self.distance_mm, "operator": self.operator,
                "reference_instrument": self.reference_instrument, "created": self.created, "notes": self.notes}

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationRecord":
        return cls(d["calibration_id"], d["view"], d["camera"], PinRegression.from_dict(d["regression"]),
                   IntrinsicCalibration.from_dict(d["intrinsics"]) if d.get("intrinsics") else None,
                   d.get("distance_mm"), d.get("operator", ""), d.get("reference_instrument", ""),
                   d.get("created", ""), d.get("notes", ""))

    def save(self, folder: str | Path) -> Path:
        p = Path(folder) / f"{self.calibration_id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationRecord":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_scale(self):
        """Canlı ölçümün kullandığı ``ScaleCalibration`` (doğrulanmış yöntem: PIN_REGRESSION)."""
        from image_processing.live_diameter import ScaleCalibration, ShapeKind

        return ScaleCalibration(mm_per_px=self.regression.a, calibration_id=self.calibration_id,
                                kind=ShapeKind(self.view), method="PIN_REGRESSION", offset_mm=self.regression.b,
                                regression=self.regression.as_dict(), created=self.created)


def check_match(record: CalibrationRecord, camera: dict, view: str | None = None) -> tuple[MeasurementStatus, list[str]]:
    """Şu anki kamera durumu kayıtla uyumlu mu? Dönüş: (OK | CALIBRATION_MISMATCH, farklar)."""
    diffs = []
    if view is not None and view != record.view:
        diffs.append(f"görünüş {view}, kalibrasyon {record.view} için")
    for key in ("width", "height"):
        if camera.get(key) != record.camera.get(key):
            diffs.append(f"{key}: şimdi {camera.get(key)}, kalibrasyonda {record.camera.get(key)}")
    if record.camera.get("camera_id") and camera.get("camera_id") and camera["camera_id"] != record.camera["camera_id"]:
        diffs.append(f"kamera: şimdi {camera['camera_id']}, kalibrasyonda {record.camera['camera_id']}")
    now_p, cal_p = camera.get("properties") or {}, record.camera.get("properties") or {}
    for prop, tol in CRITICAL_PROPERTIES.items():
        a, b = now_p.get(prop), cal_p.get(prop)
        if a is None or b is None:
            continue
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > tol:
            diffs.append(f"{prop}: şimdi {a}, kalibrasyonda {b}")
    return (MeasurementStatus.CALIBRATION_MISMATCH if diffs else MeasurementStatus.OK), diffs


def camera_dict(props: Any) -> dict:
    """``camera.camera_manager.CameraProperties`` → kayıt ve ``check_match`` için kamera sözlüğü."""
    out: dict[str, Any] = {"camera_id": getattr(props, "camera_id", None),
                           "backend": getattr(props, "backend_name", None),
                           "width": getattr(props, "frame_width", None), "height": getattr(props, "frame_height", None),
                           "properties": {}}
    for key in CRITICAL_PROPERTIES:
        r = props.get(key) if hasattr(props, "get") else None
        v = getattr(r, "value", None) if r is not None else None
        if v is not None and math.isfinite(v):
            out["properties"][key] = float(v)
    return out


def list_records(folder: str | Path) -> list[CalibrationRecord]:
    """Klasördeki ``KAL-*.json`` kayıtları (en yeni önce). Okunamayan dosya atlanır."""
    out = []
    for p in sorted(Path(folder).glob("KAL-*.json"), reverse=True):
        try:
            out.append(CalibrationRecord.load(p))
        except (OSError, ValueError, KeyError) as exc:
            import logging

            logging.getLogger(__name__).warning("Kalibrasyon kaydı okunamadı %s: %s", p, exc)
    return out
