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
from calibration.plane import PlaneCalibration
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
    regression: PinRegression | None                 # pim regresyonu; yoksa düzlem kalibrasyonu zorunlu
    intrinsics: IntrinsicCalibration | None = None
    distance_mm: float | None = None                 # kamera ↔ ölçüm düzlemi (perspektif artığı için)
    operator: str = ""
    reference_instrument: str = ""                   # ör. "kalibre pim seti, sertifika no …"
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    notes: str = ""
    plane: PlaneCalibration | None = None            # v0.19: düzlem (homografi) kalibrasyonu, X/Y ölçek
    position_u_mm: float | None = None               # V-blok/konum tekrarlanabilirliği (ayrı deneyden, k=1)

    @property
    def method(self) -> str:
        if self.regression is not None:
            return "PIN_REGRESSION" + ("+PLANE" if self.plane is not None else "")
        return "PLANE_HOMOGRAPHY"

    def summary(self) -> str:
        """Arayüzde gösterilecek tek paragraf özet (Türkçe)."""
        parts = []
        g = self.regression
        if g is not None:
            parts.append(f"pim regresyonu: D = {g.a * 1000:.3f} µm/px · D_px {g.b:+.4f} mm; {g.n} ölçüm, artık std "
                         f"{g.residual_std_mm * 1000:.1f} µm; geçerli aralık {g.px_range[0]:.1f}–{g.px_range[1]:.1f} px")
        p = self.plane
        if p is not None:
            parts.append(f"düzlem: X {p.sx_mm_per_px * 1000:.2f} / Y {p.sy_mm_per_px * 1000:.2f} µm/px, artık "
                         f"{p.rms_px:.2f} px ({p.rms_mm * 1000:.0f} µm), eğiklik "
                         f"{'—' if p.tilt_deg is None else f'{p.tilt_deg:.1f}°'}, kalite {p.quality}")
        parts.append(f"mercek düzeltmesi: {'var (' + self.intrinsics.quality + ')' if self.intrinsics else 'yok'}")
        return "; ".join(parts)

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
        if self.regression is None and self.plane is None:
            raise ValueError("Kalibrasyon kaydında pim regresyonu veya düzlem kalibrasyonu olmalı")

    @staticmethod
    def new_id(view: str) -> str:
        return f"KAL-{view}-{datetime.now():%Y%m%d-%H%M%S}"

    def as_dict(self) -> dict:
        return {"format_version": 2, "calibration_id": self.calibration_id, "view": self.view, "camera": self.camera,
                "regression": self.regression.as_dict() if self.regression is not None else None,
                "plane": self.plane.as_dict() if self.plane is not None else None,
                "position_u_mm": self.position_u_mm,
                "intrinsics": self.intrinsics.as_dict() if self.intrinsics else None,
                "distance_mm": self.distance_mm, "operator": self.operator,
                "reference_instrument": self.reference_instrument, "created": self.created, "notes": self.notes}

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationRecord":
        return cls(d["calibration_id"], d["view"], d["camera"],
                   PinRegression.from_dict(d["regression"]) if d.get("regression") else None,
                   IntrinsicCalibration.from_dict(d["intrinsics"]) if d.get("intrinsics") else None,
                   d.get("distance_mm"), d.get("operator", ""), d.get("reference_instrument", ""),
                   d.get("created", ""), d.get("notes", ""),
                   PlaneCalibration.from_dict(d["plane"]) if d.get("plane") else None, d.get("position_u_mm"))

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
        from calibration.scale_model import ScaleCalibration, ShapeKind

        extras = {"distance_mm": self.distance_mm, "position_u_mm": self.position_u_mm,
                  "intrinsics_rms_px": self.intrinsics.rms_px if self.intrinsics else None,
                  "plane_rms_mm": self.plane.rms_mm if self.plane else None}
        plane = self.plane.as_dict() if self.plane is not None else None
        if self.regression is not None:
            return ScaleCalibration(mm_per_px=self.regression.a, calibration_id=self.calibration_id,
                                    kind=ShapeKind(self.view), method=self.method, offset_mm=self.regression.b,
                                    regression=self.regression.as_dict(), created=self.created, plane=plane,
                                    extras=extras)
        p = self.plane
        return ScaleCalibration(mm_per_px=math.sqrt(p.sx_mm_per_px * p.sy_mm_per_px), calibration_id=self.calibration_id,
                                kind=ShapeKind(self.view), method=self.method, created=self.created, plane=plane,
                                extras=extras)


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
