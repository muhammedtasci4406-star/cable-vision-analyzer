"""Ölçek modeli: ``ScaleCalibration`` (px → mm) ve görünüş türü ``ShapeKind``.

CVA 1.0 Faz 1: Bu tanımlar önceden ``image_processing.live_diameter`` içindeydi; ``calibration`` ve
``diameter`` paketleri onları geç (fonksiyon içi) import ile alıyordu ve paketler arasında döngü oluşuyordu.
Artık tek yer burası; ``image_processing.live_diameter`` aynı nesneleri geriye uyumluluk için yeniden dışa aktarır.
Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import numpy as np

from calibration.scale import PinRegression

_PLANE_CACHE: dict = {}


class ShapeKind(str, Enum):
    ROUND = "ROUND"   # uç kesit, dairesel
    SIDE = "SIDE"     # yan görünüş, silüet

    @property
    def label_tr(self) -> str:
        return {"ROUND": "Uç kesit (yuvarlak)", "SIDE": "Yan görünüş"}[self.value]


@dataclass(frozen=True)
class ScaleCalibration:
    """mm/px ölçeği. ``method == QUICK_SINGLE_POINT`` doğrulanmış kalibrasyon değildir."""

    mm_per_px: float
    calibration_id: str
    kind: ShapeKind
    method: str = "QUICK_SINGLE_POINT"
    reference_mm: float | None = None
    reference_px: float | None = None
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    # v0.11: pim regresyonu D_mm = mm_per_px·D_px + offset_mm (calibration.scale.PinRegression.as_dict)
    offset_mm: float = 0.0
    regression: dict | None = None
    # v0.19 (Faz 2): düzlem kalibrasyonu (calibration.plane.PlaneCalibration.as_dict) ve belirsizlik motoru
    # girdileri (distance_mm, intrinsics_rms_px, position_u_mm, ...; uncertainty.engine)
    plane: dict | None = None
    extras: dict | None = None

    @property
    def is_validated(self) -> bool:
        return self.method != "QUICK_SINGLE_POINT"

    @classmethod
    def from_reference(cls, reference_mm: float, measured_px: float, kind: ShapeKind) -> "ScaleCalibration":
        if reference_mm <= 0 or measured_px <= 0:
            raise ValueError("Referans çap ve piksel çapı pozitif olmalıdır")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return cls(
            mm_per_px=reference_mm / measured_px,
            calibration_id=f"HIZLI-{kind.value}-{stamp}",
            kind=kind,
            reference_mm=reference_mm,
            reference_px=measured_px,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "mm_per_px": self.mm_per_px, "calibration_id": self.calibration_id,
            "kind": self.kind.value, "method": self.method,
            "reference_mm": self.reference_mm, "reference_px": self.reference_px,
            "created": self.created, "offset_mm": self.offset_mm, "regression": self.regression,
            "plane": self.plane, "extras": self.extras,
        }

    def plane_calibration(self):
        """Düzlem kalibrasyonu nesnesi (önbellekli) veya None."""
        if self.plane is None:
            return None
        key = (self.calibration_id, id(self.plane))
        pc = _PLANE_CACHE.get(key)
        if pc is None:
            from calibration.plane import PlaneCalibration

            pc = PlaneCalibration.from_dict(self.plane)
            if len(_PLANE_CACHE) > 16:
                _PLANE_CACHE.clear()
            _PLANE_CACHE[key] = pc
        return pc

    def local_scale(self, at: tuple[float, float] | None = None,
                    direction: tuple[float, float] | None = None) -> tuple[float, list[str]]:
        """Bir noktada (ve yönde) mm/px. Düzlem kalibrasyonu yoksa sabit ``mm_per_px``."""
        pc = self.plane_calibration()
        if pc is None:
            return self.mm_per_px, []
        notes = []
        if at is None:
            at = (pc.image_size[0] / 2.0, pc.image_size[1] / 2.0)
            notes.append("Ölçüm konumu bilinmiyor: görüntü merkezindeki düzlem ölçeği kullanıldı")
        elif not bool(pc.inside([at])[0]):
            notes.append("Ölçüm noktası düzlem kalibrasyonu tahtasının kapladığı bölgenin dışında")
        if direction is None:
            J = pc.jacobian(at)
            s = float(np.sqrt(abs(np.linalg.det(J))))       # yönden bağımsız (alan) ölçeği
        else:
            s = pc.scale_along(at, direction)
        return s, notes

    def convert(self, d_px: float, u_px: float | None) -> tuple[float, float | None, list[str]]:
        """px → mm. Regresyon varsa parametre kovaryansı da belirsizliğe katılır."""
        if self.regression is not None:
            return PinRegression.from_dict(self.regression).predict(d_px, u_px)
        if self.plane is not None:
            return self.convert_at(d_px, u_px)
        u = u_px * self.mm_per_px if u_px is not None else None
        return d_px * self.mm_per_px + self.offset_mm, u, []

    def convert_at(self, d_px: float, u_px: float | None, at: tuple[float, float] | None = None,
                   direction: tuple[float, float] | None = None) -> tuple[float, float | None, list[str]]:
        """Konum/yön bilinen uzunluk (px) → mm. Pim regresyonu varsa o kullanılır (kenar yanlılığını da düzeltir);
        yoksa düzlem kalibrasyonunun yerel ölçeği (homografi artığı belirsizliğe eklenir)."""
        if self.regression is not None or self.plane is None:
            return self.convert(d_px, u_px)
        s, notes = self.local_scale(at, direction)
        pc = self.plane_calibration()
        u2 = 2.0 * pc.rms_mm ** 2                           # iki kenar noktası, homografi artığı
        if u_px is not None:
            u2 += (u_px * s) ** 2
        notes = notes + ["Düzlem (homografi) ölçeği: kenar bulucunun sistematik sapması (pim regresyonundaki b) "
                         "düzeltilmez"]
        return d_px * s, math.sqrt(u2), notes
