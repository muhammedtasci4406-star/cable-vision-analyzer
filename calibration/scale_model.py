"""Ölçek modeli: ``ScaleCalibration`` (px → mm) ve görünüş türü ``ShapeKind``.

CVA 1.0 Faz 1: Bu tanımlar önceden ``image_processing.live_diameter`` içindeydi; ``calibration`` ve
``diameter`` paketleri onları geç (fonksiyon içi) import ile alıyordu ve paketler arasında döngü oluşuyordu.
Artık tek yer burası; ``image_processing.live_diameter`` aynı nesneleri geriye uyumluluk için yeniden dışa aktarır.
Qt içe aktarmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from calibration.scale import PinRegression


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
        }

    def convert(self, d_px: float, u_px: float | None) -> tuple[float, float | None, list[str]]:
        """px → mm. Regresyon varsa parametre kovaryansı da belirsizliğe katılır."""
        if self.regression is not None:
            return PinRegression.from_dict(self.regression).predict(d_px, u_px)
        u = u_px * self.mm_per_px if u_px is not None else None
        return d_px * self.mm_per_px + self.offset_mm, u, []
