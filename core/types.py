"""Standart sonuç veri modeli (şartname v1.0, Bölüm 9).

Bu modül Qt, OpenCV veya veritabanı bilmez. Tüm nesneler değişmezdir
(``frozen``); bir analiz adımı yeni bir nesne üretir, var olanı değiştirmez.

Faz 1'de yalnızca tipler ve doğrulama kuralları tanımlıdır; ölçüm üreten
modüller (Faz 4+) bu tipleri dolduracaktır.

Uygulanan kurallar:
* Ölçülemeyen değer ``None`` olur, asla 0 yazılmaz (``status`` nedenini söyler).
* ``mm`` birimli bir değer kalibrasyon kimliği olmadan oluşturulamaz.
* Belirsizlik bilinmiyorsa ``None`` kalır; uydurma değer konmaz.
* Sınıflandırma skoru ölçüm belirsizliğinden ayrı bir tiptir
  (``ClassificationResult``) ve skorun türü açıkça yazılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from core.status import MeasurementStatus

UNIT_MM = "mm"
UNIT_PX = "px"
UNIT_DEG = "deg"
UNIT_PCT = "%"          # v0.12: oran (ovalite yüzdesi)
ALLOWED_UNITS = {UNIT_MM, UNIT_PX, UNIT_DEG, UNIT_PCT, ""}


@dataclass(frozen=True)
class MeasuredValue:
    """Tek bir ölçülmüş büyüklük ve onun izlenebilirlik bilgileri."""

    value: float | None
    unit: str
    status: MeasurementStatus
    method: str
    std_uncertainty: float | None = None
    expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    n_samples: int = 0
    calibration_id: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.unit not in ALLOWED_UNITS:
            raise ValueError(f"Bilinmeyen birim: {self.unit!r}")
        if self.status.has_value:
            if self.value is None or not math.isfinite(self.value):
                raise ValueError(f"{self.status.value} durumunda sonlu bir değer zorunludur")
        elif self.value is not None:
            raise ValueError(
                f"{self.status.value} durumunda değer None olmalıdır (ölçülmeyen değer yazılamaz)"
            )
        if self.unit == UNIT_MM and self.value is not None and not self.calibration_id:
            raise ValueError("Kalibrasyon kimliği olmadan mm cinsinden değer oluşturulamaz")
        for name in ("std_uncertainty", "expanded_uncertainty", "coverage_factor"):
            v = getattr(self, name)
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError(f"{name} negatif olmayan sonlu bir sayı olmalıdır")
        if self.expanded_uncertainty is not None and self.coverage_factor is None:
            raise ValueError("Genişletilmiş belirsizlik için kapsam faktörü (k) belirtilmelidir")
        if (
            self.std_uncertainty is not None
            and self.expanded_uncertainty is not None
            and self.coverage_factor is not None
            and not math.isclose(
                self.expanded_uncertainty,
                self.coverage_factor * self.std_uncertainty,
                rel_tol=1e-6,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("U = k·u eşitliği sağlanmıyor")
        if self.n_samples < 0:
            raise ValueError("n_samples negatif olamaz")

    @classmethod
    def not_measured(
        cls, status: MeasurementStatus, method: str, unit: str = UNIT_MM, note: str | None = None
    ) -> "MeasuredValue":
        """Ölçülemeyen bir büyüklük için kayıt üretir (değer None)."""
        if status.has_value:
            raise ValueError("not_measured için değer taşımayan bir durum kodu gereklidir")
        return cls(
            value=None,
            unit=unit,
            status=status,
            method=method,
            notes=(note or status.message_tr,),
        )


class ScoreType(str, Enum):
    """Sınıflandırma skorunun türü. Kural skoru olasılık değildir."""

    RULE_SCORE = "RULE_SCORE"
    CALIBRATED_PROBABILITY = "CALIBRATED_PROBABILITY"
    UNCALIBRATED_MODEL_SCORE = "UNCALIBRATED_MODEL_SCORE"


class WindingClass(str, Enum):
    """Şartname SORU-9 sınıf sözlüğü (paralel yapının iki alt türü ayrı)."""

    SPIRAL = "SPIRAL"
    PARALLEL_AXIAL = "PARALLEL_AXIAL"   # eksene paralel teller (α≈0°)
    PARALLEL_RING = "PARALLEL_RING"     # eksene dik halkalar (α≈90°)
    CROSS_WOUND = "CROSS_WOUND"
    BRAIDED = "BRAIDED"
    # v0.12: yalnızca eğitilmiş model önerebilir (klasik FFT sınıflandırıcı bu sınıfları üretmez)
    TWISTED_PAIR = "TWISTED_PAIR"       # bükümlü çift (iki damar birbirine sarılı)
    CONCENTRIC = "CONCENTRIC"           # konsantrik iletken / ekran telleri (tek kat, uzun adım)
    FOIL_SHIELD = "FOIL_SHIELD"         # folyo ekran (düz, parlak yüzey; periyodik desen yok)
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ClassificationResult:
    label: WindingClass | None
    status: MeasurementStatus
    method: str
    score: float | None = None
    score_type: ScoreType | None = None
    model_validated: bool = False
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.score is None) != (self.score_type is None):
            raise ValueError("Skor ve skor türü birlikte verilmelidir")
        if self.status.has_value and self.label is None:
            raise ValueError("Başarılı sınıflandırmada etiket zorunludur")
        if not self.status.has_value and self.label is not None:
            raise ValueError("Başarısız sınıflandırmada etiket None olmalıdır")
        if (
            self.label is not None
            and self.label is not WindingClass.UNKNOWN
            and not self.model_validated
            and self.status is MeasurementStatus.OK
        ):
            raise ValueError(
                "Doğrulanmamış yöntemle kesin (OK) sınıf etiketi verilemez; LOW_CONFIDENCE kullanın"
            )


@dataclass(frozen=True)
class CameraSnapshot:
    """Bir görüntü alınırken geçerli olan kamera bilgisi (izlenebilirlik için)."""

    camera_id: str
    backend: str
    width: int
    height: int
    properties: dict[str, float | None] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalysisResult:
    """Bir analizin tüm çıktısı. Faz 1'de yalnızca iskelet olarak tanımlıdır."""

    analysis_id: str
    timestamp: datetime
    sample_id: str | None
    camera: CameraSnapshot | None
    calibration_id: str | None
    overall_status: MeasurementStatus
    software_version: str
    quality: dict[str, MeasuredValue] = field(default_factory=dict)
    outer_diameter: dict[str, MeasuredValue] = field(default_factory=dict)
    inner_diameter: dict[str, MeasuredValue] = field(default_factory=dict)
    winding_geometry: dict[str, MeasuredValue] = field(default_factory=dict)
    winding_classification: ClassificationResult | None = None
    warnings: tuple[str, ...] = ()
    image_refs: dict[str, str] = field(default_factory=dict)
    processing_time_ms: float | None = None
