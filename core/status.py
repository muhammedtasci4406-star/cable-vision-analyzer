"""Ölçüm durum kodları (şartname v1.0, Bölüm 10).

Her ölçüm değeri bir durum kodu taşır. Ölçülemeyen değerler hiçbir zaman 0
olarak yazılmaz; değer ``None`` olur ve durum kodu nedenini açıklar.
"""

from __future__ import annotations

from enum import Enum


class MeasurementStatus(str, Enum):
    """Bir ölçümün veya analiz adımının sonucu."""

    OK = "OK"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    INVALID = "INVALID"
    NOT_CALIBRATED = "NOT_CALIBRATED"
    CALIBRATION_MISMATCH = "CALIBRATION_MISMATCH"
    NOT_VISIBLE = "NOT_VISIBLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    QUALITY_FAILED = "QUALITY_FAILED"
    CABLE_NOT_FOUND = "CABLE_NOT_FOUND"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    NOT_ATTEMPTED = "NOT_ATTEMPTED"

    @property
    def message_tr(self) -> str:
        return STATUS_MESSAGES_TR[self]

    @property
    def has_value(self) -> bool:
        """Bu durumda sayısal bir değer raporlanabilir mi?"""
        return self in (MeasurementStatus.OK, MeasurementStatus.LOW_CONFIDENCE)


STATUS_MESSAGES_TR: dict[MeasurementStatus, str] = {
    MeasurementStatus.OK: "Ölçüm başarılı",
    MeasurementStatus.LOW_CONFIDENCE: "Ölçüm yapıldı ancak kalite düşük",
    MeasurementStatus.INVALID: "Ölçüm geçersiz",
    MeasurementStatus.NOT_CALIBRATED: "Kalibrasyon bulunmuyor",
    MeasurementStatus.CALIBRATION_MISMATCH: "Kalibrasyon mevcut kamera ayarlarıyla uyuşmuyor",
    MeasurementStatus.NOT_VISIBLE: "İlgili fiziksel sınır görüntüde görünmüyor",
    MeasurementStatus.NOT_APPLICABLE: "Parametre bu yapı için geçerli değil",
    MeasurementStatus.QUALITY_FAILED: "Görüntü kalitesi yetersiz",
    MeasurementStatus.CABLE_NOT_FOUND: "Kablo tespit edilemedi",
    MeasurementStatus.MODEL_UNAVAILABLE: "Sınıflandırma modeli bulunmuyor",
    MeasurementStatus.NOT_ATTEMPTED: "İlgili işlem yapılmadı",
}
