"""Kalibrasyon geçerlilik kontrolü: mm üretilebilir mi, hangi uyarılarla?

Seviyeler:
* ``YOK``      — ölçek yok: yalnız piksel.
* ``GECERSIZ`` — mm ÜRETİLMEZ (kamera ayarı/çözünürlük/görünüş uyuşmuyor, kalite RED, süre sınırı aşıldı).
* ``UYARI``    — mm üretilir ama sonuç LOW_CONFIDENCE işaretlenir (hızlı tek nokta ölçek, KABUL kalite, yaş).
* ``GECERLI``  — tüm denetimler geçti.

Bu modül KARAR vermez (PASS/FAIL Faz 5'tedir); yalnız kalibrasyonun kullanılabilirliğini söyler.
Qt içe aktarmaz.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from calibration.record import CalibrationRecord, check_match

DEFAULT_WARN_AGE_DAYS = 180.0
LEVELS = ("YOK", "GECERSIZ", "UYARI", "GECERLI")


@dataclass(frozen=True)
class CalibrationValidity:
    level: str
    reasons: tuple[str, ...] = ()
    calibration_id: str | None = None

    @property
    def mm_allowed(self) -> bool:
        return self.level in ("UYARI", "GECERLI")

    @property
    def label_tr(self) -> str:
        return {"YOK": "Kalibrasyon yok", "GECERSIZ": "Kalibrasyon geçersiz", "UYARI": "Kalibrasyon uyarılı",
                "GECERLI": "Kalibrasyon geçerli"}[self.level]

    def as_dict(self) -> dict:
        return {"level": self.level, "reasons": list(self.reasons), "calibration_id": self.calibration_id,
                "mm_allowed": self.mm_allowed}


def assess(record: CalibrationRecord | None = None, camera: dict | None = None, view: str | None = None,
           scale=None, now: datetime | None = None, warn_age_days: float | None = DEFAULT_WARN_AGE_DAYS,
           max_age_days: float | None = None) -> CalibrationValidity:
    """``record`` (tam kalibrasyon) veya yalnız ``scale`` (ör. hızlı tek nokta ölçek) değerlendirilir.

    ``camera``: ``calibration.record.camera_dict`` çıktısı (verilmezse kamera uyumu denetlenmez ve bu bir
    uyarıdır). ``max_age_days`` verilirse daha eski kayıt GEÇERSİZ olur.
    """
    if record is None:
        if scale is None:
            return CalibrationValidity("YOK", ("Ölçek yok: değerler yalnızca piksel",))
        if not scale.is_validated:
            return CalibrationValidity("UYARI", ("Tek referanslı hızlı ölçek: doğrulanmış kalibrasyon değil",),
                                       scale.calibration_id)
        return CalibrationValidity("GECERLI", (), scale.calibration_id)

    bad: list[str] = []
    warn: list[str] = []
    if camera is None:
        warn.append("Kamera durumu bilinmiyor: ayar uyumu denetlenemedi")
    else:
        _st, diffs = check_match(record, camera, view)
        bad += [f"Kamera uyumsuz: {d}" for d in diffs]
    if view is not None and camera is None and view != record.view:
        bad.append(f"Kalibrasyon {record.view} görünüşü için; ölçüm {view}")
    if record.intrinsics is not None:
        q = record.intrinsics.quality
        if q == "RED":
            bad.append(f"Mercek kalibrasyonu reddedildi (yeniden izdüşüm {record.intrinsics.rms_px:.2f} px)")
        elif q == "KABUL":
            warn.append(f"Mercek kalibrasyonu sınırda (yeniden izdüşüm {record.intrinsics.rms_px:.2f} px)")
    if record.plane is not None:
        q = record.plane.quality
        if q == "RED":
            bad.append(f"Düzlem kalibrasyonu reddedildi (artık {record.plane.rms_px:.2f} px)")
        elif q == "KABUL":
            warn.append("Düzlem kalibrasyonu sınırda: " + ("; ".join(record.plane.warnings) or "kalite KABUL"))
        if record.intrinsics is None and record.regression is None:
            warn.append("Yalnız düzlem kalibrasyonu, mercek düzeltmesi yok: görüntü kenarlarında ölçek hatası artar")
    if record.regression is not None:
        warn += [f"Pim regresyonu: {w}" for w in record.regression.warnings]
    else:
        warn.append("Pim regresyonu yok: kenar bulucunun sistematik sapması (b) düzeltilmiyor")
    age = record.age_days(now)
    if age is None:
        warn.append("Kalibrasyon tarihi okunamadı")
    else:
        if max_age_days is not None and age > max_age_days:
            bad.append(f"Kalibrasyon {int(age)} gün önce yapılmış (sınır {max_age_days:g} gün)")
        elif warn_age_days is not None and age > warn_age_days:
            warn.append(f"Kalibrasyon {int(age)} gün önce yapılmış (öneri: {warn_age_days:g} günde bir doğrulama)")
    if bad:
        return CalibrationValidity("GECERSIZ", tuple(bad + warn), record.calibration_id)
    if warn:
        return CalibrationValidity("UYARI", tuple(warn), record.calibration_id)
    return CalibrationValidity("GECERLI", (), record.calibration_id)
