"""Ölçüm ve katalog sonucundan bildirim üreten kurallar (Qt'den bağımsız)."""

from __future__ import annotations

from core.status import MeasurementStatus
from measurement.catalog_check import CatalogCheckResult, CatalogMatchStatus, ExpectedCheckStatus
from notifications.center import Level, Notification

HIGH_MATCH_THRESHOLD = 0.80     # kullanıcı isteği; gerçek başarısı validation ile ölçülecek


def _mm(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def _pct(x: float) -> str:
    return f"%{round(x * 100):d}"


def notifications_for(live_result, check: CatalogCheckResult | None,
                      threshold: float = HIGH_MATCH_THRESHOLD) -> list[Notification]:
    """Bir canlı ölçüm sonucu ve katalog karşılaştırması için bildirim listesi."""
    out: list[Notification] = []
    if live_result is None or live_result.diameter_px.value is None:
        return out
    kind = getattr(live_result.kind, "value", None)

    if kind == "SIDE":
        out.append(Notification(
            "NO_SECTION", Level.UYARI, "Kesit görüntüsü yok",
            "Görüntüdeki kablo dış çapı ölçüldü ancak kesit görüntüsü bulunmadığı için damar sayısı "
            "ve damar çapları doğrulanamadı.", "NO_SECTION"))
    elif kind == "ROUND":
        out.append(Notification(
            "SECTION_CORES_NOT_ANALYZED", Level.BILGI, "Damar analizi yok",
            "Uç kesit görüldü; damar sayısı ve damar çapı analizi henüz uygulanmadı (sonraki faz).",
            "SECTION_CORES_NOT_ANALYZED"))

    mm = live_result.diameter_mm
    if mm.value is None:
        out.append(Notification(
            "NOT_CALIBRATED", Level.UYARI, "mm ölçek yok",
            "Dış çap yalnızca piksel olarak ölçüldü; mm ölçek olmadığı için katalogla karşılaştırılamadı.",
            "NOT_CALIBRATED"))
        return out
    if mm.status is not MeasurementStatus.OK:
        out.append(Notification(
            "ESTIMATED_SCALE", Level.UYARI, "Tahmini ölçek",
            "mm değeri doğrulanmış kalibrasyona dayanmıyor (TAHMİNİ); eşleşmeler kesin değildir.",
            "ESTIMATED_SCALE"))
    if check is None:
        return out

    if check.match_status is CatalogMatchStatus.NO_MATCH:
        out.append(Notification(
            "NO_MATCH", Level.UYARI, "Katalogda karşılık yok",
            f"Ölçülen dış çap ({_mm(mm.value)} mm) kaynaklı katalogdaki hiçbir kayda uymuyor. "
            "Katalog eksik olabilir.", "NO_MATCH"))

    high = [c for c in check.candidates if c.score >= threshold]
    if high:
        best = high[0]
        others = len(high) - 1
        prefix = "TAHMİNİ — " if check.estimated else ""
        msg = (f"{prefix}Görüntülenen kablo, katalogdaki {best.entry.designation} ürün kaydıyla "
               f"{_pct(best.score)} eşleşme gösteriyor (yalnızca dış çap tutarlılığı). ")
        if others:
            msg += f"{others} başka kayıt da {_pct(threshold)} üzerinde; tip tek başına çapla ayırt edilemez. "
        msg += "Kesin ürün doğrulaması için fiziksel ölçüm kontrolü gereklidir."
        out.append(Notification(f"HIGH_MATCH:{best.entry.id}", Level.YUKSEK_ESLESME, "Yüksek eşleşme", msg,
                                "HIGH_MATCH", {"id": best.entry.id, "score": best.score, "others": others}))

    if check.expected is not None and check.expected_status is ExpectedCheckStatus.INCONSISTENT:
        out.append(Notification(
            f"EXPECTED_INCONSISTENT:{check.expected.id}", Level.UYARI, "Beklenen tiple uyumsuz",
            f"Ölçülen dış çap, beklenen {check.expected.designation} kaydının aralığı dışında.",
            "EXPECTED_INCONSISTENT"))
    return out
