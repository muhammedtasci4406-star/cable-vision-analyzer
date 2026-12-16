"""Ölçülen dış çaptan **tahmini kablo** (v0.28).

Canlı çap ölçümü sürerken ekranda "bu hangi kablo olabilir?" sorusunun cevabı gösterilir.
Cevap, katalog karşılaştırmasının (``measurement.catalog_check``) ve varsa çoklu ipucu
sıralamasının (``measurement.multi_cue``) üstüne kurulur; yeni bir ölçü ya da tahmini
değer üretmez:

* Aynı aile + yapıdaki kayıtlar (farklı üreticiler) tek satırda birleştirilir.
* En yüksek skorlu satır "tahmini kablo" olarak gösterilir; aynı çaptaki diğer kablo tipleri
  sayısıyla birlikte yazılır. Dış çap tek başına kablo tipini kanıtlamaz: çok aday varsa
  durum ``BELIRSIZ`` olur ve bu açıkça söylenir.
* mm ölçeği yoksa tahmin yapılmaz (``OLCEK_YOK``); katalogda uyan kayıt yoksa ``KATALOGDA_YOK``.
* ``EstimateTracker`` canlı görüntüde aynı tahminin art arda kaç kez geldiğini sayar; sonuç
  ancak ``stable_after`` güncelleme boyunca değişmezse "kararlı" sayılır.

Skor, ``diameter_consistency_score`` (yalnızca çap tutarlılığı, 0–1) ya da ipuçlarıyla
çarpılmış birleşik skordur; olasılık değildir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from measurement.catalog_check import CatalogCheckResult, CatalogMatchStatus


class EstimateStatus(str, Enum):
    AYIRT_EDICI = "AYIRT_EDICI"        # en iyi aday diğerlerinden belirgin biçimde önde
    BELIRSIZ = "BELIRSIZ"              # aynı çapta birden çok kablo tipi var
    KATALOGDA_YOK = "KATALOGDA_YOK"
    OLCEK_YOK = "OLCEK_YOK"
    OLCUM_YOK = "OLCUM_YOK"

    @property
    def label_tr(self) -> str:
        return {
            "AYIRT_EDICI": "Tek belirgin aday",
            "BELIRSIZ": "Aynı çapta birden çok kablo tipi var",
            "KATALOGDA_YOK": "Katalogda bu çapa uyan kablo yok",
            "OLCEK_YOK": "mm ölçek yok: tahmin için önce ölçek alın",
            "OLCUM_YOK": "Geçerli çap ölçümü yok",
        }[self.value]

    @property
    def message_tr(self) -> str:          # rapor kodundaki diğer durum türleriyle aynı ad
        return self.label_tr


# En iyi aday ile ikinci aday arasındaki skor farkı bundan büyükse "ayırt edici" sayılır.
# Varsayımdır (doğrulama verisiyle ayarlanmalı); kodda tek yerde durur.
DISTINCT_MARGIN = 0.25


@dataclass(frozen=True)
class EstimateRow:
    family: str
    construction: str
    title: str                         # ekranda gösterilen ad, ör. "NYM 3x2,5 RE"
    score: float
    nominal_mm: float
    range_mm: tuple[float, float]
    manufacturers: tuple[str, ...]
    entry_ids: tuple[str, ...]
    core_count: int | None
    cross_section_mm2: float | None
    voltage: str
    source: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class CableEstimate:
    status: EstimateStatus
    rows: tuple[EstimateRow, ...]
    n_candidates: int                  # eşleşen katalog kaydı (üretici bazında)
    n_types: int                       # aile+yapı bazında farklı kablo
    n_families: int
    estimated_scale: bool              # mm ölçeği doğrulanmamış (TAHMİNİ)
    measured_mm: float | None
    family_filter: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def best(self) -> EstimateRow | None:
        return self.rows[0] if self.rows else None

    def short_text(self) -> str:
        """Canlı görüntünün üstüne yazılan tek satır."""
        if self.best is None:
            return "Tahmini kablo: " + self.status.label_tr
        b = self.best
        t = f"Tahmini kablo: {b.title}"
        if self.n_types > 1:
            t += f"  (+{self.n_types - 1} olası tip)"
        if self.estimated_scale:
            t += "  · ölçek doğrulanmamış"
        return t

    def detail_lines(self) -> list[str]:
        if self.best is None:
            return [self.status.label_tr]
        b = self.best
        mf = ", ".join(b.manufacturers) or "—"
        lines = [
            f"{b.title}  —  {self.status.label_tr}",
            f"Katalog dış çapı {b.nominal_mm:.1f} mm (aralık {b.range_mm[0]:.2f}–{b.range_mm[1]:.2f} mm) · "
            f"skor {b.score:.2f} · {b.voltage or 'gerilim: VERİ YOK'}".replace(".", ","),
            f"Üretici: {mf} · Kaynak: {b.source.split('; ')[0][:110]}",
        ]
        if self.n_types > 1:
            others = ", ".join(r.title for r in self.rows[1:5])
            lines.append(f"Aynı çapa uyan {self.n_types} kablo tipi ({self.n_families} aile). Diğerleri: {others}"
                         + (" …" if self.n_types > 5 else ""))
        lines.append("Dış çap kablo tipini tek başına kanıtlamaz; damar sayısı, renk ve baskı ile doğrulayın.")
        return lines

    def as_dict(self) -> dict:
        return {
            "status": self.status.value,
            "measured_mm": self.measured_mm,
            "n_candidates": self.n_candidates,
            "n_types": self.n_types,
            "n_families": self.n_families,
            "estimated_scale": self.estimated_scale,
            "family_filter": list(self.family_filter),
            "rows": [{"family": r.family, "construction": r.construction, "title": r.title,
                      "score": round(r.score, 4), "nominal_mm": r.nominal_mm, "range_mm": list(r.range_mm),
                      "manufacturers": list(r.manufacturers), "entry_ids": list(r.entry_ids),
                      "core_count": r.core_count, "cross_section_mm2": r.cross_section_mm2,
                      "voltage": r.voltage, "source": r.source, "reasons": list(r.reasons)}
                     for r in self.rows],
            "notes": list(self.notes),
        }


def _title(entry) -> str:
    name = entry.designation
    if entry.manufacturer and name.endswith(f"({entry.manufacturer})"):
        name = name[: -len(entry.manufacturer) - 2].rstrip()
    return name


def _construction_key(text: str) -> str:
    """"3G1,5" ile "3x1,5" aynı yapıdır (G: yeşil-sarı damarlı); boşluk/büyük-küçük harf önemsiz."""
    import re

    t = text.replace(" ", "").upper().replace("×", "X")
    return re.sub(r"(?<=\d)G(?=\d)", "X", t)


def estimate_cable(check: CatalogCheckResult | None, ranked=None, family_filter=(),
                   max_rows: int = 12) -> CableEstimate:
    """Katalog karşılaştırmasından tahmini kablo listesi.

    ``ranked``: ``multi_cue.rank`` çıktısı (varsa birleşik skor kullanılır).
    ``family_filter``: boş değilse yalnızca bu ailelerdeki kayıtlar değerlendirilir.
    """
    fam_set = tuple(f for f in family_filter if f)
    if check is None or check.match_status is CatalogMatchStatus.NOT_MEASURED:
        return CableEstimate(EstimateStatus.OLCUM_YOK, (), 0, 0, 0, False, None, fam_set)
    if check.match_status is CatalogMatchStatus.NOT_CALIBRATED:
        return CableEstimate(EstimateStatus.OLCEK_YOK, (), 0, 0, 0, False, None, fam_set)
    lo_hi = check.interval_mm
    measured = (lo_hi[0] + lo_hi[1]) / 2 if lo_hi else None

    items = []
    if ranked is not None:
        items = [(r.entry, float(r.combined), tuple(r.reasons)) for r in ranked]
    else:
        items = [(c.entry, float(c.score), ()) for c in check.candidates]
    if fam_set:
        items = [it for it in items if it[0].family in fam_set]

    groups: dict[tuple[str, str], list] = {}
    for e, s, why in items:
        key = (e.family, _construction_key(e.construction or _title(e)))
        groups.setdefault(key, []).append((e, s, why))
    rows = []
    for (fam, _), g in groups.items():
        g.sort(key=lambda t: -t[1])
        e0, s0, why0 = g[0]
        mfs = tuple(dict.fromkeys(e.manufacturer for e, _, _ in g if e.manufacturer))
        rows.append(EstimateRow(
            family=fam, construction=e0.construction, title=_title(e0), score=s0,
            nominal_mm=round(e0.outer_diameter_nominal_mm, 3),
            range_mm=(round(min(e.outer_diameter_min_mm for e, _, _ in g), 3),
                      round(max(e.outer_diameter_max_mm for e, _, _ in g), 3)),
            manufacturers=mfs, entry_ids=tuple(e.id for e, _, _ in g), core_count=e0.core_count,
            cross_section_mm2=e0.cross_section_mm2, voltage=e0.voltage,
            source=e0.source or e0.range_source, reasons=why0))
    rows.sort(key=lambda r: (-round(r.score, 6), abs((measured or 0) - r.nominal_mm), r.title))
    n_types = len(rows)
    n_fam = len({r.family for r in rows})
    notes = list(check.notes)
    if fam_set:
        notes.append("Aile süzgeci: " + ", ".join(fam_set))
    if not rows:
        status = EstimateStatus.KATALOGDA_YOK
    elif n_types == 1 or rows[0].score - rows[1].score >= DISTINCT_MARGIN:
        status = EstimateStatus.AYIRT_EDICI
    else:
        status = EstimateStatus.BELIRSIZ
    return CableEstimate(status, tuple(rows[:max_rows]), len(items), n_types, n_fam, check.estimated,
                         measured, fam_set, tuple(notes))


class EstimateTracker:
    """Canlı görüntüde tahminin kararlılığı: aynı en iyi aday art arda kaç kez geldi."""

    def __init__(self, stable_after: int = 3) -> None:
        self.stable_after = max(1, int(stable_after))
        self._key: tuple | None = None
        self.count = 0

    def update(self, est: CableEstimate) -> bool:
        key = (est.status.value, est.best.family, est.best.construction) if est.best else (est.status.value,)
        if key == self._key:
            self.count += 1
        else:
            self._key, self.count = key, 1
        return self.stable

    @property
    def stable(self) -> bool:
        return self.count >= self.stable_after

    def reset(self) -> None:
        self._key, self.count = None, 0
