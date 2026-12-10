"""v0.17 Çok ipuçlu katalog eşleşmesi.

Dış çap tek başına aynı çaptaki kabloları ayıramaz (HES katalogunda en iyi durumda top-1 ≈ %68). Bu modül,
çap tutarlılık skorunu yakalanan karede yapılmış analizlerden gelen bağımsız ipuçlarıyla birleştirir:

* **Damar sayısı** (uç kesit): eşit → 1, katalogda yok → 0,6, farklı → 0,05
* **Koruma iletkeni rengi** (yeşil-sarı damar görüldü mü?): "G" yapısı (ör. 3G2,5) ↔ yeşil-sarı damar.
  Uyumlu → 1, çelişkili → 0,35, bilinmiyor → 1
* **İletken kesiti** (uç kesitte geometrik alan → uyumlu anma kesitleri): kaydın mm²'si listede → 1,
  değil → 0,4, bilinmiyor → 1
* **Kılıf baskısı (OCR)**: eşleşme düzeyi TAM → 1, AILE_YAPI → 0,9, YAPI → 0,7, AILE → 0,6; baskı okundu
  ama bu kayıtla eşleşmedi → 0,15; baskı yok → 1

Birleşik skor = çap skoru × çarpanlar. Çarpanlar sezgisel ağırlıklardır (olasılık DEĞİL); gerçek
başarı doğrulama sihirbazında katalog top-1 / top-3 olarak ölçülür ve ağırlıklar ona göre ayarlanmalıdır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from catalog.cable_catalog import CatalogEntry

W_CORES = {"eq": 1.0, "unknown": 0.6, "ne": 0.05}
W_PE = {"ok": 1.0, "conflict": 0.35}
W_SECTION = {"ok": 1.0, "conflict": 0.4}
W_PRINT = {"TAM": 1.0, "AILE_YAPI": 0.9, "YAPI": 0.7, "AILE": 0.6, "none": 0.15}

_G = re.compile(r"\d\s*G\s*\d", re.I)
_X = re.compile(r"\d\s*[x×]\s*\d", re.I)
PE_COLOR_NAMES = ("yeşil-sarı", "yesil-sari", "yeşil sarı")


@dataclass(frozen=True)
class Cues:
    core_count: int | None = None
    has_pe_core: bool | None = None                       # yeşil-sarı damar görüldü mü (None = bilinmiyor)
    compatible_sections: tuple[float, ...] = ()           # uç kesitten
    print_matches: dict[str, str] = field(default_factory=dict)   # id → düzey
    print_read: bool = False                              # baskıdan yapı/aile okunabildi mi

    @property
    def any(self) -> bool:
        return (self.core_count is not None or self.has_pe_core is not None or bool(self.compatible_sections)
                or self.print_read)

    @classmethod
    def from_analyses(cls, analyses: dict | None) -> "Cues":
        a = analyses or {}
        sec = a.get("section") or {}
        n = sec.get("n_cores")
        cores = sec.get("cores") or []
        colors = [str(c.get("color") or "").lower() for c in cores]
        has_pe = None
        if cores and any(colors):
            has_pe = any(any(p in c for p in PE_COLOR_NAMES) for c in colors)
        secs: list[float] = []
        for c in cores:
            for s in c.get("compatible_sections") or []:
                if s not in secs:
                    secs.append(float(s))
        pr = a.get("print") or {}
        info = pr.get("info") or {}
        matches = {m["id"]: m.get("level", "AILE") for m in pr.get("matches") or [] if m.get("id")}
        read = bool(info.get("construction") or info.get("family"))
        return cls(int(n) if isinstance(n, int) and n > 0 else None, has_pe, tuple(secs), matches, read)


@dataclass(frozen=True)
class RankedCandidate:
    entry: CatalogEntry
    diameter_score: float
    combined: float
    reasons: tuple[str, ...]


def _is_g(e: CatalogEntry) -> bool | None:
    text = f"{e.designation} {e.construction}"
    if _G.search(text):
        return True
    if _X.search(text):
        return False
    return None


def factor(e: CatalogEntry, cues: Cues) -> tuple[float, list[str]]:
    f, why = 1.0, []
    if cues.core_count is not None:
        if e.core_count is None:
            f *= W_CORES["unknown"]
            why.append("damar sayısı katalogda yok")
        elif e.core_count == cues.core_count:
            why.append(f"{e.core_count} damar ✓")
        else:
            f *= W_CORES["ne"]
            why.append(f"damar {e.core_count} ≠ {cues.core_count}")
    if cues.has_pe_core is not None:
        g = _is_g(e)
        if g is not None:
            if g == cues.has_pe_core:
                why.append("yeşil-sarı ✓" if g else "yeşil-sarı yok ✓")
            else:
                f *= W_PE["conflict"]
                why.append("yeşil-sarı çelişkisi")
    if cues.compatible_sections and e.cross_section_mm2 is not None:
        if any(abs(e.cross_section_mm2 - s) < 1e-6 for s in cues.compatible_sections):
            why.append(f"{e.cross_section_mm2:g} mm² ✓")
        else:
            f *= W_SECTION["conflict"]
            why.append(f"{e.cross_section_mm2:g} mm² kesitle uyumsuz")
    if cues.print_read:
        lvl = cues.print_matches.get(e.id)
        if lvl:
            f *= W_PRINT.get(lvl, W_PRINT["AILE"])
            why.append(f"baskı {lvl}")
        else:
            f *= W_PRINT["none"]
            why.append("baskıyla eşleşmedi")
    return f, why


def rank(candidates, cues: Cues) -> list[RankedCandidate]:
    """``CatalogCheckResult.candidates`` → birleşik skora göre sıralı liste."""
    out = []
    for c in candidates:
        f, why = factor(c.entry, cues)
        out.append(RankedCandidate(c.entry, c.score, c.score * f, tuple(why)))
    out.sort(key=lambda r: (-round(r.combined, 6), -round(r.diameter_score, 6), r.entry.id))
    return out


def apply_to_check_dict(cc: dict | None, catalog, cues: Cues) -> dict | None:
    """Kayıt sözlüğündeki (``CatalogCheckResult.as_dict()``) adayları birleşik skora göre yeniden sıralar."""
    if not cc or not cues.any or catalog is None:
        return cc
    out = dict(cc)
    rows = []
    for c in cc.get("candidates") or []:
        e = catalog.get(c.get("id"))
        if e is None:
            rows.append(dict(c, combined=None, reasons=[]))
            continue
        f, why = factor(e, cues)
        rows.append(dict(c, combined=round(float(c.get("score") or 0.0) * f, 4), reasons=why))
    rows.sort(key=lambda r: (-(r["combined"] if r["combined"] is not None else -1), -(r.get("score") or 0)))
    out["candidates"] = rows
    out["multi_cue"] = {"core_count": cues.core_count, "has_pe_core": cues.has_pe_core,
                        "compatible_sections": list(cues.compatible_sections), "print_read": cues.print_read}
    return out
