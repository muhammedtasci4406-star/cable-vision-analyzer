"""HD 308 S2 damar renk kodu: uç kesitte okunan damar renklerinden 3G / 3X, 4G / 4X, 5G / 5X (v0.31).

Kaynak (17.12.2026 okundu): Q Cables, "Core colours according to HD 308"
(https://qcables.nl/en/knowledge/core-colours-hd308): iki damar mavi+kahverengi; üç damar topraklı
mavi+kahverengi+yeşil/sarı, topraksız kahverengi+siyah+gri; dört damar topraklı kahverengi+siyah+gri+yeşil/sarı,
topraksız mavi+kahverengi+siyah+gri; beş damar topraklı mavi+kahverengi+siyah+gri+yeşil/sarı. Beş damar topraksız
(5X: mavi, kahverengi, siyah, gri, siyah) SAB Bröckskes "Color Code: HD 308" sayfasının arama özetinden alındı.
Altı ve üzeri damarda HD 308 tablosu yoktur (genelde numaralı siyah damarlar).

Renk okuma aydınlatmaya bağlıdır; dizi HD 308 ile uyuşmuyorsa sonuç "UYUŞMUYOR" olur ve kod yazılmaz. Qt içe
aktarmaz.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

GY = "yeşil-sarı"
HD308 = {
    (2, False): ("mavi", "kahverengi"),
    (3, True): ("mavi", "kahverengi", GY),
    (3, False): ("kahverengi", "siyah", "gri"),
    (4, True): ("kahverengi", "siyah", "gri", GY),
    (4, False): ("mavi", "kahverengi", "siyah", "gri"),
    (5, True): ("mavi", "kahverengi", "siyah", "gri", GY),
    (5, False): ("mavi", "kahverengi", "siyah", "gri", "siyah"),
}
SOURCE = ("HD 308 S2 renk dizileri: Q Cables 'Core colours according to HD 308' (2–5 damar); 5X: SAB Bröckskes "
          "'Color Code: HD 308' (arama özeti)")


def _norm(c: str | None) -> str | None:
    if not c:
        return None
    c = c.strip().lower().replace("yesil", "yeşil").replace("sari", "sarı").replace(" ", "-")
    if "yeşil" in c or "sarı" in c:
        return GY
    return c


@dataclass(frozen=True)
class CoreCode:
    status: str                    # "UYGUN" | "UYUSMUYOR" | "EKSIK" | "KAPSAM_DISI"
    code: str | None               # ör. "3G" (status UYGUN iken)
    n_cores: int
    has_pe: bool | None
    colors: tuple[str | None, ...]
    expected: tuple[str, ...] = ()
    note: str = ""

    def text_tr(self) -> str:
        if self.status == "UYGUN":
            return f"Damar renk kodu: {self.code} (HD 308 S2 ile uyumlu: {', '.join(self.expected)})"
        return f"Damar renk kodu: belirlenemedi — {self.note}"

    def as_dict(self) -> dict:
        return {"status": self.status, "code": self.code, "n_cores": self.n_cores, "has_pe": self.has_pe,
                "colors": list(self.colors), "expected": list(self.expected), "note": self.note}


def core_code(colors: list[str | None]) -> CoreCode:
    cols = tuple(_norm(c) for c in colors)
    n = len(cols)
    if n < 2 or n > 5:
        return CoreCode("KAPSAM_DISI", None, n, None, cols,
                        note="HD 308 S2 renk tablosu 2–5 damar içindir")
    if any(c is None for c in cols):
        return CoreCode("EKSIK", None, n, None, cols, note="bazı damarların rengi okunamadı")
    has_pe = GY in cols
    exp = HD308.get((n, has_pe))
    if exp is None:
        return CoreCode("UYUSMUYOR", None, n, has_pe, cols,
                        note=f"{n} damarlı kabloda {'yeşil-sarı damar' if has_pe else 'bu dizi'} HD 308'de yok")
    if Counter(cols) != Counter(exp):
        return CoreCode("UYUSMUYOR", None, n, has_pe, cols, exp,
                        note=f"okunan renkler ({', '.join(cols)}) HD 308 dizisiyle ({', '.join(exp)}) uyuşmuyor; "
                             "ışık rengi veya renk okuma hatası olabilir")
    return CoreCode("UYGUN", f"{n}{'G' if has_pe else 'X'}", n, has_pe, cols, exp)
