"""İletken sınıfı (IEC 60228) ve uç donanımı uyarısı (v0.31).

Uyumlaştırılmış kablo kodunda (CENELEC HD 361) son harf iletken yapısını söyler: -U som yuvarlak (sınıf 1),
-R çok telli yuvarlak (sınıf 2), -K sabit tesis için esnek (sınıf 5), -F esnek (sınıf 5), -H çok esnek
(sınıf 6). Türk/VDE adlarında (NYM, NYY ...) kesit yanındaki RE/RM/SE/SM eki: RE som yuvarlak (sınıf 1),
RM çok telli yuvarlak (sınıf 2), SE/SM sektör som/çok telli. Kaynak: HD 361 kod sistemi ve VDE iletken
kısaltmaları (genel bilgi; 17.12.2026 itibarıyla programda doğrulama belgesi bağlantısı yok — bu yüzden sonuç
"kod adından" diye işaretlenir).

Kameradan: uç kesitte tek tel → sınıf 1; çok tel → sınıf 2 veya 5/6 (tel çapı ölçülmeden ayrılamaz).
Esnek (sınıf 5/6) iletken vidalı klemense bağlanırken uç yüksüğü (DIN 46228) ya da uygun pabuç kullanılması
önerilir; bu, üretici montaj kılavuzlarındaki genel uygulamadır ve rapora UYARI olarak yazılır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HD361 = re.compile(r"-(U|R|K|F|H)\b", re.IGNORECASE)
_SUFFIX = re.compile(r"\b(RE|RM|SE|SM)\b", re.IGNORECASE)
CLASS_TR = {1: "Sınıf 1 (som)", 2: "Sınıf 2 (çok telli)", 5: "Sınıf 5 (esnek)", 6: "Sınıf 6 (çok esnek)"}
FERRULE_NOTE = ("Esnek (sınıf 5/6) iletken: vidalı klemens bağlantısında uç yüksüğü (DIN 46228) veya uygun "
                "pabuç kullanın.")


@dataclass(frozen=True)
class ConductorClass:
    classes: tuple[int, ...]           # olası sınıflar
    basis: str                         # "KOD_ADI" | "KAMERA" | "KOD_VE_KAMERA" | "YOK"
    note: str
    ferrule_warning: bool

    def text_tr(self) -> str:
        if not self.classes:
            return "İletken sınıfı: VERİ YOK — " + self.note
        t = "İletken sınıfı: " + " veya ".join(CLASS_TR[c] for c in self.classes) + f" ({self.note})"
        if self.ferrule_warning:
            t += ". " + FERRULE_NOTE
        return t


def from_designation(name: str | None) -> tuple[int, ...]:
    if not name:
        return ()
    m = _HD361.search(name)
    if m:
        return {"U": (1,), "R": (2,), "K": (5,), "F": (5,), "H": (6,)}[m.group(1).upper()]
    m = _SUFFIX.search(name)
    if m:
        return {"RE": (1,), "SE": (1,), "RM": (2,), "SM": (2,)}[m.group(1).upper()]
    return ()


def conductor_class(designation: str | None, camera_kind: str | None) -> ConductorClass:
    """``camera_kind``: cross_section.conductor yapı türü ("DOLU", "TELLI", "TELLI_DUZENSIZ", "INCE_TELLI_OLASI",
    "BELIRSIZ") ya da None."""
    by_name = from_designation(designation)
    by_cam: tuple[int, ...] = {"DOLU": (1,), "TEK_TEL": (1,), "TELLI": (2, 5, 6), "TELLI_DUZENSIZ": (5, 6),
                               "INCE_TELLI_OLASI": (5, 6)}.get(camera_kind or "", ())
    if by_name and by_cam:
        both = tuple(c for c in by_name if c in by_cam)
        if both:
            cls, basis, note = both, "KOD_VE_KAMERA", "kod adı ve kamera uyumlu"
        else:
            cls, basis = by_name, "KOD_ADI"
            note = (f"kod adı sınıf {by_name[0]} diyor, kamera {'tek tel' if by_cam == (1,) else 'çok tel'} gördü: "
                    "kontrol edin")
    elif by_name:
        cls, basis, note = by_name, "KOD_ADI", "kod adından"
    elif by_cam:
        cls, basis = by_cam, "KAMERA"
        note = "uç kesitten" + ("; tel çapı ölçülmeden sınıf 2 ile 5/6 ayrılamaz" if len(by_cam) > 1 else "")
    else:
        return ConductorClass((), "YOK", "kod adında sınıf eki yok ve uç kesit analizi yapılmadı", False)
    return ConductorClass(cls, basis, note, any(c in (5, 6) for c in cls) and all(c in (5, 6) for c in cls))
