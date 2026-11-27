"""Kablo kılıf baskısı metnini çözümleme ve katalogla eşleştirme (OCR motorundan bağımsız).

Örnek baskı: ``HES KABLO N2XY 4x16 mm² 0,6/1 kV TS IEC 60502-1 2025 0125 m``

OCR çıktısı gürültülüdür: boşluklar kaybolabilir (``HESKABL0N2XY4x16mm20.6/1kV``), O↔0 ve
I↔1 karışır, ``×`` yerine ``x`` gelir, ondalık ayraç ``.`` veya ``,`` olur. Çözümleyici bu
yüzden harf kodlarını O/0 ve I/1 farkını yok sayarak arar ve gerilimi bilinen sınıflar
listesinden doğrular. Çıkan her alan **okunan metindir**; ölçüm veya katalog verisi değildir.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from catalog.schema import FAMILIES, MV_VOLTAGE_CLASSES

# Baskıda sık görülen gerilim sınıfları (Uo/U, kV)
VOLTAGE_CLASSES = ("0,3/0,5", "0,45/0,75", "0,6/1", "1,8/3") + tuple(v.replace(" kV", "") for v in MV_VOLTAGE_CLASSES) + (
    "36/66", "64/110", "76/132", "87/154", "127/220", "220/380")

# Bilinen üretici adları (eşleştirme için yalnızca ad; teknik veri değildir)
KNOWN_MANUFACTURERS = ("HES Kablo", "Prysmian", "Türk Prysmian", "Nexans", "Öznur Kablo", "Erse Kablo",
                       "Demirer Kablo", "Lapp", "Helukabel", "Teknokablo", "Ünal Kablo", "Kablosan")

_LOOKALIKE = str.maketrans({"0": "O", "1": "I", "|": "I", "Ö": "O", "Ü": "U", "Ş": "S", "İ": "I", "Ç": "C",
                            "Ğ": "G"})


def _norm_letters(s: str) -> str:
    """Karşılaştırma anahtarı: büyük harf, boşluk/tire yok, 0→O, 1→I."""
    return re.sub(r"[\s\-_.·]", "", s.upper()).translate(_LOOKALIKE)


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _fmt(v: float) -> str:
    return (f"{v:g}").replace(".", ",")


@dataclass(frozen=True)
class PrintInfo:
    raw_text: str
    manufacturer: str | None = None
    family: str | None = None
    family_alias: str | None = None          # metinde görülen ad (ör. YXV)
    construction: str | None = None          # normalize: "4x16", "3x25+16"
    core_count: int | None = None
    cross_section_mm2: float | None = None
    voltage: str | None = None               # "0,6/1 kV"
    standard: str | None = None
    year: int | None = None
    meter_mark: int | None = None
    notes: tuple[str, ...] = ()

    @property
    def found_fields(self) -> int:
        return sum(v is not None for v in (self.manufacturer, self.family, self.construction, self.voltage))

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PrintMatch:
    id: str
    designation: str
    level: str          # "TAM" (üretici+aile+yapı), "AILE_YAPI", "AILE", "YAPI"
    reasons: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PrintReadResult:
    info: PrintInfo
    matches: tuple[PrintMatch, ...] = ()
    engine: str | None = None
    confidence: float | None = None          # OCR motorunun kendi skoru (olasılık değil)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def summary_tr(self) -> str:
        i = self.info
        if not i.raw_text:
            return "Baskı okunamadı" + (f": {self.warnings[-1]}" if self.warnings else "")
        parts = [f"Okunan metin: “{i.raw_text}”"]
        fields = [("Üretici", i.manufacturer), ("Aile", i.family + (f" ({i.family_alias})" if i.family_alias
                                                                    and i.family_alias != i.family else "")
                                               if i.family else None),
                  ("Yapı", i.construction), ("Gerilim", i.voltage), ("Standart", i.standard),
                  ("Yıl", i.year), ("Metre işareti", i.meter_mark)]
        parts.append(", ".join(f"{k}: {v}" for k, v in fields if v is not None) or "Tanınan alan yok")
        if self.matches:
            best = self.matches[0].level
            same = [m for m in self.matches if m.level == best]
            parts.append(f"Katalog ({best.replace('_', '+').lower()} eşleşmesi): "
                         + "; ".join(m.designation for m in same[:6]) + (" …" if len(same) > 6 else ""))
        else:
            parts.append("Katalogda bu baskıyla eşleşen kayıt yok (katalog eksik olabilir)")
        return "\n".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {"info": self.info.as_dict(), "matches": [m.as_dict() for m in self.matches[:20]],
                "engine": self.engine, "confidence": self.confidence, "warnings": list(self.warnings)}


_FAMILY_KEYS: list[tuple[str, str, str]] = []
for _f in FAMILIES:
    for _alias in (_f.code, *[a.strip() for a in _f.alt_names.split("/") if a.strip()]):
        if re.fullmatch(r"[A-Z0-9()\-\s]+", _alias.upper()) and len(_alias) >= 3:
            _FAMILY_KEYS.append((_norm_letters(_alias), _f.code, _alias))
_FAMILY_KEYS.sort(key=lambda k: -len(k[0]))

_CONSTR = re.compile(r"(?<![\d,.])(\d{1,2})\s*[xX×*Gg]\s*(\d{1,4}(?:[.,]\d{1,2})?)"
                     r"(?:\s*(?:/|\+)\s*(\d{1,4}(?:[.,]\d{1,2})?))?")
_VOLT = re.compile(r"(\d{1,3}(?:[.,]\d{1,2})?)\s*/\s*(\d{1,3}(?:[.,]\d{1,2})?)\s*[kK][vV]")
# Bölüm no. yıla yapışabilir ("60502-120250125m" → 60502-1 + 2025): yıl başlangıcını bölüme katma
_PART = r"-(?:\d{1,3}(?!\d)|\d(?=20[0-4]\d))"
_STD = re.compile(rf"(TS\s*(?:EN\s*|IEC\s*|HD\s*)?\d{{3,5}}(?:{_PART})*(?:\s*S\d)?|IEC\s*\d{{5}}(?:{_PART})*|"
                  rf"VDE\s*\d{{4}}(?:{_PART})*|HD\s*\d{{3}}(?:\s*S\d)?)", re.I)


def parse_print(text: str) -> PrintInfo:
    raw = " ".join(text.split())
    notes = []
    t = raw.replace("²", "2").replace("×", "x")
    # "mm2"/"mm²" birimi rakamlarla yapışabilir ("16mm20.6/1kV"): ayırıcıya çevir
    t = re.sub(r"(?i)mm\s*2", " ", t)
    t = re.sub(r"(?i)mm(?![a-z])", " ", t)
    up = t.upper()
    key = _norm_letters(up)

    # --- aile (en uzun kod önce)
    family = alias = None
    fam_span = None
    for k, code, al in _FAMILY_KEYS:
        pos = key.find(k)
        if pos >= 0:
            family, alias, fam_span = code, al, (pos, pos + len(k))
            break

    # --- üretici
    manufacturer = None
    for m in KNOWN_MANUFACTURERS:
        mk = _norm_letters(m)
        if mk in key or _norm_letters(m.split()[0]) in key and len(m.split()[0]) >= 3:
            manufacturer = m
            break

    # --- gerilim: bilinen sınıflarla doğrula (yapışık rakamlar: "20.6/1kV" → 0,6/1)
    voltage = None
    for vm in _VOLT.finditer(t):
        a, b = vm.group(1).replace(".", ","), vm.group(2).replace(".", ",")
        for vc in sorted(VOLTAGE_CLASSES, key=len, reverse=True):
            va, vb = vc.split("/")
            if b == vb and a.endswith(va):
                voltage = f"{vc} kV"
                if a != va:
                    notes.append(f"Gerilim '{a}/{b}' yapışık okundu; '{vc}' kabul edildi")
                break
        if voltage:
            # gerilimdeki "/" yapı sanılmasın; yapışık öndeki rakamlar (ör. ekran kesiti) kalsın
            cut = vm.start(1) + len(a) - len(voltage.split("/")[0])
            t = t[:cut] + " " + t[vm.end():]
            break
    if voltage is None:   # volt cinsinden: 300/500 V, 450/750 V
        vm = re.search(r"(?<!\d)(\d{3})\s*/\s*(\d{3,4})\s*V(?![a-zA-Z])", t)
        if vm:
            kv = f"{_fmt(int(vm.group(1)) / 1000)}/{_fmt(int(vm.group(2)) / 1000)}"
            if kv in VOLTAGE_CLASSES:
                voltage = f"{kv} kV"
                t = t[:vm.start()] + " " + t[vm.end():]
    mv = voltage is not None and voltage.split("/")[0] not in ("0,3", "0,45", "0,6", "1,8")
    fam_def = next((f for f in FAMILIES if f.code == family), None)
    if fam_def is not None and fam_def.main_category.value in ("ORTA_GERILIM", "YUKSEK_GERILIM"):
        mv = True

    # --- yapı: damar x kesit (+ nötr)
    construction = cores = section = None
    for cm in _CONSTR.finditer(t):
        n, s, extra = int(cm.group(1)), _num(cm.group(2)), cm.group(3)
        if not (1 <= n <= 61) or not (0.2 <= s <= 2500):
            continue
        if extra and mv and "/" in cm.group(0):
            # OG/YG: "1x150/25" → 25 mm² ekran kesiti, ayrı damar değil
            construction = f"{n}x{_fmt(s)}/{_fmt(_num(extra))}"
            cores = n
            notes.append("'/…' ekran kesiti olarak yorumlandı (OG/YG)")
        else:
            construction = f"{n}x{_fmt(s)}" + (f"+{_fmt(_num(extra))}" if extra else "")
            cores = n + (1 if extra else 0)
        section = s
        break

    std = None
    sm = _STD.search(t)
    if sm:
        std = re.sub(r"\s+", "", sm.group(1).upper())
        std = re.sub(r"^(TS)(EN|IEC|HD)?", lambda m: " ".join(g for g in m.groups() if g) + " ", std)
        std = re.sub(r"^(TS (?:EN |IEC |HD )?|IEC|VDE|HD)(?=\d)", r"\1 ", std)
        std = re.sub(r"\s+", " ", re.sub(r"(\d)(S\d)$", r"\1 \2", std)).strip()
        t = t[:sm.start()] + " " + t[sm.end():]          # standart numarası yıl/metre sanılmasın
    year = meter = None
    ym = re.search(r"(?<!\d)(20[0-4]\d)(\d{1,5})\s*[mM](?![a-zA-Z])\s*$", t.strip())
    if ym:   # yapışık yıl + metre: "20250125m"
        year, meter = int(ym.group(1)), int(ym.group(2))
        notes.append("Yıl ve metre işareti yapışık okundu")
    else:
        ym = re.search(r"(?<!\d)(20[0-4]\d)(?!\d)", t)
        if ym:
            year = int(ym.group(1))
        mm_ = re.search(r"(?<![\d,.])(\d{1,5})\s*[mM](?![a-zA-Z])\s*$", t.strip())
        if mm_:
            meter = int(mm_.group(1))
    if family is None:
        notes.append("Kablo ailesi kodu tanınmadı")
    return PrintInfo(raw, manufacturer, family, alias, construction, cores, section, voltage, std, year, meter,
                     tuple(notes))


def _norm_constr(s: str | None) -> str | None:
    if not s:
        return None
    s = s.upper().replace("×", "X").replace("G", "X").replace(" ", "").replace(".", ",")
    return s.replace("X", "x")


def match_print(info: PrintInfo, catalog) -> tuple[PrintMatch, ...]:
    """Okunan baskıyı katalog kayıtlarıyla eşleştirir (aile, yapı, üretici)."""
    if catalog is None:
        return ()
    out = []
    want_c = _norm_constr(info.construction)
    for e in catalog.entries:
        fam_ok = info.family is not None and e.family.upper() == info.family.upper()
        con_ok = want_c is not None and _norm_constr(e.construction) == want_c
        man_ok = info.manufacturer is not None and e.manufacturer and \
            _norm_letters(info.manufacturer.split()[0]) in _norm_letters(e.manufacturer)
        if fam_ok and con_ok and man_ok:
            level = "TAM"
        elif fam_ok and con_ok:
            level = "AILE_YAPI"
        elif fam_ok:
            level = "AILE"
        elif con_ok:
            level = "YAPI"
        else:
            continue
        reasons = tuple(r for r, ok in (("aile", fam_ok), ("yapı", con_ok), ("üretici", man_ok)) if ok)
        out.append(PrintMatch(e.id, e.designation, level, reasons))
    if info.family is not None and any(m.level != "YAPI" for m in out):
        out = [m for m in out if m.level != "YAPI"]
    elif info.family is not None:
        out = []          # aile okundu ama katalogda yok: başka ailenin aynı yapısı eşleşme sayılmaz
    order = {"TAM": 0, "AILE_YAPI": 1, "AILE": 2, "YAPI": 3}
    return tuple(sorted(out, key=lambda m: (order[m.level], m.designation)))
