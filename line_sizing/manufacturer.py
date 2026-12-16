"""Üretici veri sayfası değerleri: içe aktarma (CSV / Excel), saklama ve hesapta öncelik.

Kural: üretici verisi yalnız **kaynağı yazılı** satırlardan alınır. Bir ürün seçildiğinde:
* R20 ve X üretici değeri varsa onlar kullanılır (yoksa standart tablo / tipik değer).
* Akım değeri yalnız referans koşulları standart tablonun referansıyla aynıysa kullanılır
  (havada ortam 30 °C — solar tabloda 60 °C —, toprakta 20 °C, 2,5 K·m/W, yük faktörü 1,0). Aksi halde
  standart düzeltme katsayıları o değere uygulanamaz; değer kullanılmaz ve nedeni raporda yazılır.

Dosya biçimi (başlık satırı Türkçe, sıra önemsiz; ``kaynak`` zorunlu):
``uretici, urun, kablo_tipi, kesit_mm2, r20_ohm_km, x_ohm_km, yontem, yuklu_iletken, damar, akim_a,
referans_ortam_c, toprak_isil_direnc, yuk_faktoru, kaynak, belge_tarihi``
Qt içe aktarmaz.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from line_sizing.cable_types import find_type
from line_sizing.tables import METHOD_D, LineTables, load_tables

FILE_NAME = "hat_uretici_verisi.json"
COLUMNS = ("uretici", "urun", "kablo_tipi", "kesit_mm2", "r20_ohm_km", "x_ohm_km", "yontem", "yuklu_iletken",
           "damar", "akim_a", "referans_ortam_c", "toprak_isil_direnc", "yuk_faktoru", "kaynak", "belge_tarihi")
REQUIRED = ("uretici", "urun", "kablo_tipi", "kesit_mm2", "kaynak")
IEC_GROUND_REF = {"ground_c": 20.0, "soil": 2.5, "load_factor": 1.0}


class ManufacturerDataError(ValueError):
    pass


@dataclass
class AmpacityEntry:
    method: str
    loaded: int
    current_a: float
    ref_ambient_c: float | None
    cores: int | None = None
    ref_soil: float | None = None
    ref_load_factor: float | None = None


@dataclass
class ManufacturerRow:
    section_mm2: float
    r20_ohm_km: float | None = None
    x_ohm_km: float | None = None
    ampacity: list[AmpacityEntry] = field(default_factory=list)


@dataclass
class ManufacturerProduct:
    manufacturer: str
    product: str
    cable_type: str
    source: str
    doc_date: str = ""
    rows: dict[str, ManufacturerRow] = field(default_factory=dict)   # anahtar: f"{kesit:g}"

    @property
    def key(self) -> str:
        return f"{self.manufacturer} | {self.product}"

    @property
    def label(self) -> str:
        return f"{self.manufacturer} — {self.product} ({self.cable_type})"

    def row(self, section: float) -> ManufacturerRow | None:
        return self.rows.get(f"{float(section):g}")

    def sections(self) -> list[float]:
        return sorted(float(k) for k in self.rows)

    # ------------------------------------------------------------------ arama
    def r20(self, section: float) -> float | None:
        r = self.row(section)
        return r.r20_ohm_km if r else None

    def x(self, section: float) -> float | None:
        r = self.row(section)
        return r.x_ohm_km if r else None

    def ampacity(self, section: float, method: str, loaded: int, cores: int | None,
                 required_ref: dict) -> tuple[float | None, str]:
        """(değer, açıklama). Referans koşulları uymuyorsa değer None ve neden döner."""
        r = self.row(section)
        if r is None:
            return None, f"üretici verisinde {section:g} mm² yok"
        cands = [a for a in r.ampacity if a.method == method and a.loaded == loaded
                 and (a.cores is None or cores is None or a.cores == cores)]
        if not cands:
            return None, f"üretici verisinde {method}, {loaded} yüklü iletken için akım yok"
        a = cands[0]
        if method == METHOD_D:
            got = {"ground_c": a.ref_ambient_c, "soil": a.ref_soil, "load_factor": a.ref_load_factor}
        else:
            got = {"ambient_c": a.ref_ambient_c}
        diff = [f"{k} {got.get(k)} ≠ {v:g}" for k, v in required_ref.items()
                if got.get(k) is None or not math.isclose(float(got[k]), float(v))]
        if diff:
            return None, ("üretici akımının referans koşulları standart tablodan farklı (" + ", ".join(diff) +
                          "); standart düzeltme katsayıları uygulanamayacağı için kullanılmadı")
        return a.current_a, f"üretici: {self.label}, {method}, {loaded} yüklü → {a.current_a:g} A ({self.source})"


def required_reference(method: str, ref_ambient_air: float) -> dict:
    if method == METHOD_D:
        return dict(IEC_GROUND_REF)
    return {"ambient_c": ref_ambient_air}


# ---------------------------------------------------------------- içe aktarma
def _num(v, name: str, line: int, *, required: bool = False, integer: bool = False) -> float | int | None:
    if v is None or str(v).strip() == "":
        if required:
            raise ManufacturerDataError(f"Satır {line}: '{name}' boş olamaz.")
        return None
    try:
        x = float(str(v).strip().replace(",", "."))
    except ValueError:
        raise ManufacturerDataError(f"Satır {line}: '{name}' sayı değil ({v}).") from None
    if not math.isfinite(x) or x <= 0:
        raise ManufacturerDataError(f"Satır {line}: '{name}' sıfırdan büyük olmalı ({v}).")
    return int(round(x)) if integer else x


def products_from_rows(rows: list[dict], tables: LineTables | None = None) -> list[ManufacturerProduct]:
    """Sözlük satırlarından ürünleri kurar. Hatalı satır varsa hiçbiri alınmaz (hepsi ya da hiçbiri)."""
    tables = tables or load_tables()
    prods: dict[str, ManufacturerProduct] = {}
    for i, raw in enumerate(rows, start=2):
        r = {str(k).strip().lower(): ("" if v is None else str(v).strip()) for k, v in raw.items() if k is not None}
        if not any(r.values()):
            continue
        for k in REQUIRED:
            if not r.get(k):
                raise ManufacturerDataError(f"Satır {i}: '{k}' boş olamaz (kaynaksız üretici verisi alınmaz).")
        ct = find_type(r["kablo_tipi"], tables)
        if ct is None:
            raise ManufacturerDataError(f"Satır {i}: kablo tipi tanınmadı: {r['kablo_tipi']}")
        sec = _num(r["kesit_mm2"], "kesit_mm2", i, required=True)
        key = f"{r['uretici']} | {r['urun']}"
        p = prods.get(key)
        if p is None:
            p = prods[key] = ManufacturerProduct(r["uretici"], r["urun"], ct.id, r["kaynak"], r.get("belge_tarihi", ""))
        elif p.cable_type != ct.id:
            raise ManufacturerDataError(f"Satır {i}: aynı ürün iki farklı kablo tipiyle girilmiş.")
        row = p.rows.setdefault(f"{sec:g}", ManufacturerRow(sec))
        r20 = _num(r.get("r20_ohm_km"), "r20_ohm_km", i)
        x = _num(r.get("x_ohm_km"), "x_ohm_km", i)
        for name, val, cur in (("r20_ohm_km", r20, row.r20_ohm_km), ("x_ohm_km", x, row.x_ohm_km)):
            if val is not None and cur is not None and not math.isclose(val, cur):
                raise ManufacturerDataError(f"Satır {i}: {sec:g} mm² için '{name}' iki farklı değerle girilmiş.")
        row.r20_ohm_km = r20 if r20 is not None else row.r20_ohm_km
        row.x_ohm_km = x if x is not None else row.x_ohm_km
        amp = _num(r.get("akim_a"), "akim_a", i)
        if amp is not None:
            method = r.get("yontem", "").upper()
            if method not in ct.methods:
                raise ManufacturerDataError(f"Satır {i}: '{method}' yöntemi {ct.codes[0]} için tanımlı değil "
                                            f"({', '.join(ct.methods) or 'yok'}).")
            loaded = _num(r.get("yuklu_iletken"), "yuklu_iletken", i, required=True, integer=True)
            ref = _num(r.get("referans_ortam_c"), "referans_ortam_c", i, required=True)
            soil = _num(r.get("toprak_isil_direnc"), "toprak_isil_direnc", i, required=method == METHOD_D)
            lf = _num(r.get("yuk_faktoru"), "yuk_faktoru", i, required=method == METHOD_D)
            cores = _num(r.get("damar"), "damar", i, integer=True)
            row.ampacity.append(AmpacityEntry(method, loaded, amp, ref, cores, soil, lf))
        elif r20 is None and x is None:
            raise ManufacturerDataError(f"Satır {i}: R20, X veya akım değerinden en az biri girilmeli.")
    return list(prods.values())


def read_file(path: str | Path, tables: LineTables | None = None) -> list[ManufacturerProduct]:
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(p, read_only=True, data_only=True)
        try:
            it = wb.active.iter_rows(values_only=True)
            head = [str(h).strip().lower() if h is not None else None for h in next(it)]
            rows = [dict(zip(head, vals)) for vals in it]
        finally:
            wb.close()
    else:
        text = p.read_text(encoding="utf-8-sig")
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t") if text.strip() else csv.excel
        rows = list(csv.DictReader(text.splitlines(), dialect=dialect))
    if not rows:
        raise ManufacturerDataError("Dosyada veri satırı yok.")
    return products_from_rows(rows, tables)


def template_csv() -> str:
    """Boş şablon: yalnız başlık satırı (örnek değer verilmez; değerler üretici belgesinden girilir)."""
    return ";".join(COLUMNS) + "\n"


# --------------------------------------------------------------- saklama
def _to_json(p: ManufacturerProduct) -> dict:
    return asdict(p)


def _from_json(d: dict) -> ManufacturerProduct:
    rows = {}
    for k, r in d.get("rows", {}).items():
        rows[k] = ManufacturerRow(float(r["section_mm2"]), r.get("r20_ohm_km"), r.get("x_ohm_km"),
                                  [AmpacityEntry(**a) for a in r.get("ampacity", [])])
    return ManufacturerProduct(d["manufacturer"], d["product"], d["cable_type"], d["source"], d.get("doc_date", ""), rows)


class ManufacturerStore:
    """``results/hat_uretici_verisi.json`` dosyasındaki ürünler."""

    def __init__(self, results_dir: str | Path):
        self.path = Path(results_dir) / FILE_NAME
        self.products: dict[str, ManufacturerProduct] = {}
        self.load_error: str | None = None
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                for d in data.get("products", []):
                    p = _from_json(d)
                    self.products[p.key] = p
            except Exception as exc:          # bozuk dosya: veri kaybetmemek için üzerine yazılmaz
                self.load_error = f"{self.path.name} okunamadı: {exc}"

    def for_type(self, type_id: str) -> list[ManufacturerProduct]:
        return [p for p in self.products.values() if p.cable_type == type_id]

    def add(self, products: list[ManufacturerProduct]) -> None:
        for p in products:
            self.products[p.key] = p
        self.save()

    def remove(self, key: str) -> None:
        self.products.pop(key, None)
        self.save()

    def save(self) -> None:
        if self.load_error:
            raise ManufacturerDataError(f"{self.load_error}; dosya düzeltilmeden kayıt yapılmaz.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"products": [_to_json(p) for p in self.products.values()]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)
