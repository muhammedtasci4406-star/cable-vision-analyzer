"""SQLite kablo katalog veritabanı.

Kurallar (kullanıcı isteği, 27.11.2026):
* Her ürün kaydı **üreticiye özeldir**. Aynı kablo kodu ve kesiti için tek bir
  "evrensel" dış çap tutulmaz; farklı üreticiler ayrı kayıttır.
* Üretici belgesinde bulunmayan alan boş (NULL) kalır ve ekranda/dışa aktarmada
  "VERİ YOK" olarak gösterilir. Hiçbir ölçü tahminle doldurulmaz.
* Bir kayıtta herhangi bir boyut değeri varsa üretici, üretici teknik dokümanı ve
  veri kaynağı alanları zorunludur (``CatalogDataError``).

Eşleştirme için kullanılan tolerans (``match_catalog``) katalog verisi değildir; bir
eşleştirme parametresidir ve test verileriyle doğrulanmalıdır.
"""

from __future__ import annotations

import csv
import datetime as _dt
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from catalog.cable_catalog import Catalog, CatalogEntry
from catalog.schema import (
    DIMENSION_FIELDS,
    FAMILIES,
    FIELD_LABELS,
    FIELD_NAMES,
    FIELD_TYPES,
    LABEL_TO_FIELD,
    SOURCE_FIELDS,
    VERI_YOK,
    DiameterKind,
    MainCategory,
    Verification,
)

SCHEMA_VERSION = 1
DATA_DIR = Path(__file__).resolve().parent / "data"
SEED_DIR = DATA_DIR / "kaynakli"            # üretici föylerinden aktarılan CSV'ler (git'te)

DEFAULT_MATCH_REL_TOL = 0.05                # varsayım: yaklaşık dış çap ± %5
DEFAULT_MATCH_ABS_TOL_MM = 0.3              # en az ± 0,3 mm


class CatalogDataError(ValueError):
    pass


@dataclass(frozen=True)
class ProductRecord:
    data: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.data.get(key)

    @property
    def id(self) -> str:
        return self.data["id"]

    def display(self, key: str) -> str:
        v = self.data.get(key)
        if v is None or v == "":
            return VERI_YOK
        if FIELD_TYPES.get(key) == "real":
            return f"{v:g}".replace(".", ",")
        return str(v)


def _slug(text: str) -> str:
    s = text.upper().replace("²", "2").replace("×", "X").replace(",", "-")
    s = re.sub(r"[^A-Z0-9\-+]+", "_", s)
    return s.strip("_")


def make_id(manufacturer: str, family: str, construction: str, voltage: str = "") -> str:
    parts = [manufacturer, family, construction] + ([voltage] if voltage else [])
    return "_".join(_slug(p) for p in parts if p)


def _parse_number(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value) if kind == "int" else float(value)
    s = str(value).strip()
    if s == "" or s.upper() in (VERI_YOK, "VERI YOK", "-", "N/A"):
        return None
    s = s.replace(" ", "").replace(",", ".")
    try:
        return int(float(s)) if kind == "int" else float(s)
    except ValueError as exc:
        raise CatalogDataError(f"Sayı değil: {value!r}") from exc


def normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Türkçe ya da İngilizce başlıklı bir satırı doğrulanmış kayda çevirir."""
    rec: dict[str, Any] = {}
    for k, v in raw.items():
        if k is None:
            continue
        key = LABEL_TO_FIELD.get(str(k).strip(), str(k).strip())
        if key not in FIELD_NAMES:
            continue
        kind = FIELD_TYPES[key]
        if kind in ("real", "int"):
            rec[key] = _parse_number(v, kind)
        else:
            s = "" if v is None else str(v).strip()
            rec[key] = None if s in ("", VERI_YOK) else s
    for name in FIELD_NAMES:
        rec.setdefault(name, None)

    if not rec["cable_name"] or not rec["family"] or not rec["main_category"]:
        raise CatalogDataError(f"Kablo adı, aile ve kategori zorunlu: {raw}")
    try:
        MainCategory(rec["main_category"])
    except ValueError as exc:
        raise CatalogDataError(f"Bilinmeyen kategori: {rec['main_category']}") from exc
    has_dims = any(rec[f] is not None for f in DIMENSION_FIELDS)
    if has_dims:
        missing = [FIELD_LABELS[f] for f in SOURCE_FIELDS if not rec[f]]
        if missing:
            raise CatalogDataError(
                f"{rec['cable_name']}: ölçü değeri var ama kaynak eksik ({', '.join(missing)}). "
                "Kaynaksız ölçü kataloğa kaydedilemez.")
    for f in DIMENSION_FIELDS:
        if rec[f] is not None and rec[f] <= 0:
            raise CatalogDataError(f"{rec['cable_name']}: {FIELD_LABELS[f]} pozitif olmalı")
    lo, hi, od = rec["outer_diameter_min_mm"], rec["outer_diameter_max_mm"], rec["outer_diameter_mm"]
    if lo is not None and hi is not None and lo > hi:
        raise CatalogDataError(f"{rec['cable_name']}: dış çap min > maks")
    if od is not None and lo is not None and hi is not None and not lo <= od <= hi:
        raise CatalogDataError(f"{rec['cable_name']}: dış çap min/maks aralığının dışında")
    if rec["outer_diameter_kind"]:
        DiameterKind(rec["outer_diameter_kind"])
    rec["verification"] = Verification(rec["verification"] or Verification.KAYNAKTAN_AKTARILDI).value
    if not rec["record_date"]:
        rec["record_date"] = _dt.date.today().isoformat()
    if not rec["id"]:
        rec["id"] = make_id(rec["manufacturer"] or "URETICISIZ", rec["family"],
                            rec["construction"] or rec["cable_name"], rec["rated_voltage"] or "")
    return rec


class CatalogDB:
    def __init__(self, path: str | os.PathLike[str] = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self._create()

    # ---- şema ----------------------------------------------------------
    def _create(self) -> None:
        cols = []
        for name in FIELD_NAMES:
            t = {"text": "TEXT", "real": "REAL", "int": "INTEGER"}[FIELD_TYPES[name]]
            cols.append(f"{name} {t}" + (" PRIMARY KEY" if name == "id" else ""))
        with self.conn:
            self.conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS family (code TEXT PRIMARY KEY, alt_names TEXT, "
                "main_category TEXT NOT NULL, sub_category TEXT, note TEXT)")
            self.conn.execute(f"CREATE TABLE IF NOT EXISTS product ({', '.join(cols)}, "
                              "FOREIGN KEY(family) REFERENCES family(code))")
            self.conn.execute("CREATE INDEX IF NOT EXISTS ix_product_od ON product(outer_diameter_mm)")
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
            self.conn.executemany(
                "INSERT OR IGNORE INTO family VALUES (?, ?, ?, ?, ?)",
                [(f.code, f.alt_names, f.main_category.value, f.sub_category, f.note) for f in FAMILIES])

    def close(self) -> None:
        self.conn.close()

    # ---- yazma ---------------------------------------------------------
    def upsert(self, raw: dict[str, Any]) -> str:
        rec = normalize_record(raw)
        fam = self.conn.execute("SELECT main_category FROM family WHERE code=?", (rec["family"],)).fetchone()
        if fam is None:
            raise CatalogDataError(f"Bilinmeyen aile: {rec['family']} (önce aile tanımlanmalı)")
        if fam["main_category"] != rec["main_category"]:
            raise CatalogDataError(f"{rec['cable_name']}: aile {rec['family']} '{fam['main_category']}' "
                                   f"kategorisinde, kayıt '{rec['main_category']}' diyor")
        q = f"INSERT OR REPLACE INTO product ({', '.join(FIELD_NAMES)}) VALUES ({', '.join('?' * len(FIELD_NAMES))})"
        with self.conn:
            self.conn.execute(q, [rec[n] for n in FIELD_NAMES])
        return rec["id"]

    def upsert_many(self, rows: Iterable[dict[str, Any]]) -> tuple[int, list[str]]:
        """Satırları ekler; hatalı satırlar atlanır ve satır numarasıyla raporlanır."""
        ok, errors = 0, []
        for i, row in enumerate(rows, start=2):        # 1. satır başlık
            try:
                self.upsert(row)
                ok += 1
            except CatalogDataError as exc:
                errors.append(f"Satır {i}: {exc}")
        return ok, errors

    def delete(self, product_id: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM product WHERE id=?", (product_id,))

    # ---- okuma ---------------------------------------------------------
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM product").fetchone()[0]

    def get(self, product_id: str) -> ProductRecord | None:
        r = self.conn.execute("SELECT * FROM product WHERE id=?", (product_id,)).fetchone()
        return ProductRecord(dict(r)) if r else None

    def products(self, main_category: str | None = None, manufacturer: str | None = None,
                 family: str | None = None) -> list[ProductRecord]:
        q, args = "SELECT * FROM product WHERE 1=1", []
        for col, val in (("main_category", main_category), ("manufacturer", manufacturer), ("family", family)):
            if val:
                q += f" AND {col}=?"
                args.append(val)
        q += " ORDER BY main_category, family, manufacturer, outer_diameter_mm"
        return [ProductRecord(dict(r)) for r in self.conn.execute(q, args)]

    def families(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM family ORDER BY main_category, code")]

    def manufacturers(self) -> list[str]:
        return [r[0] for r in self.conn.execute(
            "SELECT DISTINCT manufacturer FROM product WHERE manufacturer IS NOT NULL ORDER BY 1")]

    def coverage(self) -> list[dict[str, Any]]:
        """Her aile için kaç kaynaklı kayıt olduğu (eksik aileleri görmek için)."""
        q = ("SELECT f.code, f.main_category, COUNT(p.id) AS n, "
             "COUNT(DISTINCT p.manufacturer) AS n_manufacturers FROM family f "
             "LEFT JOIN product p ON p.family=f.code GROUP BY f.code ORDER BY f.main_category, f.code")
        return [dict(r) for r in self.conn.execute(q)]

    # ---- eşleştirme kataloğu --------------------------------------------
    def match_catalog(self, rel_tol: float = DEFAULT_MATCH_REL_TOL,
                      abs_tol_mm: float = DEFAULT_MATCH_ABS_TOL_MM) -> Catalog:
        """Dış çapı olan kayıtları ölçümle karşılaştırılabilir ``Catalog`` nesnesine çevirir.

        Üretici min/maks veriyorsa o aralık kullanılır. Yalnızca yaklaşık/nominal
        değer varsa aralık ``değer ± max(rel_tol·değer, abs_tol_mm)`` olur; bu bir
        eşleştirme varsayımıdır ve ``range_source`` alanında açıkça yazılır.
        """
        entries = []
        for p in self.products():
            od, lo, hi = p["outer_diameter_mm"], p["outer_diameter_min_mm"], p["outer_diameter_max_mm"]
            if od is None and (lo is None or hi is None):
                continue
            if lo is not None and hi is not None:
                nominal = od if od is not None else (lo + hi) / 2
                src = "Üretici min/maks aralığı"
            else:
                tol = max(rel_tol * od, abs_tol_mm)
                nominal, lo, hi = od, od - tol, od + tol
                src = (f"Üretici yaklaşık değeri ± {tol:.2f} mm (eşleştirme varsayımı: "
                       f"±%{rel_tol * 100:g}, en az {abs_tol_mm:g} mm; test verisiyle doğrulanmalı)")
            entries.append(CatalogEntry(
                id=p.id, family=p["family"],
                designation=f"{p['cable_name']} ({p['manufacturer']})" if p["manufacturer"] else p["cable_name"],
                construction=p["construction"] or "", description=p["notes"] or "",
                standard=p["standard"] or "", voltage=p["rated_voltage"] or "",
                category=p["main_category"], outer_diameter_nominal_mm=nominal,
                outer_diameter_min_mm=lo, outer_diameter_max_mm=hi, range_source=src,
                verified=p["verification"] != Verification.KAYNAKTAN_AKTARILDI.value,
                manufacturer=p["manufacturer"] or "", source=p["data_source"] or "",
                core_count=p["core_count"], cross_section_mm2=p["cross_section_mm2"]))
        return Catalog(
            name="Kaynaklı kablo kataloğu (SQLite)", version=f"şema {SCHEMA_VERSION}",
            disclaimer=("Yalnızca üretici belgesinden aktarılan kayıtlar. Katalog henüz eksiklidir; "
                        "listede olmayan aile veya üretici 'yok' anlamına gelmez. Dış çap eşleşmesi "
                        "kablo tipini kanıtlamaz; kesin ürün doğrulaması için fiziksel ölçüm gerekir."),
            entries=tuple(entries))

    # ---- içe / dışa aktarma ---------------------------------------------
    def export_csv(self, path: str | os.PathLike[str]) -> Path:
        """Excel'de açılabilen CSV (UTF-8 BOM, ';' ayraçlı, Türkçe başlıklar, boş alan = VERİ YOK)."""
        path = Path(path)
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow([FIELD_LABELS[n] for n in FIELD_NAMES])
            for p in self.products():
                w.writerow([p.display(n) for n in FIELD_NAMES])
        return path

    def import_csv(self, path: str | os.PathLike[str]) -> tuple[int, list[str]]:
        path = Path(path)
        text = path.read_text(encoding="utf-8-sig")
        delim = ";" if text.splitlines()[0].count(";") >= text.splitlines()[0].count(",") else ","
        rows = list(csv.DictReader(text.splitlines(), delimiter=delim))
        return self.upsert_many(rows)

    def export_xlsx(self, path: str | os.PathLike[str]) -> Path:
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill
        except ImportError as exc:  # pragma: no cover - requirements'ta var
            raise CatalogDataError("Excel için openpyxl kurulu değil (pip install openpyxl)") from exc
        path = Path(path)
        wb = Workbook()
        ws = wb.active
        ws.title = "Katalog"
        ws.append([FIELD_LABELS[n] for n in FIELD_NAMES])
        for c in ws[1]:
            c.font = Font(bold=True)
        grey = PatternFill("solid", fgColor="EEEEEE")
        for p in self.products():
            ws.append([p[n] if p[n] is not None else VERI_YOK for n in FIELD_NAMES])
            for c in ws[ws.max_row]:
                if c.value == VERI_YOK:
                    c.fill = grey
        ws.freeze_panes = "B2"
        fam = wb.create_sheet("Aileler")
        fam.append(["Aile", "Alternatif adı", "Kategori", "Alt kategori", "Not"])
        for f in self.families():
            fam.append([f["code"], f["alt_names"], f["main_category"], f["sub_category"], f["note"]])
        wb.save(path)
        return path

    def import_xlsx(self, path: str | os.PathLike[str], sheet: str | None = None) -> tuple[int, list[str]]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover
            raise CatalogDataError("Excel için openpyxl kurulu değil (pip install openpyxl)") from exc
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb[sheet] if sheet else wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        header = [str(h).strip() if h is not None else None for h in next(it)]
        rows = [dict(zip(header, r)) for r in it if any(v is not None for v in r)]
        wb.close()
        return self.upsert_many(rows)

    def load_seed(self, seed_dir: str | os.PathLike[str] = SEED_DIR) -> tuple[int, list[str]]:
        total, errors = 0, []
        for p in sorted(Path(seed_dir).glob("*.csv")):
            n, e = self.import_csv(p)
            total += n
            errors += [f"{p.name}: {x}" for x in e]
        return total, errors


def open_default_db(path: str | os.PathLike[str]) -> CatalogDB:
    """Kullanıcı veritabanını açar; boşsa kaynaklı tohum verisini yükler."""
    db = CatalogDB(path)
    if db.count() == 0:
        db.load_seed()
    return db
