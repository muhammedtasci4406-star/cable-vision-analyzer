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
import json
import logging
import os
import shutil
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from catalog.cable_catalog import Catalog, CatalogEntry
from catalog.schema import (
    DIMENSION_FIELDS,
    FAMILIES,
    IEC_REFERENCE_MAX_CHARS,
    FIELD_LABELS,
    FIELD_NAMES,
    FIELD_TYPES,
    LABEL_TO_FIELD,
    SOURCE_FIELDS,
    VERI_YOK,
    DiameterKind,
    MainCategory,
    ScreenType,
    Verification,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2                          # v2 (Aşama 6): yapı alanları, IEC referansı, alan bazlı kaynak
JSON_FORMAT = "cable-vision-catalog"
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
            s = "" if v is None else (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else str(v).strip())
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
    _validate_v2(rec)
    rec["verification"] = Verification(rec["verification"] or Verification.KAYNAKTAN_AKTARILDI).value
    if not rec["record_date"]:
        rec["record_date"] = _dt.date.today().isoformat()
    if not rec["id"]:
        rec["id"] = make_id(rec["manufacturer"] or "URETICISIZ", rec["family"],
                            rec["construction"] or rec["cable_name"], rec["rated_voltage"] or "")
    return rec


def _validate_v2(rec: dict[str, Any]) -> None:
    name = rec["cable_name"]
    if rec["ovality_max_pct"] is not None and rec["ovality_max_pct"] >= 100:
        raise CatalogDataError(f"{name}: ovalite sınırı % cinsinden ve 100'den küçük olmalı")
    if rec["screen_type"]:
        try:
            rec["screen_type"] = ScreenType(rec["screen_type"]).value
        except ValueError as exc:
            raise CatalogDataError(f"{name}: ekran türü {[e.value for e in ScreenType]} içinden olmalı") from exc
    if rec["winding_type"]:
        from core.types import WindingClass

        try:
            rec["winding_type"] = WindingClass(rec["winding_type"]).value
        except ValueError as exc:
            raise CatalogDataError(f"{name}: sargı türü {[e.value for e in WindingClass]} içinden olmalı") from exc
    ref = rec["iec_reference"]
    if ref and len(ref) > IEC_REFERENCE_MAX_CHARS:
        raise CatalogDataError(f"{name}: IEC referansı yalnızca belge ve madde numarası olmalı "
                               f"(≤ {IEC_REFERENCE_MAX_CHARS} karakter); standart metni kataloğa kopyalanmaz")
    fs = rec["field_sources"]
    if fs:
        try:
            d = json.loads(fs) if isinstance(fs, str) else fs
        except ValueError as exc:
            raise CatalogDataError(f"{name}: alan bazlı kaynaklar geçerli JSON değil") from exc
        if not isinstance(d, dict) or not all(k in FIELD_NAMES and isinstance(v, str) and v.strip()
                                              for k, v in d.items()):
            raise CatalogDataError(f"{name}: alan bazlı kaynaklar {{alan_adı: kaynak}} biçiminde olmalı")
        rec["field_sources"] = json.dumps(d, ensure_ascii=False, sort_keys=True)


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
        self._migrate()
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

    def _migrate(self) -> None:
        """Eski şemalı veritabanına yeni sütunları ekler (veri silinmez). Dosya veritabanında önce
        ``<ad>.v<eski>.bak`` yedeği alınır."""
        has_product = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='product'").fetchone()
        if not has_product:
            return
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(product)")}
        missing = [n for n in FIELD_NAMES if n not in cols]
        if not missing:
            return
        old = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        old_v = old["value"] if old else "?"
        if self.path != ":memory:":
            bak = Path(f"{self.path}.v{old_v}.bak")
            if not bak.exists():
                self.conn.commit()
                shutil.copy2(self.path, bak)
                log.info("Katalog şeması %s → %s: yedek %s", old_v, SCHEMA_VERSION, bak)
        with self.conn:
            for n in missing:
                t = {"text": "TEXT", "real": "REAL", "int": "INTEGER"}[FIELD_TYPES[n]]
                self.conn.execute(f"ALTER TABLE product ADD COLUMN {n} {t}")
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('migrated_from', ?)", (str(old_v),))

    def schema_version(self) -> int:
        r = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return int(r["value"]) if r else 0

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
                manufacturer=p["manufacturer"] or "",
                source="; ".join(x for x in (p["manufacturer_doc"], p["data_source"]) if x),   # v0.28: belge + sayfa önce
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

    def export_json(self, path: str | os.PathLike[str]) -> Path:
        """Makine okunur dışa aktarım: boş alan ``null`` (CSV'deki "VERİ YOK" yerine)."""
        path = Path(path)
        products = []
        for p in self.products():
            d = dict(p.data)
            if d.get("field_sources"):
                d["field_sources"] = json.loads(d["field_sources"])
            products.append(d)
        doc = {"format": JSON_FORMAT, "schema_version": SCHEMA_VERSION,
               "exported": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "note": "Yalnızca kaynaklı kayıtlar. null = kaynakta veri yok (VERİ YOK).",
               "fields": {n: {"label": FIELD_LABELS[n], "type": FIELD_TYPES[n]} for n in FIELD_NAMES},
               "families": self.families(), "products": products}
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    def import_json(self, path: str | os.PathLike[str]) -> tuple[int, list[str]]:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("format") != JSON_FORMAT:
            raise CatalogDataError(f"Bu bir katalog JSON dosyası değil (format ≠ {JSON_FORMAT})")
        v = int(doc.get("schema_version", 0))
        if v < 1 or v > SCHEMA_VERSION:
            raise CatalogDataError(f"Desteklenmeyen şema sürümü {v} (bu program ≤ {SCHEMA_VERSION})")
        known = {f["code"] for f in self.families()}
        for f in doc.get("families", []):
            if f.get("code") not in known:
                try:
                    cat = MainCategory(f["main_category"]).value
                except (KeyError, ValueError) as exc:
                    raise CatalogDataError(f"Aile {f.get('code')}: geçersiz kategori") from exc
                with self.conn:
                    self.conn.execute("INSERT INTO family VALUES (?, ?, ?, ?, ?)",
                                      (f["code"], f.get("alt_names", ""), cat, f.get("sub_category", ""),
                                       f.get("note", "")))
        return self.upsert_many(doc.get("products", []))

    def load_seed(self, seed_dir: str | os.PathLike[str] = SEED_DIR) -> tuple[int, list[str]]:
        total, errors = 0, []
        for p in sorted(Path(seed_dir).glob("*.csv")):
            n, e = self.import_csv(p)
            total += n
            errors += [f"{p.name}: {x}" for x in e]
            self._mark_seed(p)
        return total, errors

    # ---- v0.28: yeni tohum dosyalarını mevcut veritabanına ekleme --------
    def _mark_seed(self, p: Path) -> None:
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"seed:{p.name}", _file_sha(p)))

    def seed_status(self, seed_dir: str | os.PathLike[str] = SEED_DIR) -> dict[str, bool]:
        """Her tohum dosyası için bu veritabanına işlenip işlenmediği."""
        done = {r["key"][5:] for r in self.conn.execute("SELECT key FROM meta WHERE key LIKE 'seed:%'")}
        return {p.name: p.name in done for p in sorted(Path(seed_dir).glob("*.csv"))}

    def load_new_seeds(self, seed_dir: str | os.PathLike[str] = SEED_DIR) -> tuple[int, list[str]]:
        """Bu veritabanına henüz işlenmemiş tohum dosyalarındaki kayıtları ekler.

        Kullanıcının düzenlediği ya da sildiği kayıtlar korunur: aynı kimlikli kayıt varsa
        dokunulmaz; dosya bir kez işlendikten sonra (``meta`` tablosunda ``seed:<ad>``) bir daha
        okunmaz. Böylece program güncellemesiyle gelen yeni kaynaklı veriler eski kurulumlara da ulaşır.
        """
        total, errors = 0, []
        status = self.seed_status(seed_dir)
        for p in sorted(Path(seed_dir).glob("*.csv")):
            if status.get(p.name):
                continue
            with open(p, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter=";"))
            fresh = []
            for i, row in enumerate(rows, start=2):
                try:
                    rec = normalize_record(row)
                except CatalogDataError as exc:
                    errors.append(f"{p.name}: Satır {i}: {exc}")
                    continue
                if self.get(rec["id"]) is None:
                    fresh.append(row)
            n, e = self.upsert_many(fresh)
            total += n
            errors += [f"{p.name}: {x}" for x in e]
            self._mark_seed(p)
        return total, errors


def _file_sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def open_default_db(path: str | os.PathLike[str]) -> CatalogDB:
    """Kullanıcı veritabanını açar; boşsa kaynaklı tohum verisini yükler, doluysa yalnızca
    daha önce işlenmemiş yeni tohum dosyalarını ekler (v0.28)."""
    db = CatalogDB(path)
    if db.count() == 0:
        db.load_seed()
    else:
        n, errs = db.load_new_seeds()
        if n or errs:
            log.info("Katalog: yeni tohum dosyalarından %d kayıt eklendi (%d hata)", n, len(errs))
    return db
