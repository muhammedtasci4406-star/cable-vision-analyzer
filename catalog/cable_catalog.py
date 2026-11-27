"""Eşleştirme için kullanılan katalog veri türleri ve eski JSON okuyucu.

Uygulamanın asıl kataloğu SQLite veritabanıdır (``catalog/catalog_db.py``); bu
modüldeki ``Catalog``/``CatalogEntry`` türleri ölçüm-katalog karşılaştırmasında
kullanılır ve ``CatalogDB.match_catalog()`` ile üretilir.

ARŞİV: ``catalog/data/arsiv/kablo_katalogu_tr_HAFIZADAN_KAYNAKSIZ.json`` hafızadan
derlenmiş, kaynaksız 102 kayıttır. Kullanıcının "tahmini değer gerçek katalog verisi
gibi kaydedilmez" kuralı (27.11.2026) nedeniyle uygulamada KULLANILMAZ; yalnızca
geçmiş kaydı ve JSON okuyucunun testleri için durur.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

LEGACY_CATALOG_PATH = Path(__file__).resolve().parent / "data" / "arsiv" / "kablo_katalogu_tr_HAFIZADAN_KAYNAKSIZ.json"
DEFAULT_CATALOG_PATH = LEGACY_CATALOG_PATH   # geriye uyumluluk (yalnız testler)


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    family: str
    designation: str
    construction: str
    description: str
    standard: str
    voltage: str
    category: str
    outer_diameter_nominal_mm: float
    outer_diameter_min_mm: float
    outer_diameter_max_mm: float
    range_source: str
    verified: bool
    manufacturer: str = ""
    source: str = ""
    core_count: int | None = None            # kaynaklı kayıtta varsa (yoksa None = VERİ YOK)
    cross_section_mm2: float | None = None


@dataclass(frozen=True)
class Catalog:
    name: str
    version: str
    disclaimer: str
    entries: tuple[CatalogEntry, ...]

    def get(self, entry_id: str) -> CatalogEntry | None:
        return next((e for e in self.entries if e.id == entry_id), None)


def load_catalog(path: str | os.PathLike[str] | None = None) -> Catalog:
    path = Path(path) if path else DEFAULT_CATALOG_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogError(f"Katalog dosyası okunamadı: {path} ({exc})") from exc
    entries = []
    seen: set[str] = set()
    for i, item in enumerate(raw.get("entries", [])):
        try:
            e = CatalogEntry(**item)
        except TypeError as exc:
            raise CatalogError(f"Katalog girişi {i} hatalı: {exc}") from exc
        if e.id in seen:
            raise CatalogError(f"Yinelenen katalog kimliği: {e.id}")
        seen.add(e.id)
        if not (0 < e.outer_diameter_min_mm <= e.outer_diameter_nominal_mm <= e.outer_diameter_max_mm):
            raise CatalogError(f"{e.id}: dış çap aralığı tutarsız (min ≤ nominal ≤ maks olmalı)")
        entries.append(e)
    if not entries:
        raise CatalogError("Katalogda giriş yok")
    return Catalog(raw.get("catalog_name", ""), raw.get("version", ""), raw.get("disclaimer", ""),
                   tuple(entries))


def export_csv(catalog: Catalog, path: str | os.PathLike[str]) -> Path:
    """Excel'de açmak için CSV (UTF-8 BOM, noktalı virgül ayraçlı)."""
    path = Path(path)
    fields = list(asdict(catalog.entries[0]).keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter=";")
        w.writeheader()
        for e in catalog.entries:
            w.writerow(asdict(e))
    return path


