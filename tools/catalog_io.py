"""Katalog içe / dışa aktarma (komut satırı). Arayüzdeki Katalog sekmesi CSV/Excel'i zaten destekler.

    python -m tools.catalog_io results\\kablo_katalogu.sqlite --disari katalog.json
    python -m tools.catalog_io results\\kablo_katalogu.sqlite --iceri yeni_kayitlar.csv
    python -m tools.catalog_io results\\kablo_katalogu.sqlite --kapsama

Biçim dosya uzantısından anlaşılır: .json, .csv, .xlsx. Hatalı satırlar atlanır ve satır numarasıyla yazılır
(çıkış kodu 2). Eski (şema 1) veritabanı açılınca yeni sütunlar eklenir; önce ``.v1.bak`` yedeği alınır.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catalog.catalog_db import CatalogDataError, CatalogDB  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("veritabani")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--disari", metavar="DOSYA")
    g.add_argument("--iceri", metavar="DOSYA")
    g.add_argument("--kapsama", action="store_true", help="aile başına kayıt sayısı")
    a = ap.parse_args(argv)
    db = CatalogDB(a.veritabani)
    try:
        if a.kapsama:
            for r in db.coverage():
                print(f"{r['main_category']:15s} {r['code']:15s} {r['n']:4d} kayıt, {r['n_manufacturers']} üretici")
            return 0
        path = Path(a.disari or a.iceri)
        ext = path.suffix.lower()
        if ext not in (".json", ".csv", ".xlsx"):
            print("Uzantı .json, .csv veya .xlsx olmalı")
            return 1
        if a.disari:
            getattr(db, f"export_{ext[1:]}")(path)
            print(f"{db.count()} kayıt → {path}")
            return 0
        try:
            n, errors = getattr(db, f"import_{ext[1:]}")(path)
        except CatalogDataError as exc:
            print(f"İçe aktarılamadı: {exc}")
            return 1
        print(f"{n} kayıt eklendi/güncellendi, {len(errors)} satır atlandı")
        for e in errors:
            print("  ", e)
        return 2 if errors else 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
