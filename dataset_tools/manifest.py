"""Görüntü / numune / referans ölçüm manifestleri (';' ayraçlı UTF-8 CSV).

Sütun adları ``validation/sablonlar`` ile uyumludur: ``numuneler.csv`` ve ``measurements.csv``
(= ``referans_olcumler.csv`` biçimi) doğrudan ``validation.dataset.load_validation_set`` ile okunabilir.
``images.csv``, ``goruntuler.csv``'nin üst kümesidir (ek alanlar: kaynak, görev, etiket, lisans, …).

Kaynak türleri: ``GERCEK`` (kullanıcının kamerası), ``SENTETIK`` (üretici/simülasyon),
``HARICI`` (indirilmiş veri seti; lisans + kaynak URL zorunlu).
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np

IMAGE_COLUMNS = ("goruntu_id", "numune_id", "dosya", "gorunus", "oturum", "konum", "kaynak", "gorev", "etiket",
                 "lisans", "kaynak_url", "sha256", "genislik", "yukseklik", "kamera", "isik", "notlar")
SAMPLE_COLUMNS = ("numune_id", "katalog_id", "aile", "uretici", "katalogda_var", "notlar")
MEASUREMENT_COLUMNS = ("numune_id", "nicelik", "deger", "alet", "cozunurluk", "tekrar", "olcen", "damar_no")

SOURCES = ("GERCEK", "SENTETIK", "HARICI")
VIEWS = ("YAN", "KESIT")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
TOP_SOURCE = {"raw": "GERCEK", "annotated": "GERCEK", "defects": "GERCEK", "synthetic": "SENTETIK",
              "external": "HARICI"}


def read_rows(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return [{k: (v or "") for k, v in r.items() if k is not None} for r in csv.DictReader(lines, delimiter=";")]


def write_rows(path: str | Path, rows: Iterable[dict[str, str]], columns: tuple[str, ...]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), delimiter=";", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    tmp.replace(path)


def write_csv_header(path: Path, columns: tuple[str, ...]) -> bool:
    """Dosya yoksa yalnızca başlığı yazar. Dönüş: yazıldı mı."""
    if path.exists():
        return False
    write_rows(path, [], columns)
    return True


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_image(path: str | Path) -> np.ndarray | None:
    """Unicode yol güvenli okuma; bozuk dosyada ``None`` (istisna değil)."""
    from core.errors import CvaError
    from core.image_io import load_image

    try:
        return load_image(path)
    except (CvaError, OSError, ValueError):
        return None


def iter_image_files(root: Path, subdirs: Iterable[str] = ("raw", "annotated/images", "defects", "synthetic",
                                                             "external")) -> list[Path]:
    out = []
    for sd in subdirs:
        d = root / sd
        if d.exists():
            out += [p for p in sorted(d.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return out


def infer_record(root: Path, path: Path) -> dict[str, str]:
    """Klasör konumundan çıkarılabilen alanlar (kaynak, görev, etiket önerisi). Numune/oturum ÇIKARILMAZ."""
    from dataset_tools.tasks import RAW_FOLDER_CLASS

    rel = path.relative_to(root).as_posix()
    parts = rel.split("/")
    rec = {"dosya": rel, "kaynak": TOP_SOURCE.get(parts[0], ""), "gorev": "", "etiket": "", "gorunus": ""}
    if parts[0] == "raw" and len(parts) > 2:
        if parts[1] == "cross_section":
            rec.update(gorunus="KESIT")
        else:
            rec.update(gorunus="YAN")
            if parts[1] in RAW_FOLDER_CLASS:
                rec.update(gorev="winding_cls", etiket=RAW_FOLDER_CLASS[parts[1]])
    elif parts[0] == "defects" and len(parts) > 2:
        rec.update(gorev="defect_cls", etiket=parts[1], gorunus="YAN")
    return rec


def register_new_images(root: str | Path) -> dict:
    """``dataset/`` altında manifestte olmayan görüntüleri ``images.csv``'ye ekler (sha256, boyut, çıkarılan
    alanlarla). Var olan satırlar değişmez. Numune/oturum boş bırakılır: kullanıcı doldurmalı (QC uyarır)."""
    root = Path(root)
    mpath = root / "metadata" / "images.csv"
    rows = read_rows(mpath)
    known = {r["dosya"] for r in rows}
    used_ids = {r["goruntu_id"] for r in rows}
    n = len(rows)
    added, unreadable = 0, []
    for p in iter_image_files(root):
        rel = p.relative_to(root).as_posix()
        if rel in known:
            continue
        rec = infer_record(root, p)
        img = read_image(p)
        if img is None:
            unreadable.append(rel)
        else:
            rec.update(genislik=str(img.shape[1]), yukseklik=str(img.shape[0]))
        n += 1
        gid = f"G{n:06d}"
        while gid in used_ids:
            n += 1
            gid = f"G{n:06d}"
        used_ids.add(gid)
        rec.update(goruntu_id=gid, sha256=sha256_file(p))
        rows.append(rec)
        added += 1
    if added:
        write_rows(mpath, rows, IMAGE_COLUMNS)
    return {"added": added, "total": len(rows), "unreadable": unreadable}
