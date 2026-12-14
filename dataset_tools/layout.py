"""``dataset/`` klasör yapısı ve ``metadata/dataset_info.json``.

Yapı oluşturulurken var olan hiçbir dosya silinmez, taşınmaz veya üzerine yazılmaz. Önceki sürümlerin
``dataset/round_objects`` (AI doğrulayıcı/dedektör etiketleri) klasörü olduğu gibi kalır.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from dataset_tools.manifest import IMAGE_COLUMNS, MEASUREMENT_COLUMNS, SAMPLE_COLUMNS, write_csv_header

LAYOUT_VERSION = 1

DIRS: tuple[str, ...] = (
    # gerçek ham görüntüler (yalnızca kullanıcının kamerası) — klasör = sargı sınıfı önerisi
    "raw/spiral", "raw/braided", "raw/parallel", "raw/parallel_ring", "raw/crossed", "raw/plain",
    "raw/twisted_pair", "raw/concentric", "raw/foil_shield", "raw/unknown", "raw/cross_section",
    # etiketli veri (CVAT'tan dönüştürülmüş): görev başına alt klasör images/labels/masks
    "annotated/images", "annotated/masks", "annotated/labels",
    # kusur verisi (anomali için normal; kusur sınıflandırması için türler)
    "defects/normal", "defects/scratch", "defects/deformation", "defects/broken_strand",
    "defects/insulation_damage", "defects/irregular_braid",
    "synthetic",            # simülasyon/sentetik üreticiler (simulation/yolo_dataset vb.)
    "external",             # harici veri setleri — kaynak + lisans zorunlu, OTOMATİK KARIŞTIRILMAZ
    "metadata",
)

README_TR = """# dataset/ — Cable Vision Analyzer veri klasörü

* raw/<sınıf>/       : kendi kameranızla çektiğiniz GERÇEK görüntüler. Her görüntü metadata/images.csv'de
                       numune_id ve oturum ile kayıtlı olmalı (bölme numune/oturum bazlıdır).
* annotated/         : CVAT'tan dönüştürülmüş etiketler (python -m tools.cvat_to_yolo).
* defects/normal     : kusursuz yüzey (anomali modeli yalnızca bunlarla eğitilir).
* defects/<tür>/     : kusur örnekleri (yalnızca test ve kusur sınıflandırması için).
* synthetic/         : sentetik/simülasyon verisi. Gerçek başarım ölçümünde KULLANILMAZ.
* external/          : harici veri (ör. MVTec AD). Lisans ve kaynak URL'si zorunlu; eğitim verisine
                       otomatik karıştırılmaz. MVTec AD: CC BY-NC-SA 4.0 (ticari olmayan).
* metadata/images.csv, numuneler.csv, measurements.csv : manifestler (';' ayraçlı, UTF-8).
* metadata/dataset_info.json : sürüm ve özet.

Kontrol: python -m tools.dataset_qc dataset
"""


def init_layout(root: str | Path) -> dict:
    """Yapıyı oluşturur; var olanlara dokunmaz. Dönüş: oluşturulan klasör/dosya listesi."""
    root = Path(root)
    created: list[str] = []
    for d in DIRS:
        p = root / d
        if not p.exists():
            p.mkdir(parents=True)
            created.append(d + "/")
    meta = root / "metadata"
    for name, cols in (("images.csv", IMAGE_COLUMNS), ("numuneler.csv", SAMPLE_COLUMNS),
                       ("measurements.csv", MEASUREMENT_COLUMNS)):
        if write_csv_header(meta / name, cols):
            created.append(f"metadata/{name}")
    info = meta / "dataset_info.json"
    if not info.exists():
        info.write_text(json.dumps({
            "layout_version": LAYOUT_VERSION,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "description": "Cable Vision Analyzer veri seti. Gerçek/sentetik/harici veri 'kaynak' alanıyla ayrılır.",
            "sources_policy": "Harici veri otomatik karıştırılmaz; her harici görüntü lisans ve kaynak URL'si taşır.",
            "external_sources": [],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        created.append("metadata/dataset_info.json")
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text(README_TR, encoding="utf-8")
        created.append("README.md")
    return {"root": str(root), "created": created}
