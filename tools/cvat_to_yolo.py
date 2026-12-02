"""CVAT (CVAT for images 1.1 XML) veya COCO JSON etiketlerini görev bazlı YOLO etiketlerine dönüştürür.

Kullanım:
    python -m tools.cvat_to_yolo annotations.xml --gorev cable_seg --veri dataset [--maske] [--uzerine-yaz]
    python -m tools.cvat_to_yolo instances.json  --gorev section_seg --veri dataset --maske

Çıktı: dataset/annotated/labels/<görev>/*.txt (+ dataset/annotated/masks/<görev>/*.png).
Görüntüler dataset/annotated/images/ altında aynı dosya adıyla bulunmalı. Göreve ait olmayan etiketler
atlanır ve sayılarıyla raporlanır. Görevler: cable_seg, section_seg, winding_cls, defect_seg, defect_cls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_tools.cvat import convert, parse_coco, parse_cvat_xml  # noqa: E402
from dataset_tools.tasks import TASKS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("girdi", type=Path)
    ap.add_argument("--gorev", required=True, choices=sorted(TASKS))
    ap.add_argument("--veri", type=Path, default=Path("dataset"))
    ap.add_argument("--maske", action="store_true", help="anlamsal maske PNG'leri de yaz")
    ap.add_argument("--uzerine-yaz", action="store_true")
    a = ap.parse_args(argv)
    warnings: list[str] = []
    if a.girdi.suffix.lower() == ".json":
        anns, warnings = parse_coco(a.girdi)
    else:
        anns = parse_cvat_xml(a.girdi)
    labels = a.veri / "annotated" / "labels" / a.gorev
    masks = a.veri / "annotated" / "masks" / a.gorev if a.maske else None
    try:
        rep = convert(anns, a.gorev, labels, masks, overwrite=a.uzerine_yaz)
    except FileExistsError as exc:
        print(f"Durduruldu: {exc}")
        return 1
    rep.warnings = warnings + rep.warnings
    print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
