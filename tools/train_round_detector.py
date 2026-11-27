"""Yuvarlak nesne dedektörünü eğitir ve ONNX'e aktarır (isteğe bağlı, Faz 7 kapsamı).

Gereksinim: pip install -r requirements-ml.txt  (ultralytics)
Veri: uygulamada "Veri setine ekle" ile toplanan dataset/round_objects/

    python -m tools.train_round_detector --epochs 80

ÖNEMLİ: Aynı fiziksel nesnenin görüntüleri hem eğitimde hem doğrulamada
olmamalıdır (şartname Bölüm 11). Bu betik basitlik için tüm veriyi kullanır;
gerçek doğrulama için numune bazlı ayrı bir doğrulama klasörü oluşturun.
Az veriyle eğitilen model yalnızca aday önerir; ölçüm klasik yöntemle yapılır.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from config import PROJECT_ROOT


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "round_objects" / "data.yaml")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--base", default="yolov8n.pt")
    a = p.parse_args()
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics kurulu değil: pip install -r requirements-ml.txt")
        return 1
    n = len(list((a.data.parent / "images").glob("*.png")))
    if n < 50:
        print(f"Uyarı: yalnızca {n} görüntü var; anlamlı bir model için yüzlerce çeşitli görüntü gerekir.")
    model = YOLO(a.base)
    model.train(data=str(a.data), epochs=a.epochs, imgsz=640, single_cls=True)
    onnx = Path(model.export(format="onnx", imgsz=640, opset=12))
    target = PROJECT_ROOT / "models" / "round_detector.onnx"
    shutil.copy(onnx, target)
    print(f"Model kaydedildi: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
