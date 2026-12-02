"""Sargı (veya kusur) sınıflandırıcı eğitimi ve mimari karşılaştırması. torch + torchvision gerekir.

    python -m tools.train_classifier dataset --gorev winding_cls --mimari resnet18,mobilenet_v3_small \
        --epoch 30 --imgsz 224 --cikti egitim/karsilastirma_01 [--onegitimli] [--kaydet models/kayit]

Veri: ``dataset/metadata/images.csv`` (gorev, etiket, kaynak) + ``metadata/split.csv``
(``python -m tools.dataset_qc dataset --bol 0.3``). Test bölümü yalnızca GERÇEK görüntülerden oluşur.
``--onegitimli``: torchvision ImageNet ağırlıklarını indirir (internet gerekir; lisans meta'ya yazılır).
``--kaydet``: en iyi makro-F1'li mimari sürümlü model kaydına ADAY olarak eklenir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset_tools.tasks import TASKS  # noqa: E402
from training.config import TrainConfig  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("veri")
    ap.add_argument("--gorev", default="winding_cls", choices=[k for k, t in TASKS.items() if t.kind == "classify"])
    ap.add_argument("--mimari", default="resnet18,mobilenet_v3_small")
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--cihaz", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--onegitimli", action="store_true")
    ap.add_argument("--sentetiksiz", action="store_true", help="sentetik görüntüleri eğitimde de kullanma")
    ap.add_argument("--harici", action="append", default=[], help="izin verilen harici kaynak URL öneki")
    ap.add_argument("--cikti", default="egitim/karsilastirma")
    ap.add_argument("--kaydet", default=None, help="model kaydı kökü (ör. models/kayit)")
    a = ap.parse_args(argv)

    from training.classifier import (
        TrainingUnavailable,
        compare_architectures,
        items_from_dataset,
    )

    task = TASKS[a.gorev]
    cfg = TrainConfig(task=a.gorev, architecture="resnet18", epochs=a.epoch, batch_size=a.batch, learning_rate=a.lr,
                      imgsz=a.imgsz, seed=a.tohum, device=a.cihaz,
                      augmentation_policy="winding_cls" if a.gorev == "winding_cls" else "",
                      include_synthetic_in_train=not a.sentetiksiz, external_sources=a.harici)
    try:
        data = items_from_dataset(a.veri, cfg, list(task.classes))
    except ValueError as exc:
        print(f"Veri okunamadı: {exc}")
        return 1
    print(json.dumps(data.summary, ensure_ascii=False, indent=1))
    if not data.train or not data.test:
        print("Eğitim veya test bölümü boş: gerçek, numunesi girilmiş görüntü ekleyin")
        return 1
    try:
        rows = compare_architectures(cfg, data, a.cikti, [s.strip() for s in a.mimari.split(",") if s.strip()],
                                     pretrained=a.onegitimli,
                                     progress=lambda arch, e, m: print(arch, e, {k: round(v, 4) for k, v in m.items()}))
    except TrainingUnavailable as exc:
        print(exc)
        return 1
    print("\nmimari | doğruluk | makro-F1 | parametre | CPU ms")
    for r in rows:
        print(f"{r['arch']} | {r['accuracy']} | {r['macro_f1']} | {r['n_params']} | {r['cpu_latency_ms']}")
    if a.kaydet:
        from training.classifier import WEIGHT_LICENSE
        from training.registry import ModelRegistry

        best = max(rows, key=lambda r: r["macro_f1"] or -1)
        run = Path(a.cikti) / best["arch"]
        reg = ModelRegistry(a.kaydet)
        mv = reg.create(a.gorev, best["arch"], classes=list(task.classes), imgsz=a.imgsz,
                        training_data=str(Path(a.veri).resolve()), config_path=run / "config.json",
                        license_notes=WEIGHT_LICENSE[best["arch"]] if a.onegitimli else "rastgele başlangıç")
        qc = Path(a.veri) / "metadata" / "qc_raporu.json"
        qc_ok = bool(qc.exists() and json.loads(qc.read_text(encoding="utf-8")).get("ok_for_training"))
        mv = reg.finish_training(mv, run / "model.onnx", {"comparison": rows},
                                 dict(data.summary, qc_ok=qc_ok))
        print(f"Kaydedildi: {mv.path} (durum {mv.status})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
