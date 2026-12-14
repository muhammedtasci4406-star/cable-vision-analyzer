"""YOLO11 (Ultralytics) modellerini sentetik simülasyon verisiyle eğitir ve ONNX'e aktarır.

Gerekenler (yalnızca eğitim için; uygulama bunlar olmadan çalışır):
    pip install torch            (CPU yeterli; GPU varsa otomatik kullanılır)
    pip install ultralytics>=8.3 onnx
    pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless
    (ultralytics GUI'li opencv-python çeker; PyQt5 ile çakışır, bu yüzden headless'e geri dönülür)

Örnekler:
    python -m tools.train_yolo --uret --seg --cls --builtin            # pakette gelen modelleri yeniden üret
    python -m tools.train_yolo --seg --model yolo11s-seg.pt --epochs 60 # daha büyük model (yavaş)
    python -m tools.train_yolo --seg --ek-veri dataset/yolo_seg_gercek  # kendi etiketli gerçek karelerinizle

Kendi gerçek karelerinizi eklemek için ``--ek-veri`` klasörü YOLO-seg biçiminde olmalı
(images/*.jpg + labels/*.txt, sınıflar: 0 kablo_yan, 1 kablo_uc, 2 damar).

Çıktı: ``--builtin`` ile ``ai/builtin/yolo_*_synthetic.onnx`` (+ .json), aksi halde ``models/yolo_*.onnx``.
Raporlanan başarım YALNIZCA sentetik doğrulama setindedir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _out_paths(name: str, builtin: bool) -> Path:
    if builtin:
        return ROOT / "ai" / "builtin" / f"{name}_synthetic.onnx"
    (ROOT / "models").mkdir(exist_ok=True)
    return ROOT / "models" / f"{name}.onnx"


def _merge_extra(seg_yaml: Path, extra: Path, work: Path) -> Path:
    """Gerçek karelerden oluşan ek veriyi eğitim listesine ekler (doğrulama sentetik kalır + gerçek ayrı raporlanır)."""
    imgs = sorted((extra / "images").glob("*.*"))
    lst = work / "train_list.txt"
    synth = sorted((seg_yaml.parent / "images" / "train").glob("*.jpg"))
    lst.write_text("\n".join(str(p) for p in synth + imgs), encoding="utf-8")
    y = seg_yaml.read_text(encoding="utf-8").replace("train: images/train", f"train: {lst.as_posix()}")
    out = work / "data_plus_real.yaml"
    out.write_text(y, encoding="utf-8")
    return out


def train_seg(args) -> dict:
    from ultralytics import YOLO

    from simulation.yolo_dataset import SEG_CLASSES, write_seg_dataset

    data = Path(args.veri) / "seg"
    yaml = data / "data.yaml"
    if args.uret or not yaml.exists():
        t = time.time()
        write_seg_dataset(data, args.n_seg, args.n_seg_val, workers=args.is_parcacigi,
                          size=(args.uret_genislik, args.uret_genislik * 3 // 4),
                          progress=lambda k, n: print(f"  veri {k}/{n}", flush=True))
        print(f"Segmentasyon verisi üretildi: {time.time() - t:.0f} s", flush=True)
    model_src = args.model
    if args.ek_veri:
        yaml = _merge_extra(yaml, Path(args.ek_veri), data)
        builtin_pt = ROOT / "ai" / "builtin" / "yolo_cable_seg_synthetic.pt"
        if args.model == "yolo11n-seg.pt" and builtin_pt.exists():
            model_src = str(builtin_pt)          # sentetik eğitilmiş modelden ince ayar
    model = YOLO(model_src)
    t0 = time.time()
    model.train(data=str(yaml), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, device=args.cihaz,
                workers=args.is_parcacigi, project=str(Path(args.veri) / "runs"), name="seg", exist_ok=True,
                patience=max(10, args.epochs // 3), plots=False, verbose=False, seed=0, deterministic=True,
                close_mosaic=max(1, args.epochs // 5), hsv_h=0.03, hsv_s=0.6, hsv_v=0.5, degrees=10.0,
                fliplr=0.5, flipud=0.2, scale=0.4, translate=0.15, mosaic=0.7, cache=args.cache)
    train_s = time.time() - t0
    best = Path(model.trainer.best)
    final = YOLO(str(best))
    m = final.val(data=str(yaml), imgsz=args.imgsz, batch=args.batch, device=args.cihaz, plots=False, verbose=False)
    metrics = {"box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
               "mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map),
               "per_class_mask_map50_95": {SEG_CLASSES[i]: float(v) for i, v in enumerate(m.seg.maps[:len(SEG_CLASSES)])}}
    onnx = Path(final.export(format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False))
    out = _out_paths("yolo_cable_seg", args.builtin)
    shutil.copyfile(onnx, out)
    shutil.copyfile(best, out.with_suffix(".pt"))
    meta = {"architecture": Path(args.model).stem, "initial_weights": Path(model_src).name, "task": "segment", "classes": SEG_CLASSES, "imgsz": args.imgsz,
            "training_data": "yalnızca sentetik" if not args.ek_veri else "sentetik + gerçek",
            "n_train_synthetic": args.n_seg, "n_val_synthetic": args.n_seg_val, "epochs": args.epochs,
            "train_seconds": round(train_s), "device": str(args.cihaz),
            "metrics_synthetic_val": metrics, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "warning": "Başarım yalnızca sentetik doğrulama setindedir; gerçek kamera başarımı değildir."}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return meta


def train_cls(args) -> dict:
    from ultralytics import YOLO

    from simulation.yolo_dataset import CLS_CLASSES, write_cls_dataset

    data = Path(args.veri) / "cls"
    if args.uret or not (data / "train").exists():
        t = time.time()
        write_cls_dataset(data, args.n_cls, args.n_cls_val, workers=args.is_parcacigi)
        print(f"Sınıflandırma verisi üretildi: {time.time() - t:.0f} s", flush=True)
    model = YOLO(args.cls_model)
    t0 = time.time()
    model.train(data=str(data), imgsz=224, epochs=args.cls_epochs, batch=64, device=args.cihaz,
                workers=args.is_parcacigi, project=str(Path(args.veri) / "runs"), name="cls", exist_ok=True,
                plots=False, verbose=False, seed=0, deterministic=True, fliplr=0.5, flipud=0.5,
                hsv_h=0.03, hsv_s=0.6, hsv_v=0.5, degrees=0.0, erasing=0.2)
    train_s = time.time() - t0
    best = Path(model.trainer.best)
    final = YOLO(str(best))
    m = final.val(data=str(data), imgsz=224, batch=64, device=args.cihaz, plots=False, verbose=False)
    names = [final.names[i] for i in range(len(final.names))]
    onnx = Path(final.export(format="onnx", imgsz=224, opset=12, simplify=True, dynamic=False))
    out = _out_paths("yolo_winding_cls", args.builtin)
    shutil.copyfile(onnx, out)
    shutil.copyfile(best, out.with_suffix(".pt"))
    meta = {"architecture": Path(args.cls_model).stem, "task": "classify", "classes": names, "imgsz": 224,
            "training_data": "yalnızca sentetik", "n_train_per_class": args.n_cls, "n_val_per_class": args.n_cls_val,
            "epochs": args.cls_epochs, "train_seconds": round(train_s),
            "metrics_synthetic_val": {"top1": float(m.top1), "top5": float(m.top5)},
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "warning": "Başarım yalnızca sentetik doğrulama setindedir; gerçek kamera başarımı değildir."}
    assert set(names) == set(CLS_CLASSES), names
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="YOLO11 sentetik eğitim (kablo segmentasyonu + sargı sınıflandırma)")
    p.add_argument("--seg", action="store_true", help="segmentasyon modelini eğit")
    p.add_argument("--cls", action="store_true", help="sargı sınıflandırıcıyı eğit")
    p.add_argument("--uret", action="store_true", help="sentetik veriyi yeniden üret")
    p.add_argument("--builtin", action="store_true", help="çıktıyı ai/builtin'e yaz (pakette gelen model)")
    p.add_argument("--veri", default=str(ROOT / "dataset" / "yolo_sim"))
    p.add_argument("--ek-veri", default=None, help="gerçek etiketli kareler (YOLO-seg klasörü)")
    p.add_argument("--model", default="yolo11n-seg.pt")
    p.add_argument("--cls-model", default="yolo11n-cls.pt")
    p.add_argument("--imgsz", type=int, default=480)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--cls-epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n-seg", type=int, default=4000)
    p.add_argument("--n-seg-val", type=int, default=500)
    p.add_argument("--n-cls", type=int, default=700)
    p.add_argument("--n-cls-val", type=int, default=120)
    p.add_argument("--uret-genislik", type=int, default=640)
    p.add_argument("--is-parcacigi", type=int, default=4)
    p.add_argument("--cihaz", default="cpu")
    p.add_argument("--cache", default="ram")
    args = p.parse_args(argv)
    if not (args.seg or args.cls):
        p.error("--seg ve/veya --cls seçin")
    if args.seg:
        train_seg(args)
    if args.cls:
        train_cls(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
