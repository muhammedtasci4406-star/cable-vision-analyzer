"""Görüntü sınıflandırıcı eğitimi ve mimari karşılaştırması (torchvision ResNet18 / MobileNetV3).

Bu modül yalnızca EĞİTİM içindir; uygulama çalışırken torch gerekmez. Çıktı ONNX'tir ve mevcut
``ai.yolo_runtime.YoloWindingClassifier`` ile aynı giriş sözleşmesini kullanır: RGB, 0–1, NCHW,
``imgsz×imgsz``; ImageNet normalizasyonu ve softmax ONNX grafiğinin İÇİNDEDİR. Böylece
``ModelRegistry.export_for_runtime`` ile ``models/yolo_winding_cls.onnx`` yerine konabilir.

Kurallar:
* Ön-eğitimli ağırlık (ImageNet) yalnızca açıkça istenirse kullanılır (``pretrained=True`` → torchvision
  indirir; ``pretrained="yol.pth"`` → yerel dosya). Ağırlık lisansı meta'ya yazılır.
* Test bölümü yalnızca GERÇEK görüntülerden oluşur; sentetik yalnızca eğitimde, harici veri yalnızca
  ``TrainConfig.external_sources`` ile açıkça izin verilirse eğitimde kullanılır.
* Eğitilmiş model ``ADAY`` olarak kaydedilir; ``DOGRULANDI`` ancak ``ModelRegistry.promote_validated``
  kurallarıyla verilir. Bu modül doğruluk iddiası üretmez, ölçülen metrikleri kaydeder.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dataset_tools.augment import augment
from dataset_tools.manifest import read_image, read_rows
from training.config import TrainConfig, resolve_device
from training.history import CheckpointTracker, EarlyStopping, TrainingHistory
from training.metrics import classification_report

log = logging.getLogger(__name__)

ARCHITECTURES = ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHT_LICENSE = {
    "resnet18": "torchvision ImageNet ağırlıkları (BSD-3-Clause kod; ImageNet veri kullanım koşulları geçerli)",
    "mobilenet_v3_small": "torchvision ImageNet ağırlıkları (BSD-3-Clause kod; ImageNet veri kullanım koşulları geçerli)",
    "mobilenet_v3_large": "torchvision ImageNet ağırlıkları (BSD-3-Clause kod; ImageNet veri kullanım koşulları geçerli)",
}


class TrainingUnavailable(RuntimeError):
    """torch / torchvision kurulu değil."""


def _torch():
    try:
        import torch
        import torchvision  # noqa: F401
    except ImportError as exc:                       # pragma: no cover - ortam bağımlı
        raise TrainingUnavailable("Eğitim için torch ve torchvision gerekli: pip install -r requirements-ml.txt") from exc
    return torch


# ---------------------------------------------------------------------------
# Veri
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    image: str | np.ndarray            # dosya yolu veya BGR dizi
    label: str
    source: str = "GERCEK"             # GERCEK | SENTETIK | HARICI
    sample_id: str = ""


@dataclass
class DataSplit:
    train: list[Item]
    test: list[Item]
    classes: list[str]
    summary: dict[str, Any] = field(default_factory=dict)


def _count(items: Sequence[Item], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        k = getattr(it, key)
        out[k] = out.get(k, 0) + 1
    return out


def items_from_dataset(root: str | Path, cfg: TrainConfig, classes: Sequence[str]) -> DataSplit:
    """``metadata/images.csv`` + ``metadata/split.csv`` (``tools.dataset_qc --bol``) → eğitim / test öğeleri."""
    root = Path(root)
    rows = [r for r in read_rows(root / "metadata" / "images.csv") if r.get("gorev") == cfg.task and r.get("etiket")]
    split = {r["numune_id"]: r["bolum"] for r in read_rows(root / "metadata" / "split.csv")}
    if not split:
        raise ValueError("metadata/split.csv yok veya boş: önce python -m tools.dataset_qc <kök> --bol 0.3")
    train, test, dropped = [], [], {"sinif_disi": 0, "bolmede_yok": 0, "harici_izinsiz": 0, "sentetik_test": 0,
                                    "sentetik_kapali": 0}
    for r in rows:
        lab, src, sid = r["etiket"], (r.get("kaynak") or "GERCEK"), (r.get("numune_id") or "").strip()
        if lab not in classes:
            dropped["sinif_disi"] += 1
            continue
        if src == "HARICI" and not any((r.get("kaynak_url") or "").startswith(s) for s in cfg.external_sources if s):
            dropped["harici_izinsiz"] += 1
            continue
        it = Item(str(root / r["dosya"]), lab, src, sid)
        part = split.get(sid)
        if src != "GERCEK":
            if part == "test":
                dropped["sentetik_test"] += 1          # test yalnızca gerçek
            elif src == "SENTETIK" and not cfg.include_synthetic_in_train:
                dropped["sentetik_kapali"] += 1
            else:
                train.append(it)
            continue
        if part == "egitim":
            train.append(it)
        elif part == "test":
            test.append(it)
        else:
            dropped["bolmede_yok"] += 1
    summary = {"train_sources": _count(train, "source"), "test_sources": _count(test, "source"),
               "n_train": len(train), "n_test": len(test), "dropped": dropped,
               "split": "numune+oturum" if cfg.split_by_session else "numune",
               "train_classes": _count(train, "label"), "test_classes": _count(test, "label")}
    return DataSplit(train, test, list(classes), summary)


def _load(it: Item) -> np.ndarray:
    img = it.image if isinstance(it.image, np.ndarray) else read_image(it.image)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {it.image}")
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def to_tensor_batch(images: Sequence[np.ndarray], imgsz: int) -> np.ndarray:
    """BGR görüntüler → (N, 3, imgsz, imgsz) RGB 0–1 float32 (çalışma zamanı ``blobFromImage`` ile aynı)."""
    out = np.empty((len(images), 3, imgsz, imgsz), np.float32)
    for i, im in enumerate(images):
        r = cv2.resize(im, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
        out[i] = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def build_model(arch: str, n_classes: int, pretrained: bool | str = False):
    """``pretrained``: False (rastgele başlangıç), True (torchvision ImageNet, indirir) veya yerel .pth yolu."""
    torch = _torch()
    import torchvision.models as tvm

    if arch not in ARCHITECTURES:
        raise ValueError(f"Mimari {ARCHITECTURES} içinden olmalı")
    weights = None
    if pretrained is True:
        weights = {"resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
                   "mobilenet_v3_small": tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
                   "mobilenet_v3_large": tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2}[arch]
    m = getattr(tvm, arch)(weights=weights)
    if isinstance(pretrained, str):
        state = torch.load(pretrained, map_location="cpu", weights_only=True)
        missing, unexpected = m.load_state_dict(state, strict=False)
        log.info("Yerel ağırlık %s: eksik %d, beklenmeyen %d anahtar", pretrained, len(missing), len(unexpected))
    if arch == "resnet18":
        m.fc = torch.nn.Linear(m.fc.in_features, n_classes)
    else:
        last = m.classifier[-1]
        m.classifier[-1] = torch.nn.Linear(last.in_features, n_classes)
    return m


def _wrap_for_export(model):
    """Giriş: RGB 0–1 → ImageNet normalizasyonu → model → softmax (ONNX grafiğinde)."""
    torch = _torch()

    class Wrapped(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

        def forward(self, x):
            return torch.softmax(self.net((x - self.mean) / self.std), dim=1)

    return Wrapped(model)


def export_onnx(model, path: str | Path, imgsz: int, opset: int = 17) -> Path:
    torch = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = _wrap_for_export(model).eval().cpu()
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    torch.onnx.export(w, dummy, str(path), input_names=["images"], output_names=["probs"],
                      dynamic_axes={"images": {0: "n"}, "probs": {0: "n"}}, opset_version=opset, dynamo=False)
    return path


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------------------
# Eğitim
# ---------------------------------------------------------------------------


@dataclass
class TrainResult:
    arch: str
    history: TrainingHistory
    report: dict[str, Any]                  # test (veya doğrulama) seti classification_report
    n_params: int
    onnx_path: Path | None
    cpu_latency_ms: float | None
    pretrained: str
    device: str
    seconds: float

    def summary(self) -> dict[str, Any]:
        r = self.report
        return {"arch": self.arch, "accuracy": r.get("accuracy"), "macro_f1": r.get("macro_f1"),
                "n_test": r.get("n"), "n_params": self.n_params, "cpu_latency_ms": self.cpu_latency_ms,
                "onnx_mb": (self.onnx_path.stat().st_size / 1e6) if self.onnx_path and self.onnx_path.exists() else None,
                "epochs": len(self.history.epochs), "best_epoch": self.history.best_epoch,
                "stopped_early": self.history.stopped_early, "pretrained": self.pretrained, "device": self.device,
                "seconds": self.seconds}


def _batches(n: int, bs: int, rng: np.random.Generator | None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def _prepare(items: Sequence[Item], idx, imgsz: int, policy: str, rng: np.random.Generator | None,
             cache: dict[int, np.ndarray]) -> np.ndarray:
    imgs = []
    for i in idx:
        if int(i) not in cache:
            cache[int(i)] = _load(items[int(i)])
        im = cache[int(i)]
        if policy and rng is not None:
            im = augment(im, policy, rng).image
        imgs.append(im)
    return to_tensor_batch(imgs, imgsz)


def predict_items(model, items: Sequence[Item], imgsz: int, device: str, batch_size: int = 32) -> np.ndarray:
    """Model çıktısı olasılıkları (N, C) — normalizasyon eğitimdekiyle aynı."""
    torch = _torch()
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out, cache = [], {}
    with torch.no_grad():
        for b in _batches(len(items), batch_size, None):
            x = torch.from_numpy(_prepare(items, b, imgsz, "", None, cache)).to(device)
            out.append(torch.softmax(model((x - mean) / std), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def train_classifier(cfg: TrainConfig, data: DataSplit, run_dir: str | Path, pretrained: bool | str = False,
                     val: Sequence[Item] | None = None, export: bool = True,
                     progress: Callable[[int, dict], None] | None = None,
                     should_stop: Callable[[], bool] | None = None) -> TrainResult:
    """Tek mimariyi eğitir. Erken durdurma ``val`` (verilmezse eğitim kaybı) üzerinden yapılır; TEST seti
    yalnızca en sonda, en iyi checkpoint ile bir kez değerlendirilir (model seçimine katılmaz)."""
    torch = _torch()
    cfg.validate()
    if not data.train:
        raise ValueError("Eğitim seti boş")
    t0 = time.perf_counter()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(run_dir / "config.json")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    classes = data.classes
    cidx = {c: i for i, c in enumerate(classes)}
    model = build_model(cfg.architecture, len(classes), pretrained).to(device)
    opt_cls = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}[cfg.optimizer]
    kw = {"momentum": 0.9} if cfg.optimizer == "sgd" else {}
    opt = opt_cls(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, **kw)
    loss_fn = torch.nn.CrossEntropyLoss()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    metric = cfg.early_stopping_metric if val else "train_loss"
    stopper = EarlyStopping(cfg.early_stopping_patience, cfg.early_stopping_mode if val else "min")
    history = TrainingHistory()
    tracker = CheckpointTracker(run_dir, lambda p: torch.save(model.state_dict(), p), stopper, history, metric)
    y_train = np.array([cidx[it.label] for it in data.train])
    cache: dict[int, np.ndarray] = {}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for b in _batches(len(data.train), cfg.batch_size, rng):
            x = torch.from_numpy(_prepare(data.train, b, cfg.imgsz, cfg.augmentation_policy, rng, cache)).to(device)
            y = torch.from_numpy(y_train[b]).long().to(device)
            if len(b) == 1:
                model.eval()                       # tek örnekli batch: BatchNorm istatistiği hesaplanamaz
            opt.zero_grad()
            loss = loss_fn(model((x - mean) / std), y)
            loss.backward()
            opt.step()
            model.train()
            tot += loss.item() * len(b)
            n += len(b)
        m: dict[str, float] = {"train_loss": tot / max(n, 1)}
        if val:
            p = predict_items(model, val, cfg.imgsz, device)
            yv = np.array([cidx[it.label] for it in val])
            m["val_loss"] = float(-np.mean(np.log(np.clip(p[np.arange(len(yv)), yv], 1e-9, 1))))
            m["val_acc"] = float(np.mean(p.argmax(1) == yv))
        stop = tracker.end_epoch(epoch, **m)
        if progress:
            progress(epoch, m)
        if stop or (should_stop and should_stop()):
            break
    history.completed = True
    if tracker.best_path.exists():
        model.load_state_dict(torch.load(tracker.best_path, map_location=device, weights_only=True))
    history.to_json(run_dir / "history.json")
    history.plot(run_dir / "loss.png")
    report: dict[str, Any] = {}
    if data.test:
        p = predict_items(model, data.test, cfg.imgsz, device)
        report = classification_report([it.label for it in data.test], [classes[i] for i in p.argmax(1)], classes)
        report["test_sources"] = _count(data.test, "source")
    onnx_path, lat = None, None
    model = model.cpu().eval()
    if export:
        onnx_path = export_onnx(model, run_dir / "model.onnx", cfg.imgsz)
        lat = onnx_cpu_latency_ms(onnx_path, cfg.imgsz)
    ptxt = "yok (rastgele başlangıç)" if pretrained is False else ("ImageNet (torchvision)" if pretrained is True
                                                                   else f"yerel: {pretrained}")
    return TrainResult(cfg.architecture, history, report, count_parameters(model), onnx_path, lat, ptxt, device,
                       time.perf_counter() - t0)


def onnx_cpu_latency_ms(path: str | Path, imgsz: int, runs: int = 10) -> float | None:
    """Tek görüntü CPU gecikmesi (ortanca, ms). onnxruntime yoksa None. Bu makineye özgüdür."""
    from core.startup_check import onnxruntime_blocked

    if onnxruntime_blocked():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, imgsz, imgsz), dtype=np.float32)
    name = s.get_inputs()[0].name
    s.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        s.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def compare_architectures(base: TrainConfig, data: DataSplit, out_dir: str | Path,
                          archs: Sequence[str] = ("resnet18", "mobilenet_v3_small"),
                          pretrained: bool | str = False, val: Sequence[Item] | None = None,
                          progress: Callable[[str, int, dict], None] | None = None,
                          should_stop: Callable[[], bool] | None = None) -> list[dict[str, Any]]:
    """Aynı veri, aynı bölme, aynı tohum ve aynı epoch bütçesiyle mimarileri eğitir; özet tablo döndürür
    ve ``karsilastirma.json`` yazar. Sonuçlar yalnızca bu veri setine ve bu makineye özgüdür."""
    import json
    from dataclasses import replace

    out_dir = Path(out_dir)
    rows = []
    for a in archs:
        if should_stop and should_stop():
            break
        cfg = replace(base, architecture=a)
        res = train_classifier(cfg, data, out_dir / a, pretrained, val,
                               progress=(lambda e, m, a=a: progress(a, e, m)) if progress else None,
                               should_stop=should_stop)
        rows.append(res.summary())
    meta = {"task": base.task, "classes": data.classes, "data": data.summary, "seed": base.seed,
            "epochs_budget": base.epochs, "results": rows,
            "uyari": "Metrikler yalnızca bu veri setindeki test bölümü içindir; test seti GERÇEK değilse "
                     "gerçek başarım hakkında bilgi vermez."}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "karsilastirma.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows
