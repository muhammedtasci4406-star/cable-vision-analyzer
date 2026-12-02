"""Eğitim konfigürasyonu. Her eğitim çalıştırmasının konfigürasyonu model sürümüyle birlikte saklanır."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from dataset_tools.tasks import TASKS

OPTIMIZERS = ("adamw", "adam", "sgd")


@dataclass
class TrainConfig:
    task: str                                   # dataset_tools.tasks.TASKS anahtarı
    architecture: str                           # ör. yolo11n-cls, resnet18, mobilenet_v3_small, unet-small
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    optimizer: str = "adamw"
    weight_decay: float = 1e-4
    imgsz: int = 224
    seed: int = 0
    early_stopping_patience: int = 8            # 0 → kapalı
    early_stopping_metric: str = "val_loss"
    early_stopping_mode: str = "min"            # min | max
    device: str = "auto"                        # auto | cpu | cuda
    augmentation_policy: str = ""               # dataset_tools.augment.POLICIES anahtarı
    dataset_root: str = "dataset"
    split_file: str = "dataset/metadata/split.csv"
    test_fraction: float = 0.3
    split_by_session: bool = True
    include_synthetic_in_train: bool = True     # sentetik yalnızca eğitimde; test her zaman gerçek
    external_sources: list[str] = field(default_factory=list)   # açıkça izin verilen harici kaynaklar
    notes: str = ""

    def validate(self) -> None:
        errs = []
        if self.task not in TASKS:
            errs.append(f"bilinmeyen görev {self.task}")
        if self.epochs < 1:
            errs.append("epochs ≥ 1 olmalı")
        if self.batch_size < 1:
            errs.append("batch_size ≥ 1 olmalı")
        if not 0 < self.learning_rate < 1:
            errs.append("learning_rate 0–1 aralığında olmalı")
        if self.optimizer not in OPTIMIZERS:
            errs.append(f"optimizer {OPTIMIZERS} içinden olmalı")
        if self.early_stopping_mode not in ("min", "max"):
            errs.append("early_stopping_mode min|max")
        if self.device not in ("auto", "cpu", "cuda"):
            errs.append("device auto|cpu|cuda")
        if not 0 < self.test_fraction < 1:
            errs.append("test_fraction 0–1 aralığında olmalı")
        if self.augmentation_policy:
            from dataset_tools.augment import POLICIES

            if self.augmentation_policy not in POLICIES:
                errs.append(f"augmentation_policy {sorted(POLICIES)} içinden olmalı")
        if errs:
            raise ValueError("Geçersiz eğitim konfigürasyonu: " + "; ".join(errs))

    def to_json(self, path: str | Path) -> Path:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Konfigürasyonda bilinmeyen alanlar: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg


def resolve_device(requested: str = "auto") -> str:
    """torch varsa ve CUDA kullanılabilirse 'cuda', değilse 'cpu'. torch yoksa 'cpu'."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"
