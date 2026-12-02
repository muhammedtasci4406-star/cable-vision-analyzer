"""Epoch geçmişi, erken durdurma, en iyi model takibi ve kayıp grafiği."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EarlyStopping:
    patience: int = 8                    # 0 → kapalı
    mode: str = "min"
    min_delta: float = 0.0
    best: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0

    def step(self, epoch: int, value: float) -> tuple[bool, bool]:
        """Dönüş: (bu epoch en iyi mi, eğitim durmalı mı)."""
        if value is None or not math.isfinite(value):
            self.bad_epochs += 1
            return False, self.patience > 0 and self.bad_epochs >= self.patience
        better = (self.best is None
                  or (self.mode == "min" and value < self.best - self.min_delta)
                  or (self.mode == "max" and value > self.best + self.min_delta))
        if better:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
        else:
            self.bad_epochs += 1
        return better, self.patience > 0 and self.bad_epochs >= self.patience


@dataclass
class TrainingHistory:
    epochs: list[dict] = field(default_factory=list)
    stopped_early: bool = False
    best_epoch: int | None = None
    completed: bool = False              # eğitim sonuna kadar (veya erken durdurmayla) düzgün bitti mi

    def log(self, epoch: int, **metrics: float) -> None:
        self.epochs.append({"epoch": epoch, **metrics})

    def series(self, key: str) -> list[float | None]:
        return [e.get(key) for e in self.epochs]

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainingHistory":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def plot(self, path: str | Path, keys: tuple[str, ...] = ("train_loss", "val_loss")) -> Path | None:
        """Kayıp grafiği PNG. matplotlib kurulu değilse ``None`` (eğitim yine tamamlanır)."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        fig, ax = plt.subplots(figsize=(6, 3.5), dpi=120)
        x = [e["epoch"] for e in self.epochs]
        for k in keys:
            ys = self.series(k)
            if any(v is not None for v in ys):
                ax.plot(x, [math.nan if v is None else v for v in ys], label=k)
        if self.best_epoch is not None:
            ax.axvline(self.best_epoch, ls="--", lw=0.8, color="gray", label=f"en iyi ({self.best_epoch})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("kayıp")
        ax.legend()
        fig.tight_layout()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p)
        plt.close(fig)
        return p


class CheckpointTracker:
    """Her epoch'ta ``last`` checkpoint'ini, iyileşmede ``best`` checkpoint'ini yazdırır.

    ``save_fn(path)`` çerçeveye özgü kaydı yapar (ör. ``torch.save(model.state_dict(), path)``).
    """

    def __init__(self, run_dir: str | Path, save_fn, stopper: EarlyStopping, history: TrainingHistory,
                 metric: str = "val_loss", ext: str = ".pt") -> None:
        self.dir = Path(run_dir) / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_fn, self.stopper, self.history, self.metric, self.ext = save_fn, stopper, history, metric, ext

    @property
    def best_path(self) -> Path:
        return self.dir / f"best{self.ext}"

    @property
    def last_path(self) -> Path:
        return self.dir / f"last{self.ext}"

    def end_epoch(self, epoch: int, **metrics: float) -> bool:
        """Geçmişe yazar, checkpoint kaydeder. Dönüş: eğitim durmalı mı."""
        self.history.log(epoch, **metrics)
        self.save_fn(self.last_path)
        is_best, stop = self.stopper.step(epoch, metrics.get(self.metric))
        if is_best:
            self.save_fn(self.best_path)
            self.history.best_epoch = epoch
        if stop:
            self.history.stopped_early = True
        return stop
