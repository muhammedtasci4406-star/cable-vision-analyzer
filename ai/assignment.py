"""Profil başına model atama (CVA 1.0 Faz 3).

İki ölçüm profili vardır ve her biri modellerden yalnızca kendi işine yarayan sınıfları kullanır:

* ``KESIT`` (uç kesit): segmentasyondan ``kablo_uc`` + ``damar`` aday çemberleri, yuvarlak nesne dedektörü.
* ``DIS_YUZEY`` (dış yüzey / yan görünüş): segmentasyondan ``kablo_yan`` konumu, sargı türü sınıflandırıcı.

Her görev için kaynak: ``otomatik`` (kullanıcının eğittiği model varsa o, yoksa yerleşik — v0.19'a kadarki
davranış), ``yerlesik`` (pakette gelen, YALNIZCA SENTETİK), ``kullanici`` (``models/<ad>.onnx``; yoksa model
YOK sayılır, yerleşiğe sessizce düşülmez) veya ``kapali``.
Cihaz: ``auto`` / ``cpu`` / ``cuda``. GPU isteğe bağlıdır; CUDA yoksa CPU kullanılır ve bu açıkça yazılır.

Yapay zekâ hiçbir profilde mm üretmez: yalnızca konum / sınıf önerir. Qt içe aktarmaz.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

SOURCES = ("otomatik", "yerlesik", "kullanici", "kapali")
SOURCE_LABEL_TR = {"otomatik": "Otomatik (kullanıcı modeli varsa o)", "yerlesik": "Yerleşik (yalnız sentetik)",
                   "kullanici": "Kullanıcı modeli (models/)", "kapali": "Kapalı"}
DEVICE_LABEL_TR = {"auto": "Otomatik (GPU varsa GPU)", "cpu": "Yalnız CPU", "cuda": "GPU (CUDA)"}

# görev anahtarı → (Türkçe ad, yolo_runtime/learned_detector'daki model adı)
TASKS = {
    "seg": ("Kablo / uç / damar segmentasyonu (YOLO11n-seg)", "yolo_cable_seg"),
    "winding_cls": ("Sargı türü sınıflandırıcı (YOLO11n-cls)", "yolo_winding_cls"),
    "round_detector": ("Yuvarlak nesne dedektörü (v0.9)", "round_detector"),
}


@dataclass(frozen=True)
class ProfileSpec:
    key: str
    title_tr: str
    seg_classes: tuple[str, ...]
    tasks: tuple[str, ...]


PROFILES: dict[str, ProfileSpec] = {
    "KESIT": ProfileSpec("KESIT", "Uç kesit", ("kablo_uc", "damar"), ("seg", "round_detector")),
    "DIS_YUZEY": ProfileSpec("DIS_YUZEY", "Dış yüzey (yan görünüş)", ("kablo_yan",), ("seg", "winding_cls")),
}


class AssignmentError(ValueError):
    pass


def _default_sources() -> dict[str, dict[str, str]]:
    return {p: {t: "otomatik" for t in spec.tasks} for p, spec in PROFILES.items()}


@dataclass
class ModelAssignment:
    device: str = "auto"
    sources: dict[str, dict[str, str]] = field(default_factory=_default_sources)

    def __post_init__(self) -> None:
        if self.device not in DEVICE_LABEL_TR:
            raise AssignmentError(f"Bilinmeyen cihaz: {self.device!r} ({', '.join(DEVICE_LABEL_TR)})")
        full = _default_sources()
        for prof, tasks in (self.sources or {}).items():
            if prof not in PROFILES:
                raise AssignmentError(f"Bilinmeyen profil: {prof!r}")
            for task, src in tasks.items():
                if task not in PROFILES[prof].tasks:
                    raise AssignmentError(f"{prof} profilinde {task!r} görevi yok")
                if src not in SOURCES:
                    raise AssignmentError(f"Bilinmeyen model kaynağı: {src!r}")
                full[prof][task] = src
        self.sources = full

    def source(self, profile: str, task: str) -> str:
        try:
            return self.sources[profile][task]
        except KeyError:
            raise AssignmentError(f"{profile}/{task} atanmadı") from None

    def resolve(self, profile: str, task: str) -> Path | None:
        """Bu profil ve görev için kullanılacak model dosyası; ``kapali`` → None. Dosya olmayabilir
        (ör. ``kullanici`` seçili ama model yok): çağıran ``exists()`` ile denetler ve "model yok" yazar."""
        src = self.source(profile, task)
        if src == "kapali":
            return None
        user, builtin = model_files(task)
        if src == "yerlesik":
            return builtin
        if src == "kullanici":
            return user
        return user if user.exists() else builtin

    @property
    def onnx_device(self) -> str | None:
        """``ai.onnx_backend.select_providers`` için; ``auto`` → None (``CVA_ONNX_DEVICE`` ortam değişkeni geçerli)."""
        return None if self.device == "auto" else self.device

    def as_dict(self) -> dict:
        return {"format_version": 1, "device": self.device, "sources": {p: dict(t) for p, t in self.sources.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "ModelAssignment":
        return cls(device=str(d.get("device", "auto")), sources=dict(d.get("sources") or {}))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ModelAssignment":
        """Dosya yoksa varsayılan (otomatik). Bozuksa AssignmentError (sessizce varsayılana dönülmez)."""
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            raise AssignmentError(f"Model atama dosyası okunamadı ({p.name}): {exc}") from exc


def model_files(task: str) -> tuple[Path, Path]:
    """(kullanıcı modeli, yerleşik sentetik model) yolları."""
    if task not in TASKS:
        raise AssignmentError(f"Bilinmeyen görev: {task!r}")
    if task == "round_detector":
        from ai import learned_detector as ld

        return ld.DEFAULT_MODEL_PATH, ld.BUILTIN_MODEL_PATH
    from ai import yolo_runtime as yr

    return yr.model_paths(TASKS[task][1])


_ACTIVE = ModelAssignment()
_LOCK = threading.Lock()


def active() -> ModelAssignment:
    with _LOCK:
        return _ACTIVE


def set_active(a: ModelAssignment) -> None:
    global _ACTIVE
    with _LOCK:
        _ACTIVE = a
    log.info("Model ataması: %s", a.as_dict())
