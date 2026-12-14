"""Sürümlü model kaydı: ``models/<görev>/<sürüm>/``.

Her sürüm klasöründe: ``model.onnx`` (çıkarım), ``meta.json`` (sınıflar, imgsz, durum, veri özeti, lisans),
``config.json`` (eğitim konfigürasyonu), ``metrics.json`` (değerlendirme), isteğe bağlı ``history.json``,
``loss.png``, ``checkpoints/``.

Durumlar (kullanıcı kuralı: "Eğitim tamamlanmadan model başarılı olarak işaretlenmemeli"):
* ``EGITILMEDI`` — kayıt açıldı, eğitim bitmedi/başarısız.
* ``ADAY``       — eğitim tamamlandı; yalnızca sentetik veya eğitim verisine yakın veriyle değerlendirildi.
* ``DOGRULANDI`` — GERÇEK görüntülerden oluşan, eğitimden numune/oturum bazında ayrılmış test setinde
                   değerlendirildi ve QC raporu hatasız. Bu durum bu kurallar sağlanmadan verilemez.

Mevcut çalışma zamanı yolu (``models/yolo_*.onnx`` → ``ai/builtin``) değişmedi; ``export_for_runtime``
seçilen sürümü o yola kopyalar (meta .json ile birlikte).
"""

from __future__ import annotations

import hashlib
import logging
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from dataset_tools.tasks import get_task

log = logging.getLogger(__name__)

STATUSES = ("EGITILMEDI", "ADAY", "DOGRULANDI")


class RegistryError(ValueError):
    pass


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


@dataclass(frozen=True)
class ModelVersion:
    task: str
    version: str
    path: Path
    meta: dict

    @property
    def status(self) -> str:
        return self.meta.get("status", "EGITILMEDI")

    @property
    def model_file(self) -> Path:
        return self.path / "model.onnx"


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _task_dir(self, task: str) -> Path:
        get_task(task)
        return self.root / task

    def versions(self, task: str) -> list[ModelVersion]:
        d = self._task_dir(task)
        out = []
        if d.exists():
            for v in sorted(p for p in d.iterdir() if p.is_dir() and (p / "meta.json").exists()):
                out.append(ModelVersion(task, v.name, v, json.loads((v / "meta.json").read_text(encoding="utf-8"))))
        return out

    def _next_version(self, task: str) -> str:
        nums = [int(m.group(1)) for v in self.versions(task) if (m := re.fullmatch(r"v(\d+)", v.version))]
        return f"v{(max(nums) + 1) if nums else 1:03d}"

    def create(self, task: str, architecture: str, classes: list[str] | None = None, imgsz: int | None = None,
               training_data: str = "", config_path: str | Path | None = None, license_notes: str = "") -> ModelVersion:
        """Yeni sürüm klasörü açar (durum EGITILMEDI)."""
        t = get_task(task)
        version = self._next_version(task)
        d = self._task_dir(task) / version
        d.mkdir(parents=True)
        meta = {"task": task, "version": version, "architecture": architecture,
                "classes": list(classes) if classes else list(t.classes), "imgsz": imgsz,
                "status": "EGITILMEDI", "created": _now(), "training_data": training_data,
                "license_notes": license_notes, "status_history": [{"status": "EGITILMEDI", "at": _now()}]}
        if config_path:
            shutil.copy2(config_path, d / "config.json")
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return ModelVersion(task, version, d, meta)

    def _write_meta(self, mv: ModelVersion) -> None:
        (mv.path / "meta.json").write_text(json.dumps(mv.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def finish_training(self, mv: ModelVersion, onnx_path: str | Path, metrics: dict, data_summary: dict) -> ModelVersion:
        """Eğitim bitti: ONNX + metrikler kaydedilir, durum ADAY olur.

        ``data_summary``: {"train_sources": {...}, "test_sources": {...}, "n_train": int, "n_test": int,
        "manifest_sha256": str, "qc_ok": bool, "split": "numune+oturum" …}
        """
        src = Path(onnx_path)
        if not src.exists():
            raise RegistryError(f"ONNX dosyası yok: {src}")
        if src.resolve() != mv.model_file.resolve():
            shutil.copy2(src, mv.model_file)
        (mv.path / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        mv.meta.update(status="ADAY", trained=_now(), data=data_summary, model_sha256=file_sha256(mv.model_file))
        mv.meta["status_history"].append({"status": "ADAY", "at": _now()})
        self._write_meta(mv)
        return mv

    def promote_validated(self, mv: ModelVersion, reason: str) -> ModelVersion:
        """DOGRULANDI: yalnızca gerçek, ayrılmış, QC'den geçmiş test verisiyle değerlendirilmiş ADAY modelde."""
        if mv.status != "ADAY":
            raise RegistryError(f"Yalnızca ADAY model doğrulanabilir (şu an {mv.status})")
        data = mv.meta.get("data") or {}
        problems = []
        test_src = data.get("test_sources") or {}
        if not test_src or set(test_src) != {"GERCEK"}:
            problems.append(f"test seti yalnızca GERCEK görüntülerden oluşmalı (şu an {test_src or 'bilinmiyor'})")
        if int(data.get("n_test") or 0) <= 0:
            problems.append("test seti boş")
        if not data.get("qc_ok"):
            problems.append("veri seti QC raporu hatasız değil")
        if data.get("split") not in ("numune", "numune+oturum"):
            problems.append("bölme numune/oturum bazında yapılmamış")
        if not (mv.path / "metrics.json").exists():
            problems.append("metrics.json yok")
        if problems:
            raise RegistryError("DOGRULANDI verilemez: " + "; ".join(problems))
        mv.meta.update(status="DOGRULANDI", validated=_now(), validation_reason=reason)
        mv.meta["status_history"].append({"status": "DOGRULANDI", "at": _now(), "reason": reason})
        self._write_meta(mv)
        return mv

    def latest(self, task: str, min_status: str = "ADAY") -> ModelVersion | None:
        rank = STATUSES.index(min_status)
        ok = [v for v in self.versions(task) if STATUSES.index(v.status) >= rank and v.model_file.exists()]
        return ok[-1] if ok else None

    def export_for_runtime(self, mv: ModelVersion, runtime_path: str | Path) -> Path:
        """Sürümü uygulamanın çalışma zamanı yoluna kopyalar (ör. ``models/yolo_winding_cls.onnx``) +
        sınıf listesini taşıyan ``.json`` (``ai.yolo_runtime`` meta olmadan modeli yüklemez)."""
        if mv.status == "EGITILMEDI":
            raise RegistryError("Eğitimi tamamlanmamış model çalışma zamanına verilemez")
        dst = Path(runtime_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mv.model_file, dst)
        meta = dict(mv.meta, registry_version=f"{mv.task}/{mv.version}")
        if mv.status != "DOGRULANDI":
            meta["warning"] = "Model gerçek, ayrılmış test verisiyle doğrulanmadı (durum ADAY)."
        dst.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return dst


def last_training_time(registry_root: str | Path | None, task: str = "winding_cls") -> str | None:
    """Model kaydındaki (training/registry) bu görev için en yeni eğitim zamanı, yoksa None."""
    if registry_root is None or not Path(registry_root).exists():
        return None
    try:
        times = [str(v.meta.get("trained") or "") for v in ModelRegistry(registry_root).versions(task)]
    except Exception as exc:   # kayıt okunamadı: eğitim yapılmamış say, ama nedeni günlüğe yaz
        log.warning("Model kaydı okunamadı (%s): %s", registry_root, exc)
        return None
    times = [t for t in times if t]
    return max(times, key=_parse) if times else None


def _parse(t: str) -> datetime:
    try:
        d = datetime.fromisoformat(t)
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return d if d.tzinfo is not None else d.astimezone()
