"""Sınıflandırıcı eğitimi → sürümlü model kaydı akışı (komut satırı ve arayüz ortak kullanır).

``tools.train_classifier`` ve ``interface.model_workshop`` aynı fonksiyonu çağırır; kayıt kuralları tek yerde.
Kullanıcı eğitimi durdurursa model KAYDA EKLENMEZ ("eğitim tamamlanmadan model başarılı işaretlenmez").
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from training.config import TrainConfig

log = logging.getLogger(__name__)


def qc_ok(dataset_root: str | Path) -> bool:
    """``metadata/qc_raporu.json`` var ve hatasız mı (``tools.dataset_qc`` yazar)."""
    qc = Path(dataset_root) / "metadata" / "qc_raporu.json"
    try:
        return bool(qc.exists() and json.loads(qc.read_text(encoding="utf-8")).get("ok_for_training"))
    except (OSError, ValueError):
        return False


def register_best(rows: list[dict[str, Any]], run_root: str | Path, cfg: TrainConfig, data_summary: dict,
                  dataset_root: str | Path, registry_root: str | Path, pretrained: bool | str = False):
    """En iyi makro-F1'li mimariyi kayda ADAY olarak ekler. Dönüş: ``ModelVersion``."""
    from dataset_tools.tasks import TASKS
    from training.classifier import WEIGHT_LICENSE
    from training.registry import ModelRegistry

    if not rows:
        raise ValueError("Kaydedilecek eğitim sonucu yok")
    best = max(rows, key=lambda r: r["macro_f1"] if r["macro_f1"] is not None else -1)
    run = Path(run_root) / best["arch"]
    reg = ModelRegistry(registry_root)
    mv = reg.create(cfg.task, best["arch"], classes=list(TASKS[cfg.task].classes), imgsz=cfg.imgsz,
                    training_data=str(Path(dataset_root).resolve()), config_path=run / "config.json",
                    license_notes=WEIGHT_LICENSE.get(best["arch"], "") if pretrained else "rastgele başlangıç")
    return reg.finish_training(mv, run / "model.onnx", {"comparison": rows},
                               dict(data_summary, qc_ok=qc_ok(dataset_root)))


def train_and_register(dataset_root: str | Path, cfg: TrainConfig, archs: Sequence[str], out_dir: str | Path,
                       registry_root: str | Path | None = None, pretrained: bool | str = False,
                       progress: Callable[[str], None] | None = None,
                       should_stop: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Veri setini okur, mimarileri karşılaştırır, (istenirse) en iyisini kayda ekler.

    Dönüş: {"summary", "rows", "cancelled", "registered": "<görev>/<sürüm>" | None, "status"}.
    """
    from dataset_tools.tasks import TASKS
    from training.classifier import compare_architectures, items_from_dataset

    say = progress or (lambda _t: None)
    data = items_from_dataset(dataset_root, cfg, list(TASKS[cfg.task].classes))
    say("Veri: eğitim {n_train}, test {n_test} (test kaynakları {test_sources})".format(**data.summary))
    if not data.train or not data.test:
        raise ValueError("Eğitim veya test bölümü boş: gerçek, numunesi girilmiş görüntü ekleyip bölmeyi yapın")
    rows = compare_architectures(
        cfg, data, out_dir, list(archs), pretrained=pretrained, should_stop=should_stop,
        progress=lambda a, e, m: say(f"{a} epoch {e}: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items())))
    cancelled = bool(should_stop and should_stop())
    out: dict[str, Any] = {"summary": data.summary, "rows": rows, "cancelled": cancelled, "registered": None,
                           "status": None}
    if cancelled:
        say("Eğitim kullanıcı tarafından durduruldu: model kayda eklenmedi.")
        return out
    if registry_root:
        mv = register_best(rows, out_dir, cfg, data.summary, dataset_root, registry_root, pretrained)
        out.update(registered=f"{mv.task}/{mv.version}", status=mv.status)
        say(f"Kayda eklendi: {mv.task}/{mv.version} (durum {mv.status})")
    return out
