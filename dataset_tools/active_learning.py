"""v0.17 aktif öğrenme döngüsü: operatör düzeltmeleri → veri seti → yeniden eğitim önerisi.

Akış
----
1. Analiz sonucu yanlış ya da belirsizse (skor düşük / UNKNOWN) operatör doğru cevabı seçer.
2. ``record_correction`` kareyi ``dataset/raw/<sınıf>/`` (sargı) veya ``dataset/raw/cross_section/``
   (damar sayısı) altına kaydeder, ``metadata/images.csv``'ye numune/oturum/etiketle ekler ve
   ``metadata/duzeltmeler.csv``'ye tahmin → düzeltme satırı yazar.
3. ``status`` son model eğitiminden bu yana birikmiş düzeltmeleri sayar; eşik aşılınca model atölyesinden
   yeniden eğitim önerilir (eğitim otomatik başlatılmaz: kullanıcı onaylar, sonuç model kaydına yazılır).

Hiçbir dosya silinmez veya üzerine yazılmaz. Kaydedilen kareler GERÇEK kaynaklıdır; numune kimliği
bölmenin numune bazlı yapılabilmesi için zorunludur (yoksa "NUMUNESIZ" yazılır ve QC uyarır).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from dataset_tools.layout import init_layout
from dataset_tools.manifest import IMAGE_COLUMNS, read_rows, sha256_file, write_rows
from dataset_tools.tasks import RAW_FOLDER_CLASS

CORRECTION_COLUMNS = ("zaman", "goruntu_id", "dosya", "gorev", "tahmin", "duzeltme", "skor", "kullanici",
                      "numune_id")
CLASS_FOLDER = {v: k for k, v in RAW_FOLDER_CLASS.items()}
CLASS_FOLDER["UNKNOWN"] = "unknown"
LOW_SCORE = 0.60          # bu skorun altındaki sargı sınıfları için operatörden onay istenir
RETRAIN_THRESHOLD = 20    # son eğitimden beri bu kadar düzeltme birikince yeniden eğitim önerilir


@dataclass
class Correction:
    image_id: str
    path: Path
    task: str
    predicted: str
    corrected: str


@dataclass
class LearningStatus:
    total: int
    since_training: int
    last_training: str | None
    threshold: int = RETRAIN_THRESHOLD
    per_label: dict | None = None

    @property
    def retrain_due(self) -> bool:
        return self.since_training >= self.threshold

    def text_tr(self) -> str:
        s = f"Aktif öğrenme: {self.total} düzeltme, son eğitimden beri {self.since_training}"
        if self.retrain_due:
            s += " → yeniden eğitim önerilir (Yapay Zekâ → Model atölyesi)"
        else:
            s += f" (eğitim önerisi {self.threshold} düzeltmede)"
        return s


def needs_confirmation(label: str | None, score: float | None, low: float = LOW_SCORE) -> bool:
    """Belirsiz tahmin: sınıf yok/UNKNOWN ya da skor eşik altında → operatöre sorulmalı."""
    return label in (None, "UNKNOWN") or score is None or score < low


def _append_csv(path: Path, row: dict, columns: tuple[str, ...]) -> None:
    new = not path.exists() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, delimiter=";", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def record_correction(root: str | Path, image: np.ndarray, task: str, predicted: str | None, corrected: str,
                      *, score: float | None = None, sample_id: str = "", session: str = "", user: str = "",
                      camera: str = "", now: datetime | None = None) -> Correction:
    """``task``: ``winding_cls`` (corrected = WindingClass değeri) veya ``core_count`` (corrected = sayı)."""
    import cv2

    root = Path(root)
    init_layout(root)
    now = now or datetime.now().astimezone()
    if task == "winding_cls":
        if corrected not in CLASS_FOLDER:
            raise ValueError(f"Bilinmeyen sargı sınıfı: {corrected}")
        folder, view = f"raw/{CLASS_FOLDER[corrected]}", "YAN"
    elif task == "core_count":
        if not str(corrected).isdigit() or int(corrected) < 1:
            raise ValueError("Damar sayısı pozitif tam sayı olmalı")
        folder, view = "raw/cross_section", "KESIT"
    else:
        raise ValueError(f"Bilinmeyen görev: {task}")
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    stem = f"al_{now:%Y%m%d_%H%M%S}"
    p = d / f"{stem}.png"
    k = 1
    while p.exists():
        k += 1
        p = d / f"{stem}_{k}.png"
    if not cv2.imwrite(str(p), image):
        raise OSError(f"Görüntü yazılamadı: {p}")
    mpath = root / "metadata" / "images.csv"
    rows = read_rows(mpath)
    used = {r.get("goruntu_id") for r in rows}
    n = len(rows) + 1
    while f"G{n:06d}" in used:
        n += 1
    gid = f"G{n:06d}"
    rel = p.relative_to(root).as_posix()
    rows.append({"goruntu_id": gid, "numune_id": sample_id or "NUMUNESIZ", "dosya": rel, "gorunus": view,
                 "oturum": session, "kaynak": "GERCEK", "gorev": task, "etiket": str(corrected),
                 "sha256": sha256_file(p), "genislik": str(image.shape[1]), "yukseklik": str(image.shape[0]),
                 "kamera": camera, "notlar": f"aktif öğrenme: tahmin {predicted or '—'} → {corrected}"})
    write_rows(mpath, rows, IMAGE_COLUMNS)
    _append_csv(root / "metadata" / "duzeltmeler.csv",
                {"zaman": now.isoformat(timespec="seconds"), "goruntu_id": gid, "dosya": rel, "gorev": task,
                 "tahmin": predicted or "", "duzeltme": str(corrected),
                 "skor": "" if score is None else f"{score:.3f}", "kullanici": user, "numune_id": sample_id},
                CORRECTION_COLUMNS)
    return Correction(gid, p, task, predicted or "", str(corrected))


def last_training_time(registry_root: str | Path | None, task: str = "winding_cls") -> str | None:
    """Model kaydındaki (training/registry) bu görev için en yeni eğitim zamanı, yoksa None."""
    if registry_root is None or not Path(registry_root).exists():
        return None
    try:
        from training.registry import ModelRegistry
        times = [str(v.meta.get("trained") or "") for v in ModelRegistry(registry_root).versions(task)]
    except Exception:   # kayıt okunamadı: eğitim yapılmamış say
        return None
    times = [t for t in times if t]
    return max(times, key=_parse) if times else None


def _parse(t: str) -> datetime:
    try:
        d = datetime.fromisoformat(t)
    except (TypeError, ValueError):
        return datetime.min.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return d if d.tzinfo is not None else d.astimezone()


def status(root: str | Path, registry_root: str | Path | None = None, threshold: int = RETRAIN_THRESHOLD,
           last_training: str | None = None) -> LearningStatus:
    rows = read_rows(Path(root) / "metadata" / "duzeltmeler.csv")
    last = last_training if last_training is not None else last_training_time(registry_root)
    since = [r for r in rows if not last or _parse(r.get("zaman", "")) > _parse(last)]
    per: dict[str, int] = {}
    for r in rows:
        per[r.get("duzeltme", "")] = per.get(r.get("duzeltme", ""), 0) + 1
    return LearningStatus(len(rows), len(since), last, threshold, per)
