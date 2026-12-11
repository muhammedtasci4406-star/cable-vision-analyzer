"""İsteğe bağlı yapay zekâ (öğrenilmiş) nesne dedektörü.

Görev ayrımı (şartname Bölüm 7–8, kural 7): yapay zekâ yalnızca **nerede
yuvarlak nesne olabileceğini önerir** (aday kutuları). Çap her zaman klasik,
izlenebilir alt-piksel kenar ölçümüyle hesaplanır; model çıktısı ölçüm
değeri olarak kullanılmaz.

Model: YOLOv8/YOLO11 biçiminde, ONNX'e aktarılmış tek sınıflı ("yuvarlak_nesne")
dedektör, ``models/round_detector.onnx``. OpenCV'nin ``dnn`` modülüyle
çalıştırılır; ek paket gerekmez. Model dosyası yoksa durum
``MODEL_UNAVAILABLE`` olur ve sistem yalnızca klasik yöntemle çalışır.

Model eğitimi için veri, uygulamadaki "Veri setine ekle" düğmesiyle
toplanır (``dataset/round_objects``); eğitim ``tools/train_round_detector.py``
ile yapılır (``requirements-ml.txt`` gerekir).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import DATA_ROOT, PROJECT_ROOT
from core.status import MeasurementStatus
from image_processing.round_detector import Candidate

log = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = DATA_ROOT / "models" / "round_detector.onnx"          # kullanıcının eğittiği
BUILTIN_MODEL_PATH = PROJECT_ROOT / "ai" / "builtin" / "round_detector_synthetic.onnx"   # pakette, yalnızca sentetik


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float
    class_id: int = 0


def decode_yolo_output(
    output: np.ndarray,
    input_size: int,
    orig_w: int,
    orig_h: int,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.5,
) -> list[Detection]:
    """YOLOv8/11 ham çıktısını (1, 4+nc, N) kutulara çevirir (letterbox'sız kare yeniden boyutlama)."""
    out = np.squeeze(np.asarray(output, dtype=np.float32))
    if out.ndim != 2:
        raise ValueError(f"Beklenmeyen model çıktısı biçimi: {np.shape(output)}")
    if out.shape[0] < out.shape[1]:
        out = out.T                                 # (N, 4+nc)
    if out.shape[1] < 5:
        raise ValueError("Model çıktısında sınıf skoru yok")
    boxes, scores_all = out[:, :4], out[:, 4:]
    cls = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(out)), cls]
    keep = scores >= conf_threshold
    if not keep.any():
        return []
    boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
    sx, sy = orig_w / input_size, orig_h / input_size
    xywh = np.column_stack([(boxes[:, 0] - boxes[:, 2] / 2) * sx, (boxes[:, 1] - boxes[:, 3] / 2) * sy,
                            boxes[:, 2] * sx, boxes[:, 3] * sy])
    idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf_threshold, iou_threshold)
    idx = np.array(idx).reshape(-1) if len(idx) else []
    return [Detection(*map(float, xywh[i]), float(scores[i]), int(cls[i])) for i in idx]


class LearnedRoundDetector:
    def __init__(self, model_path: str | Path | None = None, input_size: int | None = None,
                 conf_threshold: float = 0.35) -> None:
        """``model_path`` verilmezse: models/round_detector.onnx (kullanıcı modeli) varsa o, yoksa pakette gelen
        sentetik model. Giriş boyutu yanındaki .json'dan okunur (yoksa 640, YOLOv8 varsayılanı)."""
        if model_path:
            self.model_path = Path(model_path)
        else:
            self.model_path = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else BUILTIN_MODEL_PATH
        self.meta: dict = {}
        meta_path = self.model_path.with_suffix(".json")
        if meta_path.exists():
            try:
                import json

                self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.meta = {}
        self.input_size = int(input_size or self.meta.get("input_size", 640))
        self.conf_threshold = conf_threshold
        self._net = None
        self.status = MeasurementStatus.MODEL_UNAVAILABLE
        self.message_tr = f"Model dosyası yok: {self.model_path.name} — klasik yöntem kullanılıyor"
        self.load()

    @property
    def available(self) -> bool:
        return self._net is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            return False
        try:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
        except cv2.error as exc:
            self._net = None
            self.message_tr = f"Model yüklenemedi ({exc.__class__.__name__}) — klasik yöntem kullanılıyor"
            log.error("ONNX modeli yüklenemedi: %s", exc)
            return False
        self.status = MeasurementStatus.LOW_CONFIDENCE
        src = self.meta.get("training_data")
        src_txt = f" (eğitim verisi: {src})" if src else ""
        synthetic = self.model_path == BUILTIN_MODEL_PATH or src == "yalnızca sentetik"
        self.message_tr = (f"Model yüklendi: {self.model_path.name}{src_txt}. Yalnızca aday önerir; çap klasik "
                           "ölçümle bulunur." + (" Gerçek görüntüyle eğitilmedi: kendi karelerinizi etiketleyip "
                                                  "dedektörü yeniden eğitin." if synthetic else ""))
        return True

    def detect(self, gray_or_bgr: np.ndarray) -> list[Detection]:
        if self._net is None:
            return []
        img = gray_or_bgr if gray_or_bgr.ndim == 3 else cv2.cvtColor(gray_or_bgr, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (self.input_size, self.input_size), swapRB=True)
        self._net.setInput(blob)
        try:
            out = self._net.forward()
        except cv2.error as exc:
            log.error("Model çalıştırılamadı: %s", exc)
            return []
        return decode_yolo_output(out, self.input_size, w, h, self.conf_threshold)

    def candidates(self, gray: np.ndarray) -> list[Candidate]:
        """Klasik dedektöre eklenecek aday çemberler."""
        return [Candidate(d.x + d.w / 2, d.y + d.h / 2, max(d.w, d.h) / 2, "AI", d.score)
                for d in self.detect(gray)]


def save_yolo_sample(dataset_dir: str | Path, image: np.ndarray, boxes_xywh: list[list[float]],
                     stem: str) -> tuple[Path, Path]:
    """Bir görüntüyü YOLO biçiminde (images/ + labels/) veri setine ekler."""
    from core.image_io import save_png

    dataset_dir = Path(dataset_dir)
    h, w = image.shape[:2]
    img_path = save_png(dataset_dir / "images" / f"{stem}.png", image)
    lab_path = dataset_dir / "labels" / f"{stem}.txt"
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for x, y, bw, bh in boxes_xywh:
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
        if x1 <= x0 or y1 <= y0:
            continue
        lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    lab_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    yaml = dataset_dir / "data.yaml"
    if not yaml.exists():
        yaml.write_text(f"path: {dataset_dir.resolve().as_posix()}\ntrain: images\nval: images\n"
                        "names:\n  0: yuvarlak_nesne\n", encoding="utf-8")
    return img_path, lab_path
