"""ONNX çalıştırma katmanı (CVA 1.0 Faz 3: yükleme / çıkarım / sonuç işleme ayrımı).

* ``select_providers``: onnxruntime sağlayıcı listesi; CUDA yalnızca kuruluysa ve istenmişse önce gelir,
  CPU her zaman yedektir. ``CVA_ONNX_DEVICE`` (``auto`` / ``cpu`` / ``cuda``) veya model atamasındaki cihaz.
* ``OnnxModel``: onnxruntime, yoksa OpenCV ``dnn`` ile tek girişli model.
* ``letterbox``: YOLO giriş hazırlığı.

Bu modül model dosyası SEÇMEZ ve sınıf listesi okumaz (bkz. ``ai.yolo_runtime``, ``ai.model_card``).
Qt içe aktarmaz.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEVICES = ("auto", "cpu", "cuda")


def available_providers() -> list[str]:
    """Kurulu onnxruntime sağlayıcıları; onnxruntime yok/engelliyse boş liste."""
    try:
        from core.startup_check import onnxruntime_blocked

        if onnxruntime_blocked():
            return []
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception as exc:  # paket yok: OpenCV dnn kullanılır
        log.info("onnxruntime sağlayıcıları okunamadı: %s", exc)
        return []


def gpu_available() -> bool:
    return "CUDAExecutionProvider" in available_providers()


def select_providers(available: list[str], device: str | None = None) -> list[str]:
    """onnxruntime sağlayıcı listesi. CUDA yalnızca kuruluysa ve istenmişse önce gelir; CPU her zaman yedektir."""
    device = (device or os.environ.get("CVA_ONNX_DEVICE", "auto")).strip().lower()
    out = []
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        out.append("CUDAExecutionProvider")
    elif device == "cuda":
        log.warning("CUDA istendi ama onnxruntime'da CUDAExecutionProvider yok; CPU kullanılacak")
    out.append("CPUExecutionProvider")
    return out


class OnnxModel:
    """onnxruntime veya OpenCV dnn ile tek girişli ONNX modeli."""

    def __init__(self, path: Path, prefer: str = "auto", device: str | None = None) -> None:
        self.path = path
        self.engine = None
        self.device = "CPU"
        self._sess = self._net = None
        self._lock = threading.Lock()
        if prefer in ("auto", "ort"):
            try:
                from core.startup_check import onnxruntime_blocked

                blocked = onnxruntime_blocked()
                if blocked:
                    raise RuntimeError(f"onnxruntime engellendi: {blocked}")
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = 2          # kamera ve arayüz iş parçacıklarına yer bırak
                providers = select_providers(ort.get_available_providers(), device)
                try:
                    self._sess = ort.InferenceSession(str(path), so, providers=providers)
                except Exception as exc:
                    if providers[0] == "CPUExecutionProvider":
                        raise
                    log.warning("CUDA oturumu açılamadı (%s); CPU'ya düşülüyor", exc)
                    self._sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
                self._in = self._sess.get_inputs()[0].name
                self.device = "CUDA" if self._sess.get_providers()[0] == "CUDAExecutionProvider" else "CPU"
                self.engine = f"onnxruntime-{self.device}"
            except Exception as exc:  # paket yok veya model okunamadı
                log.info("onnxruntime kullanılamadı (%s); OpenCV dnn deneniyor", exc)
        if self.engine is None:
            self._net = cv2.dnn.readNetFromONNX(str(path))
            self.engine = "opencv-dnn"

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        with self._lock:
            if self._sess is not None:
                return list(self._sess.run(None, {self._in: blob}))
            self._net.setInput(blob)
            names = self._net.getUnconnectedOutLayersNames()
            outs = self._net.forward(names)
            return [np.asarray(o) for o in outs]


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    r = size / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) / 2, (size - nh) / 2
    x0, y0 = int(round(px - 0.1)), int(round(py - 0.1))
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (x0, y0)


_OnnxModel = OnnxModel          # eski ad (v0.10–v0.19)
