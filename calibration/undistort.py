"""Canlı görüntüde mercek bozulması düzeltmesi (önceden hesaplanmış remap tabloları).

Düzeltme yalnızca kalibrasyonun alındığı çözünürlükte uygulanır. Boyut farklıysa kare DEĞİŞTİRİLMEDEN
döner ve ``mismatch`` işaretlenir (çağıran taraf uyarır ve mm üretimini durdurur).
Yeni kamera matrisi = eski K: merkezdeki piksel ölçeği korunur; pim regresyonu düzeltilmiş görüntüde
alınmış olmalıdır.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from calibration.intrinsics import IntrinsicCalibration


class Undistorter:
    def __init__(self, calib: IntrinsicCalibration, source_id: str = "") -> None:
        self.calib = calib
        self.source_id = source_id
        w, h = calib.image_size
        self.size = (int(w), int(h))
        self._maps = cv2.initUndistortRectifyMap(calib.K, calib.D, None, calib.K, self.size, cv2.CV_16SC2)
        self._lock = threading.Lock()
        self.mismatch: tuple[int, int] | None = None

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Dönüş: (kare, düzeltildi mi)."""
        h, w = frame.shape[:2]
        if (w, h) != self.size:
            with self._lock:
                self.mismatch = (w, h)
            return frame, False
        m1, m2 = self._maps
        return cv2.remap(frame, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), True

    def as_dict(self) -> dict:
        return {"source_id": self.source_id, "image_size": list(self.size), "rms_px": self.calib.rms_px,
                "quality": self.calib.quality}
