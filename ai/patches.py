"""Sınıflandırıcı giriş yaması (çalışma zamanı ve eğitim verisi üretimi ortak kullanır).

CVA 1.0 Faz 1: önceden ``ai/yolo_dataset.py`` içindeydi; o dosya simülasyona bağlı olduğu için ``simulation``
paketine taşındı (``simulation/yolo_dataset.py``) ve ai ↔ simulation döngüsü kaldırıldı. Qt içe aktarmaz.
"""

from __future__ import annotations

import cv2
import numpy as np


def straighten_patch(frame: np.ndarray, center: tuple[float, float], axis_deg: float, d_px: float,
                     out: int = 224, length_factor: float = 1.6) -> np.ndarray:
    """Kablo eksenini yatay yapıp çapın ``0.9``'u yüksekliğinde, ``length_factor·D`` uzunluğunda
    yamayı keser ve ``out×out`` boyutuna getirir (sınıflandırıcı girişi)."""
    L = d_px * length_factor
    H = d_px * 0.9
    M = cv2.getRotationMatrix2D(center, axis_deg, 1.0)
    M[0, 2] += L / 2 - center[0]
    M[1, 2] += H / 2 - center[1]
    patch = cv2.warpAffine(frame, M, (max(8, int(L)), max(8, int(H))), flags=cv2.INTER_AREA,
                           borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA)
