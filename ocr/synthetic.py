"""Sentetik kablo kılıf baskısı (test ve sahte kamera için).

Açık zeminde koyu kablo bandı ve üzerine açık renkli baskı yazısı. OpenCV Hershey yazı tipi
yalnızca ASCII çizebildiği için ``²`` yerine ``2`` kullanılır. GERÇEK görüntü değildir.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_TEXT = "HES KABLO N2XY 4x16 mm2 0,6/1 kV TS IEC 60502-1 2025 0125 m"


def render_print(text: str = DEFAULT_TEXT, width: int = 1280, height: int = 400, band_frac: float = 0.32,
                 angle_deg: float = 0.0, upside_down: bool = False, seed: int = 0, noise: float = 3.0,
                 blur: float = 0.8, ink=(225, 225, 225), sheath=(40, 40, 40),
                 background=(225, 225, 225)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = background
    band_h = int(band_frac * height)
    y0 = height // 2 - band_h // 2
    img[y0:y0 + band_h] = sheath
    # yazıyı bant yüksekliğinin ~%30'u olacak şekilde ölçekle, bant içine sığdır
    scale = band_h * 0.30 / 22
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    if tw > 0.92 * width:
        scale *= 0.92 * width / tw
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    org = ((width - tw) // 2, height // 2 + th // 2)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, max(1, int(round(scale * 1.6))), cv2.LINE_AA)
    if upside_down:
        img = cv2.rotate(img, cv2.ROTATE_180)
    if angle_deg:
        M = cv2.getRotationMatrix2D((width / 2, height / 2), angle_deg, 1.0)
        img = cv2.warpAffine(img, M, (width, height), flags=cv2.INTER_CUBIC, borderValue=background)
    out = img.astype(np.float32)
    if blur:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    out += rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)
