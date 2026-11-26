"""Görüntü dosyası okuma/yazma.

``cv2.imwrite``/``cv2.imread`` Windows'ta ASCII dışı karakter içeren
yollarda (ör. ``C:\\Users\\Kullanıcı\\Masaüstü``) sessizce başarısız olur.
Bu yüzden kodlama bellekte ``cv2.imencode`` ile yapılır ve dosya Python ile
yazılır. Kaydedilen dosya geri okunarak piksel piksel doğrulanır.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.errors import ImageSaveError


def save_png(
    path: str | os.PathLike[str],
    image: np.ndarray,
    *,
    metadata: dict[str, Any] | None = None,
    compression: int = 3,
    verify: bool = True,
) -> Path:
    """Görüntüyü kayıpsız PNG olarak kaydeder.

    ``metadata`` verilirse aynı adla ``.json`` yan dosyası yazılır
    (kamera ayarları, zaman damgası vb. izlenebilirlik bilgileri).
    """
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ImageSaveError("Dosya uzantısı .png olmalıdır", detail=str(path))
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageSaveError("Kaydedilecek görüntü boş")
    if image.dtype not in (np.uint8, np.uint16):
        raise ImageSaveError("PNG için 8 veya 16 bit görüntü gereklidir", detail=str(image.dtype))

    ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, int(compression)])
    if not ok:
        raise ImageSaveError("PNG kodlaması başarısız oldu")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".png.tmp")
        with open(tmp, "wb") as fh:
            fh.write(buffer.tobytes())
        os.replace(tmp, path)
    except OSError as exc:
        raise ImageSaveError("Görüntü dosyası yazılamadı", detail=f"{path}: {exc}") from exc

    if verify:
        restored = load_image(path, unchanged=True)
        if restored.shape != image.shape or not np.array_equal(restored, image):
            raise ImageSaveError("Kaydedilen PNG doğrulanamadı (geri okunan veri farklı)")

    if metadata is not None:
        meta_path = path.with_suffix(".json")
        try:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(metadata, fh, ensure_ascii=False, indent=2, default=str)
        except OSError as exc:
            raise ImageSaveError("Üstveri dosyası yazılamadı", detail=f"{meta_path}: {exc}") from exc
    return path


def load_image(path: str | os.PathLike[str], *, unchanged: bool = False) -> np.ndarray:
    """Unicode yol güvenli görüntü okuma."""
    data = np.fromfile(str(path), dtype=np.uint8)
    flag = cv2.IMREAD_UNCHANGED if unchanged else cv2.IMREAD_COLOR
    image = cv2.imdecode(data, flag)
    if image is None:
        raise ImageSaveError("Görüntü dosyası okunamadı", detail=str(path))
    return image
