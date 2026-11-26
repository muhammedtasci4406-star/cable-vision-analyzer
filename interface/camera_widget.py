"""Canlı görüntü ve yakalanan kare gösterimi.

Görüntüler yalnızca Qt üzerinden gösterilir (``cv2.imshow`` kullanılmaz;
OpenCV'nin headless paketi ile Qt eklenti çakışması önlenir).
Gösterim için ölçekleme yalnızca ekrandaki kopyaya uygulanır; kaydedilen
ve analiz edilen kare her zaman tam çözünürlüklü orijinaldir.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QLabel, QSizePolicy, QWidget


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """BGR/BGRA/gri ``uint8`` diziyi bağımsız (kopyalanmış) bir QImage'a çevirir."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Boş görüntü")
    if frame.dtype != np.uint8:
        raise ValueError(f"Yalnızca uint8 desteklenir, gelen: {frame.dtype}")
    if frame.ndim == 2:
        h, w = frame.shape
        data = np.ascontiguousarray(frame)
        image = QImage(data.data, w, h, data.strides[0], QImage.Format_Grayscale8)
    elif frame.ndim == 3 and frame.shape[2] == 3:
        h, w, _ = frame.shape
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        h, w, _ = frame.shape
        rgba = np.ascontiguousarray(frame[:, :, [2, 1, 0, 3]])
        image = QImage(rgba.data, w, h, rgba.strides[0], QImage.Format_RGBA8888)
    else:
        raise ValueError(f"Desteklenmeyen görüntü biçimi: {frame.shape}")
    # copy(): QImage numpy belleğine referans tutmasın
    return image.copy()


class ImageView(QLabel):
    """En-boy oranını koruyarak görüntü gösteren etiket."""

    def __init__(
        self, placeholder: str, smooth: bool = True, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        # Canlı önizlemede hızlı ölçekleme, yakalanan karede yumuşak ölçekleme
        self._mode = Qt.SmoothTransformation if smooth else Qt.FastTransformation
        self._placeholder = placeholder
        self._pixmap: QPixmap | None = None
        self.image_size: tuple[int, int] | None = None  # (genişlik, yükseklik) orijinal
        self.frames_shown = 0
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #202020; color: #c0c0c0;")
        self.clear_image()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(960, 540)

    def show_frame(self, frame: np.ndarray) -> None:
        image = bgr_to_qimage(frame)
        self._pixmap = QPixmap.fromImage(image)
        self.image_size = (image.width(), image.height())
        self.frames_shown += 1
        self._rescale()

    def clear_image(self, text: str | None = None) -> None:
        self._pixmap = None
        self.image_size = None
        self.setPixmap(QPixmap())
        self.setText(text or self._placeholder)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None:
            return
        self.setPixmap(
            self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, self._mode)
        )
