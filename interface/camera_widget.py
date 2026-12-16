"""Canlı görüntü ve yakalanan kare gösterimi.

Görüntüler yalnızca Qt üzerinden gösterilir (``cv2.imshow`` kullanılmaz;
OpenCV'nin headless paketi ile Qt eklenti çakışması önlenir).
Gösterim için ölçekleme yalnızca ekrandaki kopyaya uygulanır; kaydedilen
ve analiz edilen kare her zaman tam çözünürlüklü orijinaldir.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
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
    """En-boy oranını koruyarak görüntü gösteren etiket.

    ``image_clicked(x, y, button)``: tıklanan nokta **orijinal görüntü** koordinatlarında
    (button: 1 sol, 2 sağ). Görüntünün dışına tıklanırsa sinyal gönderilmez.
    """

    image_clicked = pyqtSignal(float, float, int)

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
        # Canlı analiz katmanı
        self.roi_fraction: float | None = None   # None → çerçeve çizilmez
        self.overlay = None                      # LiveDiameterResult | None
        self.estimate_text: str | None = None    # v0.28: tahmini kablo satırı (görüntünün altına)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background-color: #202020; color: #c0c0c0;")
        self.clear_image()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(960, 540)

    def show_frame(self, frame: np.ndarray) -> None:
        image = bgr_to_qimage(frame)
        if self.roi_fraction is not None:
            image = image.convertToFormat(QImage.Format_RGB32)
            draw_overlay(image, self.roi_fraction, self.overlay, self.estimate_text)
        self._pixmap = QPixmap.fromImage(image)
        self.image_size = (image.width(), image.height())
        self.frames_shown += 1
        self._rescale()

    def widget_to_image(self, wx: float, wy: float) -> tuple[float, float] | None:
        """Etiket koordinatını orijinal görüntü koordinatına çevirir (KeepAspectRatio, ortalı)."""
        if self.image_size is None:
            return None
        iw, ih = self.image_size
        k = min(self.width() / iw, self.height() / ih)
        sw, sh = iw * k, ih * k
        ox, oy = (self.width() - sw) / 2, (self.height() - sh) / 2
        x, y = (wx - ox) / k, (wy - oy) / k
        if not (0 <= x < iw and 0 <= y < ih):
            return None
        return x, y

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        pt = self.widget_to_image(event.pos().x(), event.pos().y())
        if pt is not None:
            self.image_clicked.emit(pt[0], pt[1], 2 if event.button() == Qt.RightButton else 1)
        super().mousePressEvent(event)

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


def format_number(value: float, digits: int) -> str:
    """Türkçe ondalık ayracı (virgül)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _mv_text(px, mm, label: str) -> str:
    text = f"{label}{format_number(px.value, 1)} px"
    if mm is not None and mm.value is not None:
        text += f" = {format_number(mm.value, 2)} mm"
        # Tek noktalı (TAHMİNİ) ölçekte ± yalnızca kenar saçılımıdır, ölçek hatasını
        # içermez; ekranda göstermek yanıltıcı olur. Doğrulanmış kalibrasyonda gösterilir.
        if mm.expanded_uncertainty is not None and mm.status.value == "OK":
            u = mm.expanded_uncertainty
            text += " ± <0,01" if u < 0.005 else f" ± {format_number(u, 2)}"   # v0.28: "± 0,00" yazılmaz
    return text


def diameter_text(result) -> str:
    """Çerçevenin üstünde gösterilecek kısa çap metni."""
    if result is None:
        return "Analiz bekleniyor…"
    px = result.diameter_px
    if px.value is None:
        return result.warnings[0] if result.warnings else px.status.message_tr
    is_round = result.kind is not None and result.kind.value == "ROUND"
    text = _mv_text(px, result.diameter_mm, "Dış Ø " if is_round else "Ø ")
    inner = getattr(result, "inner_diameter_px", None)
    if inner is not None and inner.value is not None:
        text += "  |  " + _mv_text(inner, result.inner_diameter_mm, "İç Ø ")
    mm = result.diameter_mm
    if mm.value is None:
        text += "  |  mm: ölçek yok"
    elif mm.status.value != "OK":
        text += "  (TAHMİNİ)"
    votes, cands = getattr(result, "votes", ()), getattr(result, "candidates", ())
    if votes and len(cands) > 1:
        text += f"  [{len(votes)}/{len(cands)} yöntem]"
    return text


def draw_overlay(image: QImage, roi_fraction: float, result, estimate_text: str | None = None) -> None:
    """Çerçeve, bulunan kenarlar/daire ve çap metnini görüntünün üzerine çizer."""
    from image_processing.live_diameter import Roi, ShapeKind  # Qt'siz modül

    w, h = image.width(), image.height()
    roi = result.roi if result is not None else Roi.centered(w, h, roi_fraction)
    lw = max(2.0, w / 640.0 * 1.5)
    status = result.status.value if result is not None else None
    color = {"OK": QColor(0, 200, 0), "LOW_CONFIDENCE": QColor(255, 160, 0)}.get(
        status, QColor(230, 40, 40))
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(255, 220, 0), lw, Qt.DashLine)
    p.setPen(pen)
    p.drawRect(QRectF(roi.x, roi.y, roi.w, roi.h))

    objects = getattr(result, "objects", ()) if result is not None else ()
    if objects:
        font_id = QFont()
        font_id.setPixelSize(int(max(12, h / 40)))
        font_id.setBold(True)
        for i, o in enumerate(objects):
            col = color if i == 0 else QColor(0, 170, 255)
            for fit, style in ((o.outer, Qt.SolidLine), (o.inner, Qt.DashLine)):
                if fit is None:
                    continue
                (cx, cy) = fit.center
                p.save()
                p.translate(roi.x + cx, roi.y + cy)
                p.rotate(fit.angle_deg)
                p.setPen(QPen(col, lw * (1.4 if i == 0 else 1.0), style))
                ax, ay = fit.axes if fit.axes[0] > 0 else (fit.major, fit.minor)
                p.drawEllipse(QPointF(0, 0), ax / 2, ay / 2)
                p.restore()
            cx, cy = o.outer.center
            r = o.outer.major / 2
            p.setPen(QPen(col, max(1.0, lw * 0.8)))
            p.drawLine(QPointF(roi.x + cx - r, roi.y + cy), QPointF(roi.x + cx + r, roi.y + cy))
            p.setFont(font_id)
            p.drawText(QPointF(roi.x + cx + 0.72 * r, roi.y + cy - 0.72 * r), str(o.object_id))
    elif result is not None and result.kind is not None:
        p.setPen(QPen(color, lw))
        if result.kind is ShapeKind.ROUND and result.circle is not None:
            cx, cy, r = result.circle
            p.drawEllipse(QPointF(cx, cy), r, r)
            p.drawLine(QPointF(cx - r, cy), QPointF(cx + r, cy))   # ölçülen çap çizgisi
            p.drawLine(QPointF(cx, cy - 6 * lw), QPointF(cx, cy + 6 * lw))
        for a, b in result.edge_lines:
            p.drawLine(QPointF(*a), QPointF(*b))
        p.setPen(QPen(color, max(1.0, lw / 2)))
        rad = max(1.5, lw)
        step = max(1, len(result.edge_points) // 60)
        for x, y in result.edge_points[::step]:
            p.drawEllipse(QPointF(x, y), rad, rad)

    seed = getattr(result, "seed", None) if result is not None else None
    if seed is not None:   # tıklanan nokta: artı işareti
        sx, sy = seed
        p.setPen(QPen(QColor(255, 0, 255), lw))
        L = 10 * lw
        p.drawLine(QPointF(sx - L, sy), QPointF(sx + L, sy))
        p.drawLine(QPointF(sx, sy - L), QPointF(sx, sy + L))
        p.drawEllipse(QPointF(sx, sy), L * 0.5, L * 0.5)

    font = QFont()
    font.setPixelSize(int(max(14, h / 28)))
    font.setBold(True)
    p.setFont(font)
    text = diameter_text(result)
    metrics = p.fontMetrics()
    tw, th = metrics.horizontalAdvance(text) + 12, metrics.height() + 6
    ty = roi.y - th - 4 if roi.y - th - 4 >= 0 else roi.y + 4
    p.fillRect(QRectF(roi.x, ty, tw, th), QColor(0, 0, 0, 170))
    p.setPen(color if result is not None else QColor(255, 220, 0))
    p.drawText(QRectF(roi.x + 6, ty, tw, th), Qt.AlignVCenter | Qt.AlignLeft, text)
    if estimate_text and result is not None:     # v0.28: tahmini kablo, çerçevenin hemen altında
        tw2 = min(metrics.horizontalAdvance(estimate_text) + 12, w)
        ey = roi.y + roi.h + 4 if roi.y + roi.h + th + 4 <= h else h - th
        ex = max(0.0, min(float(roi.x), w - tw2))
        p.fillRect(QRectF(ex, ey, tw2, th), QColor(0, 0, 0, 190))
        p.setPen(QColor(120, 220, 255))
        p.drawText(QRectF(ex + 6, ey, tw2 - 6, th), Qt.AlignVCenter | Qt.AlignLeft, estimate_text)
    p.end()
