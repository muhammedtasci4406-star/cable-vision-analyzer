"""ChArUco tahtası: üretim (gerçek mm ölçüsünde PDF/PNG), algılama ve iç parametre kalibrasyonu.

Satranç tahtasına göre üstünlüğü: tahtanın tamamı görünmese de (kısmi görünüş, kenarlar) köşeler kimlikleriyle
bulunur; bu yüzden görüntünün köşeleri de kapsanabilir ve mercek bozulması daha iyi kestirilir.

Önemli: basılı tahtada kare kenarını KUMPASLA ölçün ve ``square_mm`` olarak o değeri girin (yazıcılar %0,5–1
ölçek hatası yapabilir). İşaretçi (marker) kenarı kare kenarıyla aynı oranda ölçeklenir.

Qt içe aktarmaz. OpenCV ≥ 4.7 ``cv2.aruco.CharucoDetector`` API'si kullanılır.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from calibration.intrinsics import MIN_VIEWS, CalibrationError, IntrinsicCalibration, calibrate_from_points

DICTIONARIES = ("DICT_4X4_50", "DICT_4X4_100", "DICT_5X5_100", "DICT_5X5_250", "DICT_6X6_250")
MIN_CORNERS_PER_VIEW = 6


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 7
    squares_y: int = 5
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: str = "DICT_5X5_100"

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("Tahta en az 3×3 kare olmalı")
        if not (0 < self.marker_mm < self.square_mm):
            raise ValueError("İşaretçi kenarı kare kenarından küçük ve pozitif olmalı")
        if self.dictionary not in DICTIONARIES:
            raise ValueError(f"Sözlük {DICTIONARIES} içinden olmalı")

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    @property
    def n_corners(self) -> int:
        return (self.squares_x - 1) * (self.squares_y - 1)

    def board(self):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), float(self.square_mm),
                                      float(self.marker_mm), d)

    def with_measured_square(self, measured_square_mm: float) -> "BoardSpec":
        """Basılı tahtada kumpasla ölçülen kare kenarına göre ölçeklenmiş tanım (işaretçi aynı oranda)."""
        if measured_square_mm <= 0:
            raise ValueError("Ölçülen kare kenarı pozitif olmalı")
        k = measured_square_mm / self.square_mm
        return BoardSpec(self.squares_x, self.squares_y, measured_square_mm, self.marker_mm * k, self.dictionary)

    def as_dict(self) -> dict:
        return {"squares_x": self.squares_x, "squares_y": self.squares_y, "square_mm": self.square_mm,
                "marker_mm": self.marker_mm, "dictionary": self.dictionary}

    @classmethod
    def from_dict(cls, d: dict) -> "BoardSpec":
        return cls(int(d["squares_x"]), int(d["squares_y"]), float(d["square_mm"]), float(d["marker_mm"]),
                   str(d.get("dictionary", "DICT_5X5_100")))


# ---------------------------------------------------------------- üretim


def board_image(spec: BoardSpec, px_per_mm: float = 20.0, margin_mm: float = 0.0) -> np.ndarray:
    """Gerçek ölçüde basılacak tahta görüntüsü (gri, uint8). ``px_per_mm`` = çözünürlük (20 ≈ 508 dpi)."""
    w_mm, h_mm = spec.size_mm
    w, h = int(round(w_mm * px_per_mm)), int(round(h_mm * px_per_mm))
    img = spec.board().generateImage((w, h), marginSize=0, borderBits=1)
    if margin_mm > 0:
        m = int(round(margin_mm * px_per_mm))
        img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    return img


def write_board_pdf(spec: BoardSpec, path: str | Path, px_per_mm: float = 20.0) -> Path:
    """A4 (gerekirse A3) sayfada %100 ölçekli tahta + ölçü notu. Yazdırırken "gerçek boyut / %100" seçilmeli."""
    from PIL import Image
    from reportlab.lib.pagesizes import A3, A4, landscape
    from reportlab.lib.units import mm
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    from reports.pdf_report import FONT, register_fonts

    w_mm, h_mm = spec.size_mm
    page = landscape(A4)
    if w_mm + 20 > page[0] / mm or h_mm + 40 > page[1] / mm:
        page = landscape(A3)
    if w_mm + 20 > page[0] / mm or h_mm + 40 > page[1] / mm:
        raise ValueError(f"Tahta ({w_mm:.0f}×{h_mm:.0f} mm) A3 sayfaya sığmıyor")
    register_fonts()
    font = FONT
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=page)
    x0 = (page[0] - w_mm * mm) / 2
    y0 = (page[1] - h_mm * mm) / 2 - 8 * mm
    c.drawImage(ImageReader(Image.fromarray(board_image(spec, px_per_mm))), x0, y0, w_mm * mm, h_mm * mm)
    c.setFont(font, 9)
    c.drawString(x0, y0 + h_mm * mm + 14 * mm,
                 f"ChArUco {spec.squares_x}×{spec.squares_y} kare, kare {spec.square_mm:g} mm, işaretçi "
                 f"{spec.marker_mm:g} mm, {spec.dictionary}. %100 / gerçek boyut yazdırın.")
    c.drawString(x0, y0 + h_mm * mm + 9 * mm,
                 "Basılı kare kenarını kumpasla ölçün ve kalibrasyonda o değeri girin. Tahtayı düz, sert bir "
                 "yüzeye yapıştırın.")
    # 100 mm kontrol çizgisi (yazıcı ölçeği denetimi)
    c.setLineWidth(0.6)
    yl = y0 - 8 * mm
    c.line(x0, yl, x0 + 100 * mm, yl)
    for t in (0, 50, 100):
        c.line(x0 + t * mm, yl - 2 * mm, x0 + t * mm, yl + 2 * mm)
    c.drawString(x0 + 102 * mm, yl - 1.2 * mm, "100 mm kontrol çizgisi")
    c.showPage()
    c.save()
    return path


# ---------------------------------------------------------------- algılama ve kalibrasyon


@dataclass(frozen=True)
class CharucoDetection:
    ids: np.ndarray            # (N,) köşe kimlikleri
    image_points: np.ndarray   # (N, 2) piksel (alt piksel)
    object_points: np.ndarray  # (N, 3) mm, tahta düzleminde (z = 0)
    n_markers: int

    @property
    def n(self) -> int:
        return len(self.ids)


def detect(image: np.ndarray, spec: BoardSpec, min_corners: int = MIN_CORNERS_PER_VIEW) -> CharucoDetection | None:
    """Tahta köşelerini bulur. Yetersiz (< ``min_corners``) veya tek doğru üzerindeyse None."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    board = spec.board()
    det = cv2.aruco.CharucoDetector(board)
    cc, ci, _mc, mi = det.detectBoard(gray)
    if cc is None or ci is None or len(ci) < min_corners:
        return None
    if board.checkCharucoCornersCollinear(ci):
        return None
    obj, img = board.matchImagePoints(cc, ci)
    return CharucoDetection(np.asarray(ci).reshape(-1).astype(int), np.asarray(img, np.float64).reshape(-1, 2),
                            np.asarray(obj, np.float64).reshape(-1, 3), 0 if mi is None else len(mi))


def calibrate_charuco(images: list[np.ndarray], spec: BoardSpec, min_views: int = MIN_VIEWS,
                      model: str = "k1k2p1p2k3") -> tuple[IntrinsicCalibration, list[int]]:
    """ChArUco görüntülerinden iç parametreler. Dönüş: (kalibrasyon, tahtası bulunamayan görüntü indeksleri)."""
    objp, imgp, failed = [], [], []
    size = None
    for i, im in enumerate(images):
        s = (im.shape[1], im.shape[0])
        if size is None:
            size = s
        elif s != size:
            raise CalibrationError(f"Görüntü {i} boyutu {s}, diğerleri {size}: tüm görüntüler aynı çözünürlükte olmalı")
        d = detect(im, spec)
        if d is None:
            failed.append(i)
            continue
        objp.append(d.object_points.astype(np.float32))
        imgp.append(d.image_points.astype(np.float32).reshape(-1, 1, 2))
    if len(imgp) < min_views:
        raise CalibrationError(f"Yalnızca {len(imgp)} görüntüde ChArUco tahtası bulundu (en az {min_views} gerekli)")
    assert size is not None
    calib = calibrate_from_points(objp, imgp, size, model=model, pattern=(spec.squares_x, spec.squares_y),
                                  square_mm=spec.square_mm, n_failed=len(failed), target="CHARUCO",
                                  board=spec.as_dict())
    return calib, failed
