"""İç parametre (K) ve mercek bozulması kalibrasyonu (OpenCV ``calibrateCamera``).

Hedef: düz bir yüzeye yapıştırılmış basılı satranç tahtası (iç köşe sayısı ``pattern=(sütun, satır)``,
kare kenarı ``square_mm`` — basılı tahtada kumpasla ölçülmeli; yazıcı ölçeği %1 sapabilir).
En az 10–15 farklı açı/konumda görüntü; tahta görüntünün köşelerini de kapsamalı.

Kalite kriterleri (başlangıç önerisi, kameraya göre doğrulanmalı): yeniden izdüşüm RMS < 0,5 px iyi,
0,5–1,0 px kabul edilebilir, > 1,0 px → yeniden çekim. Köşelerin görüntü kapsaması < %50 ise uyarı
(kenarlardaki bozulma tahmin edilemez).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

RMS_GOOD_PX = 0.5
RMS_MAX_PX = 1.0
MIN_VIEWS = 8
MIN_COVERAGE = 0.5


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class IntrinsicCalibration:
    image_size: tuple[int, int]                 # (genişlik, yükseklik)
    camera_matrix: tuple[tuple[float, ...], ...]
    dist_coeffs: tuple[float, ...]
    rms_px: float
    per_view_rms_px: tuple[float, ...]
    n_views: int
    coverage: float                             # köşelerin kapladığı görüntü alanı oranı (ızgara hücreleri)
    pattern: tuple[int, int]
    square_mm: float
    warnings: tuple[str, ...] = field(default_factory=tuple)
    target: str = "SATRANC"                     # SATRANC (satranç tahtası) | CHARUCO
    board: dict | None = None                   # ChArUco tahta tanımı (calibration.charuco.BoardSpec.as_dict)

    @property
    def K(self) -> np.ndarray:
        return np.array(self.camera_matrix, np.float64)

    @property
    def D(self) -> np.ndarray:
        return np.array(self.dist_coeffs, np.float64)

    @property
    def quality(self) -> str:
        if self.rms_px <= RMS_GOOD_PX and self.coverage >= MIN_COVERAGE:
            return "IYI"
        if self.rms_px <= RMS_MAX_PX:
            return "KABUL"
        return "RED"

    def as_dict(self) -> dict:
        return {"image_size": list(self.image_size), "camera_matrix": [list(r) for r in self.camera_matrix],
                "dist_coeffs": list(self.dist_coeffs), "rms_px": self.rms_px,
                "per_view_rms_px": list(self.per_view_rms_px), "n_views": self.n_views, "coverage": self.coverage,
                "pattern": list(self.pattern), "square_mm": self.square_mm, "quality": self.quality,
                "warnings": list(self.warnings), "target": self.target, "board": self.board}

    @classmethod
    def from_dict(cls, d: dict) -> "IntrinsicCalibration":
        return cls(tuple(d["image_size"]), tuple(tuple(r) for r in d["camera_matrix"]), tuple(d["dist_coeffs"]),
                   float(d["rms_px"]), tuple(d.get("per_view_rms_px", ())), int(d["n_views"]),
                   float(d.get("coverage", 0.0)), tuple(d["pattern"]), float(d["square_mm"]),
                   tuple(d.get("warnings", ())), d.get("target", "SATRANC"), d.get("board"))


def board_object_points(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    cols, rows = pattern
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return g


def find_corners(image: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Alt piksel iç köşeler (N, 1, 2) veya bulunamazsa None."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
        if ok:
            return c.astype(np.float32)
    ok, c = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    return cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), crit)


def _coverage(corner_sets: list[np.ndarray], size: tuple[int, int], cells: int = 8) -> float:
    w, h = size
    occ = np.zeros((cells, cells), bool)
    for c in corner_sets:
        p = c.reshape(-1, 2)
        ix = np.clip((p[:, 0] / w * cells).astype(int), 0, cells - 1)
        iy = np.clip((p[:, 1] / h * cells).astype(int), 0, cells - 1)
        occ[iy, ix] = True
    return float(occ.mean())


def calibrate(images: list[np.ndarray], pattern: tuple[int, int], square_mm: float,
              min_views: int = MIN_VIEWS, model: str = "k1k2p1p2k3") -> tuple[IntrinsicCalibration, list[int]]:
    """Dönüş: (kalibrasyon, köşesi bulunamayan görüntü indeksleri).

    ``model``: "k1k2p1p2k3" (OpenCV varsayılanı) veya "k1k2" (az görüntüde daha kararlı: teğetsel ve k3 sabit 0).
    """
    if square_mm <= 0:
        raise CalibrationError("Kare kenarı pozitif olmalı")
    obj = board_object_points(pattern, square_mm)
    objp, imgp, failed = [], [], []
    size = None
    for i, im in enumerate(images):
        s = (im.shape[1], im.shape[0])
        if size is None:
            size = s
        elif s != size:
            raise CalibrationError(f"Görüntü {i} boyutu {s}, diğerleri {size}: tüm görüntüler aynı çözünürlükte olmalı")
        c = find_corners(im, pattern)
        if c is None:
            failed.append(i)
            continue
        objp.append(obj)
        imgp.append(c)
    if len(imgp) < min_views:
        raise CalibrationError(f"Yalnızca {len(imgp)} görüntüde tahta bulundu (en az {min_views} gerekli)")
    calib = calibrate_from_points(objp, imgp, size, model=model, pattern=pattern, square_mm=square_mm,
                                  n_failed=len(failed))
    return calib, failed


def calibrate_from_points(objp: list[np.ndarray], imgp: list[np.ndarray], size: tuple[int, int],
                          model: str = "k1k2p1p2k3", pattern: tuple[int, int] = (0, 0), square_mm: float = 0.0,
                          n_failed: int = 0, target: str = "SATRANC", board: dict | None = None
                          ) -> IntrinsicCalibration:
    """Hazır nesne/görüntü nokta kümelerinden ``calibrateCamera`` + kalite ölçüleri (satranç ve ChArUco ortak)."""
    flags = 0
    if model == "k1k2":
        flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objp, imgp, size, None, None, flags=flags)
    per_view = []
    for o, ip, rv, tv in zip(objp, imgp, rvecs, tvecs, strict=True):
        proj, _ = cv2.projectPoints(o, rv, tv, K, D)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
    cov = _coverage(imgp, size)
    warns = []
    if rms > RMS_MAX_PX:
        warns.append(f"Yeniden izdüşüm hatası yüksek ({rms:.2f} px > {RMS_MAX_PX}): görüntüleri yeniden çekin")
    if cov < MIN_COVERAGE:
        warns.append(f"Tahta görüntünün yalnızca %{cov * 100:.0f}'ini kapladı: kenar ve köşelerde de çekim yapın")
    if n_failed:
        warns.append(f"{n_failed} görüntüde tahta bulunamadı ve atlandı")
    return IntrinsicCalibration(size, tuple(tuple(float(v) for v in r) for r in K),
                                tuple(float(v) for v in D.reshape(-1)), float(rms), tuple(per_view), len(imgp),
                                cov, tuple(pattern), float(square_mm), tuple(warns), target, board)


def undistort_image(image: np.ndarray, calib: IntrinsicCalibration) -> np.ndarray:
    """Aynı K ile düzeltilmiş görüntü (piksel ölçeği merkezde korunur; pim regresyonu düzeltilmiş görüntüde yapılmalı)."""
    if (image.shape[1], image.shape[0]) != tuple(calib.image_size):
        raise CalibrationError(f"Görüntü boyutu {image.shape[1]}×{image.shape[0]}, kalibrasyon {calib.image_size}")
    return cv2.undistort(image, calib.K, calib.D, None, calib.K)


def undistort_points(points: np.ndarray, calib: IntrinsicCalibration) -> np.ndarray:
    """Piksel noktalarını (N, 2) düzeltilmiş piksel koordinatlarına taşır (P = K)."""
    p = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, calib.K, calib.D, P=calib.K).reshape(-1, 2)
