"""Düzlem kalibrasyonu: görüntü pikseli → ölçüm düzleminde mm (homografi), X/Y ölçek ve eğiklik.

Kullanım: ChArUco (veya satranç) tahtası kablonun ölçüleceği düzleme — yan görünüşte kablo EKSENİ
yüksekliğine (altına kablo yarıçapı kadar altlık koyarak) — konur ve tek görüntü alınır. Tahta düzlemi ile
ölçüm düzlemi arasındaki yükseklik farkı Δz, ölçeği yaklaşık Δz/Z oranında değiştirir (Z: kamera mesafesi);
ör. Z = 150 mm, Δz = 5 mm → %3,3. Bu fark yazılımla görülemez; kurulum talimatıdır.

Koordinat sistemi: iç kalibrasyon (mercek) varsa canlı görüntü zaten düzeltilir (``calibration.undistort``),
ölçüm noktaları da DÜZELTİLMİŞ piksel koordinatındadır. H bu koordinatlarda tanımlıdır; ölçüm sırasında
noktalar yeniden düzeltilmez. Ham kareden kalibrasyon yapılırken köşeler önce düzeltilir
(``points_undistorted=False``); zaten düzeltilmiş kareden yapılıyorsa ``points_undistorted=True``. Yerel ölçek, H'nin bir noktadaki Jacobian'ından gelir; X ve Y ölçekleri
ve eksenler arası açı ayrı ayrı raporlanır (kare olmayan piksel / eğik düzlem bunlardan görünür).

Kalite: tahta noktalarının homografiye göre artığı (mm, RMS ve en büyük), noktaların görüntüyü kaplama oranı,
eğiklik açısı (iç kalibrasyon varsa). Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from calibration.intrinsics import IntrinsicCalibration, undistort_points

MIN_POINTS = 12
RMS_GOOD_PX = 0.15         # tahta köşelerinin homografi artığı, piksel cinsinden (ölçekten bağımsız)
RMS_MAX_PX = 0.5
MAX_TILT_DEG = 5.0          # daha eğik düzlemde perspektif yerel ölçeği konumdan konuma belirgin değiştirir
MIN_PLANE_COVERAGE = 0.15   # noktaların dışbükey zarfı / görüntü alanı


class PlaneCalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class PlaneCalibration:
    homography: tuple[tuple[float, ...], ...]    # görüntü px (düzeltilmiş) → düzlem mm
    image_size: tuple[int, int]
    n_points: int
    rms_mm: float
    max_mm: float
    coverage: float
    hull_px: tuple[tuple[float, float], ...]     # kalibre edilen bölgenin dışbükey zarfı (px)
    sx_mm_per_px: float                          # görüntü merkezinde X yönü ölçeği
    sy_mm_per_px: float                          # görüntü merkezinde Y yönü ölçeği
    axis_angle_deg: float                        # X ve Y piksel eksenlerinin düzlemdeki arası açı (90 ideal)
    tilt_deg: float | None                       # düzlem normali ile optik eksen arası açı (iç kalibrasyon varsa)
    intrinsics: IntrinsicCalibration | None = None
    board: dict | None = None
    calibration_id: str = ""
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    warnings: tuple[str, ...] = ()

    # ------------------------------------------------------------------ türetilmiş
    @property
    def H(self) -> np.ndarray:
        return np.array(self.homography, np.float64)

    @property
    def anisotropy(self) -> float:
        """sx/sy − 1 (kare olmayan piksel veya eğik düzlem)."""
        return self.sx_mm_per_px / self.sy_mm_per_px - 1.0

    @property
    def rms_px(self) -> float:
        return self.rms_mm / math.sqrt(self.sx_mm_per_px * self.sy_mm_per_px)

    @property
    def quality(self) -> str:
        if self.rms_px > RMS_MAX_PX or (self.tilt_deg is not None and self.tilt_deg > 3 * MAX_TILT_DEG):
            return "RED"
        if (self.rms_px <= RMS_GOOD_PX and self.coverage >= MIN_PLANE_COVERAGE
                and (self.tilt_deg is None or self.tilt_deg <= MAX_TILT_DEG)):
            return "IYI"
        return "KABUL"

    # ------------------------------------------------------------------ dönüşümler
    @staticmethod
    def _prep(pts_px) -> np.ndarray:
        return np.asarray(pts_px, np.float64).reshape(-1, 2)

    def to_plane(self, pts_px) -> np.ndarray:
        """Piksel noktaları (N, 2) → düzlemde mm (N, 2)."""
        p = self._prep(pts_px)
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def jacobian(self, pt_px) -> np.ndarray:
        """Bir noktada d(mm)/d(px) (2×2), düzeltilmiş piksel koordinatlarında."""
        x, y = self._prep(pt_px)[0]
        H = self.H
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        u = H[0, 0] * x + H[0, 1] * y + H[0, 2]
        v = H[1, 0] * x + H[1, 1] * y + H[1, 2]
        return np.array([[(H[0, 0] * w - u * H[2, 0]) / w ** 2, (H[0, 1] * w - u * H[2, 1]) / w ** 2],
                         [(H[1, 0] * w - v * H[2, 0]) / w ** 2, (H[1, 1] * w - v * H[2, 1]) / w ** 2]])

    def scale_along(self, pt_px, direction) -> float:
        """``pt_px`` noktasında ``direction`` (piksel) yönünde mm/px."""
        d = np.asarray(direction, np.float64).reshape(2)
        d = d / max(float(np.hypot(*d)), 1e-12)
        return float(np.hypot(*(self.jacobian(pt_px) @ d)))

    def inside(self, pts_px) -> np.ndarray:
        """Noktalar kalibre edilen bölgenin (zarf) içinde mi? (2 px tolerans)"""
        hull = np.asarray(self.hull_px, np.float32).reshape(-1, 1, 2)
        p = np.asarray(pts_px, np.float64).reshape(-1, 2)
        return np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) >= -2.0 for x, y in p])

    def distance_mm(self, p1_px, p2_px, u_point_px: float | None = None) -> tuple[float, float, list[str]]:
        """İki nokta arası düzlem uzaklığı. Dönüş: (mm, standart belirsizlik mm, notlar).

        Belirsizlik: her nokta için homografi artığı (rms_mm) ve verilirse nokta konum belirsizliği
        (``u_point_px`` × yerel ölçek); iki nokta bağımsız varsayılır.
        """
        a, b = self.to_plane([p1_px, p2_px])
        dist = float(np.hypot(*(b - a)))
        u_pt = self.rms_mm
        if u_point_px is not None:
            s = 0.5 * (self.scale_along(p1_px, np.subtract(p2_px, p1_px))
                       + self.scale_along(p2_px, np.subtract(p2_px, p1_px)))
            u_pt = math.hypot(u_pt, u_point_px * s)
        notes = []
        if not self.inside([p1_px, p2_px]).all():
            notes.append("Nokta kalibre edilen tahta bölgesinin dışında (ekstrapolasyon): sonuç daha belirsiz")
        return dist, math.sqrt(2.0) * u_pt, notes

    # ------------------------------------------------------------------ kayıt
    def as_dict(self) -> dict:
        return {"format_version": 1, "calibration_id": self.calibration_id,
                "homography": [list(r) for r in self.homography], "image_size": list(self.image_size),
                "n_points": self.n_points, "rms_mm": self.rms_mm, "max_mm": self.max_mm, "coverage": self.coverage,
                "hull_px": [list(p) for p in self.hull_px], "sx_mm_per_px": self.sx_mm_per_px,
                "sy_mm_per_px": self.sy_mm_per_px, "axis_angle_deg": self.axis_angle_deg, "tilt_deg": self.tilt_deg,
                "intrinsics": self.intrinsics.as_dict() if self.intrinsics else None, "board": self.board,
                "created": self.created, "quality": self.quality, "rms_px": self.rms_px, "warnings": list(self.warnings)}

    @classmethod
    def from_dict(cls, d: dict) -> "PlaneCalibration":
        return cls(tuple(tuple(r) for r in d["homography"]), tuple(d["image_size"]), int(d["n_points"]),
                   float(d["rms_mm"]), float(d["max_mm"]), float(d["coverage"]),
                   tuple(tuple(p) for p in d["hull_px"]), float(d["sx_mm_per_px"]), float(d["sy_mm_per_px"]),
                   float(d["axis_angle_deg"]), d.get("tilt_deg"),
                   IntrinsicCalibration.from_dict(d["intrinsics"]) if d.get("intrinsics") else None,
                   d.get("board"), d.get("calibration_id", ""), d.get("created", ""), tuple(d.get("warnings", ())))


def calibrate_plane(image_points, object_points_mm, image_size: tuple[int, int],
                    intrinsics: IntrinsicCalibration | None = None, board: dict | None = None,
                    calibration_id: str = "", points_undistorted: bool = False) -> PlaneCalibration:
    """Tahta köşelerinden (px ↔ mm, z = 0) düzlem kalibrasyonu.

    ``points_undistorted``: köşeler zaten mercek düzeltmeli kareden alındıysa True (yeniden düzeltilmez).
    """
    img = np.asarray(image_points, np.float64).reshape(-1, 2)
    obj = np.asarray(object_points_mm, np.float64)
    if obj.size not in (2 * len(img), 3 * len(img)):
        raise PlaneCalibrationError("Görüntü ve nesne noktası sayıları eşleşmiyor")
    obj2 = obj.reshape(len(img), -1)[:, :2]
    if len(img) < MIN_POINTS:
        raise PlaneCalibrationError(f"Düzlem kalibrasyonu için en az {MIN_POINTS} eşleşen köşe gerekli ({len(img)})")
    if intrinsics is not None and tuple(intrinsics.image_size) != tuple(image_size):
        raise PlaneCalibrationError(f"İç kalibrasyon {intrinsics.image_size} için; görüntü {image_size}")
    und = undistort_points(img, intrinsics) if (intrinsics is not None and not points_undistorted) else img
    H, _ = cv2.findHomography(und, obj2, 0)
    if H is None:
        raise PlaneCalibrationError("Homografi hesaplanamadı (noktalar doğrusal olabilir)")
    proj = cv2.perspectiveTransform(und.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.hypot(*(proj - obj2).T)
    rms, mx = float(np.sqrt(np.mean(err ** 2))), float(err.max())
    w, h = image_size
    hull = cv2.convexHull(img.astype(np.float32)).reshape(-1, 2)
    coverage = float(cv2.contourArea(hull)) / float(w * h)

    tilt = None
    if intrinsics is not None:
        ok, rvec, _tvec = cv2.solvePnP(np.column_stack([obj2, np.zeros(len(obj2))]), und, intrinsics.K, None)
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            tilt = float(math.degrees(math.acos(min(1.0, abs(R[2, 2])))))
    tmp = PlaneCalibration(tuple(tuple(float(v) for v in r) for r in H), (int(w), int(h)), len(img), rms, mx,
                           coverage, tuple((float(x), float(y)) for x, y in hull), 0.0, 0.0, 0.0, tilt,
                           intrinsics, board, calibration_id)
    centre = (w / 2.0, h / 2.0)
    J = tmp.jacobian(centre)
    sx, sy = float(np.hypot(*J[:, 0])), float(np.hypot(*J[:, 1]))
    ang = float(math.degrees(math.acos(np.clip(J[:, 0] @ J[:, 1] / (sx * sy), -1, 1))))
    warns = []
    rms_px = rms / math.sqrt(sx * sy)
    if rms_px > RMS_MAX_PX:
        warns.append(f"Tahta artığı yüksek ({rms_px:.2f} px = {rms * 1000:.0f} µm RMS > {RMS_MAX_PX} px): tahta düz "
                     "değil, bulanık veya iç kalibrasyon eksik")
    if coverage < MIN_PLANE_COVERAGE:
        warns.append(f"Tahta görüntünün yalnızca %{coverage * 100:.0f}'ini kaplıyor: ölçüm bölgesi tahta içinde kalmalı")
    if tilt is not None and tilt > MAX_TILT_DEG:
        warns.append(f"Düzlem kameraya {tilt:.1f}° eğik (> {MAX_TILT_DEG}°): kamerayı ölçüm düzlemine dik hizalayın")
    if intrinsics is None:
        warns.append("İç kalibrasyon (mercek bozulması) yok: kenarlara doğru ölçek hatası artabilir")
    if abs(sx / sy - 1.0) > 0.01:
        warns.append(f"X/Y ölçek farkı %{abs(sx / sy - 1) * 100:.1f}: eğik düzlem veya kare olmayan piksel")
    return PlaneCalibration(tmp.homography, tmp.image_size, len(img), rms, mx, coverage, tmp.hull_px, sx, sy, ang,
                            tilt, intrinsics, board, calibration_id, warnings=tuple(warns))


def calibrate_plane_from_image(image: np.ndarray, spec, intrinsics: IntrinsicCalibration | None = None,
                               calibration_id: str = "", points_undistorted: bool = False) -> PlaneCalibration:
    """Tek ChArUco görüntüsünden düzlem kalibrasyonu (``spec``: ``calibration.charuco.BoardSpec``)."""
    from calibration.charuco import detect

    d = detect(image, spec)
    if d is None:
        raise PlaneCalibrationError("Görüntüde ChArUco tahtası bulunamadı (ya da çok az köşe görünüyor)")
    return calibrate_plane(d.image_points, d.object_points, (image.shape[1], image.shape[0]), intrinsics,
                           spec.as_dict(), calibration_id, points_undistorted)
