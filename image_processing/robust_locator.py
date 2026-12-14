"""Sağlam kablo bulucu (v0.8): tıklayarak seçme, zemin öğrenme, çoklu yöntem oylaması, takip.

Qt bağımsızdır. ``LiveLocator`` canlı analiz iş parçacığında yaşar ve durum tutar (öğrenilen zemin,
tıklanan nokta, son ölçümler). Ölçümün kendisi ``live_diameter`` içindeki alt-piksel profil/kenar
yöntemleriyle yapılır; bu modül yalnızca **nesnenin yerini bulmayı** ve **hangi sonucun
güvenilir olduğuna karar vermeyi** sağlamlaştırır.

Yöntemler (her karede, ROI içinde):

* ``KENAR`` — kenar tabanlı yuvarlak nesne dedektörü (uç kesit, halka); ``RoundTracker`` ile.
* ``ESIK``  — Otsu eşikleme silüeti (yan görünüş veya düz renkli kesit).
* ``ZEMIN`` — öğrenilmiş boş sahne karesinden fark (kablo yokken alınır). Zemin dokulu veya
  kabloyla aynı parlaklıkta olsa bile kabloyu ayırır. Kamera/ışık değişirse yeniden öğrenilmelidir.
* ``RENK``  — ROI kenarındaki zemin renginden Lab uzaklığı (parlaklığı zemine yakın renkli kablo).

Oylama: aynı görünüş (yuvarlak/yan) ve ±%3 (en az 3 px) içinde aynı çapı veren yöntemler birbirini
destekler. En çok desteklenen grup seçilir; grup içinde en hassas yöntemin sonucu raporlanır
(KENAR > ESIK > ZEMIN > RENK). Tek bir yöntem diğerleriyle çelişiyorsa sonuç LOW_CONFIDENCE olur.
Son ~2 s'deki tutarlı ölçümlerle uyum ek bir oy sayılır (takip). Takip medyanı yalnızca bilgi
olarak verilir; anlık ölçüm değerinin yerine geçmez.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from core.status import MeasurementStatus
from image_processing.live_diameter import (
    MIN_ROUND_FRACTION,
    LiveDiameterResult,
    Roi,
    ScaleCalibration,
    ShapeKind,
    _analyze_silhouette,
    _container_outside_roi,
    _failed,
    _round_result,
    finish_mask,
    promote_container,
)
from image_processing.round_detector import RoundTracker, detect_round_objects

PRECISION_ORDER = ("KENAR", "ESIK", "ZEMIN", "RENK")
METHOD_LABELS = {"KENAR": "kenar", "ESIK": "eşik", "ZEMIN": "zemin farkı", "RENK": "renk"}
AGREE_REL = 0.03
AGREE_ABS_PX = 3.0
BG_MIN_DIFF = 18.0            # gri düzey; altındaki farklar gürültü/ışık oynamasıdır
COLOR_MIN_DE = 12.0           # Lab ΔE
TRACK_WINDOW_S = 2.0
TRACK_MIN_N = 5               # kararlılık için gereken ölçüm sayısı
TRACK_MAX_S = 6.0             # yavaş bilgisayarda pencere en çok bu kadar uzar


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(binary)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out


def background_mask(crop_bgr: np.ndarray, bg_crop: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Zemin farkı maskesi ve fark görüntüsü (0..255)."""
    a = cv2.GaussianBlur(crop_bgr, (5, 5), 0).astype(np.int16)
    diff = np.abs(a - bg_crop.astype(np.int16)).max(axis=2).astype(np.uint8)
    otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(BG_MIN_DIFF, float(otsu))
    binary = np.where(diff > thr, 255, 0).astype(np.uint8)
    if not binary.any():
        return None, diff
    return _fill_holes(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))), diff


def color_mask(crop_bgr: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """ROI kenarındaki baskın zemin renginden Lab uzaklığı (ΔE) ile ön plan maskesi."""
    lab = cv2.cvtColor(cv2.GaussianBlur(crop_bgr, (5, 5), 0).astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    ref = np.median(border, axis=0)
    de = np.linalg.norm(lab - ref, axis=2)
    # kenarın kendisi homojen değilse (zemin desenli / kablo kenara değiyor) kenarın %75'i referansa yakın olmalı
    de_border = np.linalg.norm(border - ref, axis=1)
    if np.percentile(de_border, 60) > COLOR_MIN_DE:
        return None, np.zeros(de.shape, np.uint8)
    img = np.clip(de * 2.5, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(COLOR_MIN_DE * 2.5, float(otsu))
    binary = np.where(img > thr, 255, 0).astype(np.uint8)
    if not binary.any():
        return None, img
    return _fill_holes(cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))), img


def _agree(a: LiveDiameterResult, b: LiveDiameterResult) -> bool:
    if a.kind is not b.kind:
        return False
    da, db = a.diameter_px.value, b.diameter_px.value
    return abs(da - db) <= max(AGREE_ABS_PX, AGREE_REL * max(da, db))


def _contains_seed(r: LiveDiameterResult, seed: tuple[float, float]) -> bool:
    """Sonucun geometrisi tıklanan noktayı içeriyor mu (tam kare koordinatları)?"""
    sx, sy = seed
    if r.kind is ShapeKind.ROUND and r.circle is not None:
        cx, cy, rr = r.circle
        return math.hypot(sx - cx, sy - cy) <= rr * 1.05
    if r.kind is ShapeKind.SIDE and len(r.edge_lines) == 2 and r.diameter_px.value:
        d = []
        for (a, b) in r.edge_lines:
            ax, ay = a
            bx, by = b
            L = math.hypot(bx - ax, by - ay) or 1.0
            d.append(abs((bx - ax) * (ay - sy) - (ax - sx) * (by - ay)) / L)
        return max(d) <= r.diameter_px.value * 1.05
    return False


class LiveLocator:
    def __init__(self, clock=time.monotonic) -> None:
        self.clock = clock
        self.background: np.ndarray | None = None      # bulanıklaştırılmış BGR (uint8), tam kare
        self._bg_acc: np.ndarray | None = None
        self._bg_n = 0
        self._bg_target = 0
        self.seed: tuple[float, float] | None = None   # tam kare koordinatı
        self.use_background = True
        self.use_color = True
        self._track: deque = deque()

    # --- zemin ---------------------------------------------------------------
    @property
    def learning(self) -> bool:
        return self._bg_target > 0

    def start_learning(self, n_frames: int = 8) -> None:
        self._bg_acc, self._bg_n, self._bg_target = None, 0, max(1, int(n_frames))

    def feed_learning(self, frame: np.ndarray) -> bool:
        """Öğrenme karesi ekler; öğrenme bittiyse True."""
        f = cv2.GaussianBlur(frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR),
                             (5, 5), 0).astype(np.float32)
        if self._bg_acc is None or self._bg_acc.shape != f.shape:
            self._bg_acc, self._bg_n = np.zeros_like(f), 0
        self._bg_acc += f
        self._bg_n += 1
        if self._bg_n >= self._bg_target:
            self.background = np.clip(self._bg_acc / self._bg_n, 0, 255).astype(np.uint8)
            self._bg_acc, self._bg_target = None, 0
            return True
        return False

    def clear_background(self) -> None:
        self.background = None
        self._bg_acc, self._bg_target = None, 0

    def set_seed(self, seed: tuple[float, float] | None) -> None:
        self.seed = None if seed is None else (float(seed[0]), float(seed[1]))
        self._track.clear()

    # --- analiz --------------------------------------------------------------
    def analyze(self, frame: np.ndarray, roi: Roi, scale: ScaleCalibration | None = None,
                tracker: RoundTracker | None = None) -> LiveDiameterResult:
        t0 = time.perf_counter()
        h_img, w_img = frame.shape[:2]
        if self.seed is not None:      # çerçeve tıklanan noktaya taşınır
            sx, sy = self.seed
            x = int(min(max(sx - roi.w / 2, 0), max(0, w_img - roi.w)))
            y = int(min(max(sy - roi.h / 2, 0), max(0, h_img - roi.h)))
            roi = Roi(x, y, roi.w, roi.h)
        roi = roi.clipped(w_img, h_img)
        if roi.w < 20 or roi.h < 20:
            return _failed(roi, MeasurementStatus.INVALID, "Çerçeve çok küçük", t0)
        bgr = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        crop = bgr[roi.y:roi.y + roi.h, roi.x:roi.x + roi.w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        seed_l = None if self.seed is None else (self.seed[0] - roi.x, self.seed[1] - roi.y)
        notes: list[str] = []
        results: dict[str, LiveDiameterResult] = {}

        # 1) KENAR
        if tracker is not None:
            objs = tracker.update(gray)
            full, next_s = tracker.last_was_full_scan, tracker.seconds_to_next_scan()
        else:
            objs, full, next_s = detect_round_objects(gray, weak_outer=True), True, None
        min_d = MIN_ROUND_FRACTION * min(roi.w, roi.h)
        objs = [o for o in objs if o.outer_d.value is not None and o.outer_d.value >= min_d]
        if seed_l is not None:
            hit = [o for o in objs if math.hypot(o.center[0] - seed_l[0], o.center[1] - seed_l[1]) <= o.radius]
            if hit:   # tıklanan noktayı içeren en büyük nesne (kılıf) birincil
                hit.sort(key=lambda o: -o.radius)
                objs = hit + [o for o in objs if o not in hit]
            else:
                objs = []
        else:
            objs = promote_container(objs)
        if objs:
            r = _round_result(roi, objs, scale, t0, full, next_s)
            if seed_l is None and full and (roi.w < w_img or roi.h < h_img) and \
                    _container_outside_roi(frame, roi, objs[0]):
                r = replace(r, status=MeasurementStatus.LOW_CONFIDENCE, warnings=(
                    "Çerçevenin kenarlarına taşan büyük bir nesne var: ölçülen yuvarlak, kablonun İÇİNDEKİ bir "
                    "damar olabilir. Çerçeveyi büyütün veya kabloya tıklayın.",) + r.warnings)
            results["KENAR"] = r

        # 2) ESIK
        results["ESIK"] = _analyze_silhouette(roi, gray, scale, t0, seed=seed_l)

        # 3) ZEMIN
        if self.use_background and self.background is not None:
            if self.background.shape[:2] != (h_img, w_img):
                notes.append("Öğrenilen zemin farklı çözünürlükte; yeniden öğrenin")
            else:
                bgc = self.background[roi.y:roi.y + roi.h, roi.x:roi.x + roi.w]
                m, diff = background_mask(crop, bgc)
                if m is None:
                    notes.append("Zemin farkı yok: çerçevede zeminden farklı nesne görünmüyor")
                else:
                    if np.count_nonzero(m) > 0.85 * m.size:
                        notes.append("Görüntünün çoğu öğrenilen zeminden farklı: kamera/ışık değişmiş olabilir, "
                                     "zemini yeniden öğrenin")
                    seg = finish_mask(gray, m, seed_l)
                    if seg is not None:
                        results["ZEMIN"] = _analyze_silhouette(roi, gray, scale, t0, seg=seg, profile=diff)

        # 4) RENK
        if self.use_color:
            m, img = color_mask(crop)
            if m is not None:
                seg = finish_mask(gray, m, seed_l)
                if seg is not None:
                    results["RENK"] = _analyze_silhouette(roi, gray, scale, t0, seg=seg, profile=img)

        return self._vote(results, roi, notes, t0)

    def _vote(self, results: dict[str, LiveDiameterResult], roi: Roi, notes: list[str], t0: float):
        valid = {k: r for k, r in results.items() if r.diameter_px.value is not None and r.kind is not None}
        cands = tuple((k, r.kind.value, float(r.diameter_px.value)) for k, r in valid.items())
        seed = self.seed
        if not valid:
            base = results.get("KENAR") or results.get("ESIK") or _failed(
                roi, MeasurementStatus.CABLE_NOT_FOUND, "Çerçevede kablo bulunamadı", t0)
            msgs = [r.warnings[0] for r in results.values() if r.warnings]
            hint = "Kabloya tıklayın veya kablo yokken 'Zemini öğren' ile zemini tanıtın."
            return replace(base, warnings=tuple(dict.fromkeys(msgs + notes + [hint])), candidates=cands, seed=seed,
                           roi=roi, processing_ms=(time.perf_counter() - t0) * 1000)
        now = self.clock()
        # Son 2 s tutulur; kare hızı düşükse (ör. 2 kare/s) kararlılık için en az TRACK_MIN_N ölçüm kalacak şekilde
        # pencere en çok TRACK_MAX_S'e uzar (aksi hâlde yavaş bilgisayarda "kararlı" hiç oluşmaz).
        while self._track and (now - self._track[0][0] > TRACK_MAX_S or
                               (now - self._track[0][0] > TRACK_WINDOW_S and len(self._track) >= TRACK_MIN_N)):
            self._track.popleft()
        track_med = None
        if len(self._track) >= 3:
            kinds = [t[1] for t in self._track]
            kind = max(set(kinds), key=kinds.count)
            track_med = (kind, float(np.median([t[2] for t in self._track if t[1] == kind])))

        def score(k):
            r = valid[k]
            group = [j for j in valid if _agree(valid[j], r)]
            s = len(group) + (0.5 if r.status is MeasurementStatus.OK else 0.0)
            if seed is not None and _contains_seed(r, seed):
                s += 2.0          # kullanıcının tıkladığı nesne
            if track_med is not None and r.kind.value == track_med[0] and \
                    abs(r.diameter_px.value - track_med[1]) <= max(AGREE_ABS_PX, 0.05 * track_med[1]):
                s += 1.0
            return s, group

        scored = {k: score(k) for k in valid}
        best_score = max(v[0] for v in scored.values())
        top = [k for k in valid if scored[k][0] == best_score]
        group = scored[top[0]][1]
        chosen = min(group, key=PRECISION_ORDER.index)
        r = valid[chosen]
        warnings = list(r.warnings)
        status = r.status
        others = [k for k in valid if k not in group]
        if seed is not None and _contains_seed(r, seed) and others:
            warnings.append("Tıklanan nesne ölçüldü; diğer yöntemler başka nesne buldu (" + ", ".join(
                f"{METHOD_LABELS[k]} {valid[k].diameter_px.value:.0f} px" for k in others) + ")")
            others = []
        elif len(valid) >= 2 and len(group) == 1:
            status = MeasurementStatus.LOW_CONFIDENCE
            warnings.insert(0, "Yöntemler uyuşmuyor (" + ", ".join(
                f"{METHOD_LABELS[k]} {valid[k].diameter_px.value:.0f} px" for k in valid) +
                "): kabloya tıklayın veya zemini öğrenin")
        elif others:
            warnings.append("Uyuşmayan yöntem: " + ", ".join(
                f"{METHOD_LABELS[k]} {valid[k].diameter_px.value:.0f} px" for k in others))
        warnings += notes
        # takip
        d = float(r.diameter_px.value)
        if track_med is not None and (r.kind.value != track_med[0] or
                                      abs(d - track_med[1]) > max(AGREE_ABS_PX, 0.05 * track_med[1])):
            if len(group) >= 2:          # iyi desteklenen yeni nesne: takibi yeniden başlat
                self._track.clear()
        self._track.append((now, r.kind.value, d))
        same = [t[2] for t in self._track if t[1] == r.kind.value]
        med = float(np.median(same))
        std = float(np.std(same, ddof=1)) if len(same) > 1 else 0.0
        track = {"n": float(len(same)), "median_px": med, "std_px": std,
                 "stable": float(len(same) >= TRACK_MIN_N and std <= max(0.5, 0.01 * med))}
        return replace(r, status=status, warnings=tuple(dict.fromkeys(warnings)), method=chosen,
                       votes=tuple(sorted(group, key=PRECISION_ORDER.index)), candidates=cands, seed=seed,
                       track=track, processing_ms=(time.perf_counter() - t0) * 1000)
