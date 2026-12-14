"""Canlı analiz iş parçacığı (v0.7).

v0.6'ya kadar canlı çap analizi ve kalite hesabı kamera iş parçacığında, kare okuma ile
aynı döngüde çalışıyordu. 1920×1080 karede bir analiz 40–150 ms sürdüğünde kamera
okuması bekliyor ve okuma hızı 30 FPS'ten ~13 FPS'e düşüyordu.

Şimdi:

* ``CameraWorker`` yalnızca kare okur ve önizlemeye gönderir (kamera hızında).
* ``AnalysisWorker`` kendi ``QThread``'inde çalışır. Kamera iş parçacığı her karede
  ``offer()`` çağırır; analiz meşgulse veya zamanı gelmemişse kare **atlanır** (kuyruk
  birikmez, gecikme büyümez). Böylece analiz yavaş olsa da önizleme akıcı kalır.
* Analiz durumu (takipçi, ölçek, ROI, AI) yalnızca bu iş parçacığında değiştirilir.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot

from image_processing.live_diameter import Roi, ScaleCalibration
from image_processing.quality import assess_quality
from image_processing.robust_locator import LiveLocator
from image_processing.round_detector import RoundTracker

log = logging.getLogger(__name__)


class AnalysisWorker(QObject):
    analysis_ready = pyqtSignal(object)         # LiveDiameterResult
    quality_ready = pyqtSignal(object)          # QualityReport
    ai_status = pyqtSignal(bool, str)
    error = pyqtSignal(str, str)
    background_status = pyqtSignal(bool, str)   # zemin öğrenildi mi, Türkçe açıklama
    # CVA 1.0 Faz 1: canlı analiz (AI dahil) hızı kamera okuma hızından AYRI raporlanır: (analiz/s, son süre ms)
    rate_updated = pyqtSignal(float, float)
    # Faz 3: AI aday önerisinin kendi süresi (ms) — yalnız AI çalıştığında (aday tarama anlarında) gönderilir
    ai_time_updated = pyqtSignal(float)
    _process = pyqtSignal(object, float, bool, bool)   # kare, zaman, canlı analiz?, kalite?

    def __init__(self) -> None:
        super().__init__()
        self._busy = threading.Event()
        self._lock = threading.Lock()
        self.live_enabled = False
        self.roi_fraction = 0.5
        self.scale: ScaleCalibration | None = None
        self.analysis_max_hz = 10.0
        self.quality_interval_s = 0.5
        self.last_result = None
        self.last_processing_ms: float | None = None
        self._rate_window_start: float | None = None
        self._rate_window_count = 0
        self._last_analysis_time = -1e9
        self._last_quality_time = -1e9
        self._tracker = RoundTracker(rescan_interval_s=2.0)
        self.locator = LiveLocator()         # v0.8: tıklama, zemin, oylama, takip
        self._bg_n = 8
        self._ai = None
        self._ai_enabled = False
        self._process.connect(self._run)

    # --- kamera iş parçacığından çağrılır (iş parçacığı güvenli) -----------

    def offer(self, frame: np.ndarray, now: float | None = None) -> bool:
        """Kareyi analize önerir. Kabul edilirse True (kare kopyalanmaz; çağıran değiştirmemeli)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._busy.is_set():
                return False
            # görev oranı ≤ %50: analiz T ms sürüyorsa iki başlangıç arası en az 2T (GIL'i kamera/arayüzle paylaşır)
            min_dt = max(1.0 / self.analysis_max_hz, 2.0 * (self.last_processing_ms or 0.0) / 1000.0)
            do_live = self.live_enabled and now - self._last_analysis_time >= min_dt
            do_quality = now - self._last_quality_time >= self.quality_interval_s
            do_learn = self.locator.learning
            if not (do_live or do_quality or do_learn):
                return False
            if do_live:
                self._last_analysis_time = now
            if do_quality:
                self._last_quality_time = now
            self._busy.set()
        self._process.emit(frame, now, do_live, do_quality)
        return True

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    # --- analiz iş parçacığında çalışan slotlar ----------------------------

    @pyqtSlot()
    def initialize(self) -> None:
        try:
            from ai.yolo_runtime import CombinedProposer   # v0.10: YOLO11 + v0.9 dedektörü

            self._ai = CombinedProposer()
            self.ai_status.emit(self._ai.available, self._ai.message_tr)
        except Exception as exc:  # AI isteğe bağlıdır
            log.warning("AI dedektörü başlatılamadı: %s", exc)
            self.ai_status.emit(False, f"AI dedektörü başlatılamadı: {exc}")

    @pyqtSlot(object, float, bool, bool)
    def _run(self, frame: np.ndarray, now: float, do_live: bool, do_quality: bool) -> None:
        try:
            if self.locator.learning:
                try:
                    if self.locator.feed_learning(frame):
                        self._tracker.reset()
                        h, w = frame.shape[:2]
                        self.background_status.emit(True, f"Zemin öğrenildi ({w}×{h}, {self._bg_n} kare ortalaması)")
                except Exception as exc:
                    log.exception("Zemin öğrenme hatası")
                    self.locator.clear_background()
                    self.background_status.emit(False, f"Zemin öğrenilemedi: {exc}")
            if do_quality:
                try:
                    self.quality_ready.emit(assess_quality(frame))
                except Exception:
                    log.exception("Kalite hesabı hatası")
            if do_live and self.live_enabled:
                h, w = frame.shape[:2]
                t0 = time.perf_counter()
                try:
                    result = self.locator.analyze(frame, Roi.centered(w, h, self.roi_fraction), self.scale,
                                                  tracker=self._tracker)
                except Exception as exc:  # analiz hatası kamerayı durdurmamalı
                    log.exception("Canlı analiz hatası")
                    self.error.emit("LIVE_ANALYSIS_FAILED", f"Canlı analiz hatası: {exc}")
                    self.live_enabled = False
                    return
                self.last_processing_ms = (time.perf_counter() - t0) * 1000.0
                self._count_rate()
                ai_ms = getattr(self._ai, "last_ms", None) if self._ai_enabled else None
                if ai_ms is not None:
                    self._ai.last_ms = None
                    self.ai_time_updated.emit(float(ai_ms))
                if self.live_enabled:          # bu arada kapatıldıysa sonucu gönderme
                    self.last_result = result
                    self.analysis_ready.emit(result)
        finally:
            self._busy.clear()

    def _count_rate(self) -> None:
        now = time.monotonic()
        if self._rate_window_start is None:
            self._rate_window_start, self._rate_window_count = now, 0
        self._rate_window_count += 1
        elapsed = now - self._rate_window_start
        if elapsed >= 1.0:
            self.rate_updated.emit(self._rate_window_count / elapsed, float(self.last_processing_ms or 0.0))
            self._rate_window_start, self._rate_window_count = now, 0

    @pyqtSlot(bool)
    def set_live_analysis(self, enabled: bool) -> None:
        self.live_enabled = bool(enabled)
        self.last_result = None
        self._tracker.reset()
        self._rate_window_start, self._rate_window_count = None, 0
        if not self.live_enabled:
            self.rate_updated.emit(0.0, 0.0)

    @pyqtSlot()
    def rescan_now(self) -> None:
        self._tracker.reset()

    @pyqtSlot(float)
    def set_rescan_interval(self, seconds: float) -> None:
        self._tracker.rescan_interval_s = max(0.2, float(seconds))

    @pyqtSlot()
    def reload_detector(self) -> None:
        """Yeni eğitilen modeli (models/round_detector.onnx) yükler; AI açıksa hemen kullanılır."""
        was = self._ai_enabled
        self._ai = None
        self.initialize()
        self.set_ai_enabled(was)

    @pyqtSlot(bool)
    def set_ai_enabled(self, enabled: bool) -> None:
        self._ai_enabled = bool(enabled) and self._ai is not None and self._ai.available
        self._tracker.extra_candidate_source = self._ai.candidates if self._ai_enabled else None
        self._tracker.reset()

    @pyqtSlot(object, float)
    def set_verifier(self, model, threshold: float) -> None:
        self._tracker.verifier = model
        self._tracker.verifier_threshold = float(threshold)
        self._tracker.reset()

    @pyqtSlot(float)
    def set_roi_fraction(self, fraction: float) -> None:
        self.roi_fraction = float(fraction)
        self._tracker.reset()

    @pyqtSlot(object)
    def set_scale(self, scale: ScaleCalibration | None) -> None:
        self.scale = scale

    # --- v0.8: sağlam bulucu ayarları -------------------------------------

    @pyqtSlot(object)
    def set_seed(self, seed) -> None:
        """Kullanıcının tıkladığı nokta (tam kare koordinatı) veya None."""
        self.locator.set_seed(seed)
        self._tracker.reset()

    @pyqtSlot(int)
    def learn_background(self, n_frames: int) -> None:
        self._bg_n = max(1, int(n_frames))
        self.locator.start_learning(self._bg_n)
        self.background_status.emit(False, "Zemin öğreniliyor… (kabloyu görüntüden çıkarın)")

    @pyqtSlot()
    def clear_background(self) -> None:
        self.locator.clear_background()
        self.background_status.emit(False, "Zemin yok")
