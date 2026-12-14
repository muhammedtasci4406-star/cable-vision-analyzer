"""Kamera iş parçacığı.

* ``CameraWorker`` kendi ``QThread``'inde yaşar ve ``CameraManager``'ın
  **tek sahibidir**. Kamera açma, kare okuma, ayar okuma/yazma, yakalama ve
  tarama dahil tüm kamera erişimi bu iş parçacığında yapılır.
* ``CameraController`` GUI iş parçacığında yaşar. Arayüz yalnızca
  controller'ın metotlarını çağırır; controller istekleri sinyal ile
  (kuyruklu bağlantı) işçiye iletir. Böylece GUI hiçbir zaman kamera
  çağrısında bloke olmaz.

v0.7: canlı analiz ve kalite hesabı bu iş parçacığında DEĞİL, ``AnalysisWorker``
(``camera/analysis_worker.py``) iş parçacığında yapılır; kamera okuması analiz yüzünden beklemez.

Kare akışı bir ``QTimer`` ile sürülür (döngü yerine). Bu sayede işçinin olay
döngüsü her kare arasında GUI'den gelen komutları (kapat, yakala, ...)
işleyebilir.

Önizleme geri basıncı: GUI bir kareyi çizmeden yenisi gönderilmez; GUI
yavaş kalırsa kareler kuyrukta birikmez, atlanır. Yakalama her zaman en son
okunan tam çözünürlüklü karenin kopyasını kullanır (önizleme atlansa bile).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime

import numpy as np
from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot

from camera.camera_manager import CameraManager, CaptureFactory, opencv_capture_factory
from config import SOFTWARE_VERSION, CameraConfig
from core.errors import CameraDisconnectedError, CvaError
from camera.analysis_worker import AnalysisWorker
from image_processing.quality import assess_quality, average_frames

log = logging.getLogger(__name__)


class CameraWorker(QObject):
    cameras_found = pyqtSignal(object)            # list[CameraInfo]
    opened = pyqtSignal(object, object)         # CameraInfo, CameraProperties
    closed = pyqtSignal()
    frame_ready = pyqtSignal(object)            # np.ndarray (BGR)
    capture_ready = pyqtSignal(object, object)    # np.ndarray (BGR), üstveri
    properties_ready = pyqtSignal(object)       # CameraProperties
    property_set = pyqtSignal(object)           # PropertySetResult
    error = pyqtSignal(str, str)                # kod, Türkçe mesaj
    disconnected = pyqtSignal(str)              # Türkçe mesaj
    fps_updated = pyqtSignal(float)             # ölçülen okuma hızı
    # CVA 1.0 Faz 1: otomatik yeniden bağlanma
    reconnecting = pyqtSignal(int, int, float)  # deneme no, en çok deneme, bekleme (s)
    reconnected = pyqtSignal(object)            # CameraInfo
    reconnect_failed = pyqtSignal(str)          # Türkçe mesaj

    def __init__(
        self,
        config: CameraConfig,
        capture_factory: CaptureFactory = opencv_capture_factory,
        grab_interval_ms: int = 0,
        analysis: AnalysisWorker | None = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._factory = capture_factory
        self._grab_interval_ms = grab_interval_ms
        self._manager: CameraManager | None = None
        self._timer: QTimer | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_time = 0.0
        self._frame_counter = 0
        self._preview_free = threading.Event()
        self._preview_free.set()
        self._last_preview_time = 0.0
        self._fps_window_start = 0.0
        self._fps_window_frames = 0
        # canlı analiz ve kalite ayrı iş parçacığında (AnalysisWorker); burada yalnızca kare önerilir
        self._analysis = analysis
        # v0.14: mercek bozulması düzeltmesi (calibration.undistort.Undistorter) — None = kapalı
        self._undistorter = None
        self._undistort_warned = False
        # kare ortalama
        self._avg_n = 1
        self._recent: deque = deque(maxlen=1)
        # yeniden bağlanma: son açılış parametreleri + kullanıcının başarıyla uyguladığı ayarlar
        self._last_open: tuple[int, str, int, int] | None = None
        self._applied_props: dict[str, float] = {}
        self._reconnect_timer: QTimer | None = None
        self._reconnect_attempt = 0

    # --- iş parçacığı içinde çalışan slotlar ------------------------------

    @pyqtSlot()
    def initialize(self) -> None:
        """İşçi iş parçacığı başladığında çağrılır."""
        self._manager = CameraManager(self._config, self._factory)
        self._timer = QTimer(self)
        self._timer.setInterval(self._grab_interval_ms)
        self._timer.timeout.connect(self._grab)
        self._reconnect_timer = QTimer(self)
        self._reconnect_timer.setSingleShot(True)
        self._reconnect_timer.timeout.connect(self._try_reconnect)
        log.debug("CameraWorker başlatıldı (iş parçacığı: %s)", threading.current_thread().name)

    @pyqtSlot()
    def scan(self) -> None:
        assert self._manager is not None
        try:
            cameras = self._manager.scan()
        except Exception as exc:
            log.exception("Kamera taraması başarısız")
            self.error.emit("CAMERA_SCAN_FAILED", f"Kamera taraması başarısız: {exc}")
            return
        self.cameras_found.emit(cameras)

    @pyqtSlot(int, str, int, int)
    def open_camera(self, index: int, backend: str, width: int, height: int) -> None:
        assert self._manager is not None and self._timer is not None
        self._timer.stop()
        self._cancel_reconnect()
        if self._last_open is None or self._last_open[:2] != (index, backend):
            self._applied_props = {}          # başka kamera: önceki ayarlar taşınmaz
        self._last_open = (index, backend, width, height)
        try:
            # 0 → config tercihi, -1 → çözünürlük ayarı gönderme
            info = self._manager.open(index, backend, width or None, height or None)
            props = self._manager.read_properties()
        except CvaError as exc:
            self.error.emit(exc.code, exc.message_tr)
            return
        except Exception as exc:  # beklenmeyen sürücü hatası
            log.exception("Kamera açılırken beklenmeyen hata")
            self._manager.close()
            self.error.emit("CAMERA_OPEN_FAILED", f"Kamera açılamadı: {exc}")
            return
        self._latest_frame = None
        self._preview_free.set()
        self._fps_window_start = time.monotonic()
        self._fps_window_frames = 0
        self.opened.emit(info, props)
        self._timer.start()

    @pyqtSlot()
    def close_camera(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        self._cancel_reconnect()
        self._last_open = None               # kullanıcı kapattı: kendiliğinden yeniden açma yok
        was_open = self._manager is not None and self._manager.is_open
        if self._manager is not None:
            self._manager.close()
        self._latest_frame = None
        self._recent.clear()
        if was_open:
            self.closed.emit()

    @pyqtSlot()
    def capture(self) -> None:
        if self._manager is None or not self._manager.is_open or self._latest_frame is None:
            self.error.emit("CAMERA_NOT_OPEN", "Görüntü yakalamak için önce kamerayı açın.")
            return
        frame = self._latest_frame.copy()
        averaged = None
        if self._avg_n > 1 and len(self._recent) > 1:
            averaged = average_frames(list(self._recent))
            frame = averaged.image
        try:
            props = self._manager.read_properties()
            props_dict = props.as_dict()
        except Exception as exc:
            log.warning("Yakalama sırasında özellikler okunamadı: %s", exc)
            props_dict = {"error": str(exc)}
        h, w = frame.shape[:2]
        an = self._analysis
        metadata = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "software_version": SOFTWARE_VERSION,
            "frame_index": self._frame_counter,
            "frame_age_ms": round((time.monotonic() - self._latest_frame_time) * 1000.0, 1),
            "width": w,
            "height": h,
            "channels": 1 if frame.ndim == 2 else frame.shape[2],
            "dtype": str(frame.dtype),
            "camera": props_dict,
            "live_analysis": (
                an.last_result.as_dict()
                if an is not None and an.live_enabled and an.last_result is not None
                else None
            ),
            "scale": an.scale.as_dict() if an is not None and an.scale is not None else None,
            "frame_average": averaged.as_dict() if averaged is not None else {"n_requested": self._avg_n,
                                                                              "n_used": 1, "notes": []},
            "quality": assess_quality(frame).as_dict(),
            "undistortion": (self._undistorter.as_dict()
                             if self._undistorter is not None and self._undistorter.mismatch is None else None),
        }
        self.capture_ready.emit(frame, metadata)

    @pyqtSlot(object)
    def set_undistorter(self, undistorter) -> None:
        self._undistorter = undistorter
        self._undistort_warned = False

    @pyqtSlot(bool)
    def request_properties(self, probe_resolutions: bool) -> None:
        if self._manager is None or not self._manager.is_open:
            self.error.emit("CAMERA_NOT_OPEN", "Kamera açık değil.")
            return
        assert self._timer is not None
        was_active = self._timer.isActive()
        self._timer.stop()
        try:
            supported = self._manager.probe_resolutions() if probe_resolutions else None
            props = self._manager.read_properties(supported)
        except CvaError as exc:
            self.error.emit(exc.code, exc.message_tr)
            return
        finally:
            if was_active and self._manager.is_open:
                self._timer.start()
        self.properties_ready.emit(props)

    @pyqtSlot(str, float)
    def set_property(self, key: str, value: float) -> None:
        if self._manager is None or not self._manager.is_open:
            self.error.emit("CAMERA_NOT_OPEN", "Kamera açık değil.")
            return
        try:
            result = self._manager.set_property(key, value)
        except CvaError as exc:
            self.error.emit(exc.code, exc.message_tr)
            return
        if getattr(result, "applied", False):
            self._applied_props[key] = float(value)
        self.property_set.emit(result)

    # --- yeniden bağlanma -------------------------------------------------

    def _cancel_reconnect(self) -> None:
        if self._reconnect_timer is not None:
            self._reconnect_timer.stop()
        self._reconnect_attempt = 0

    @property
    def reconnecting_active(self) -> bool:
        return self._reconnect_timer is not None and self._reconnect_timer.isActive()

    def _schedule_reconnect(self) -> None:
        cfg = self._config
        if (not cfg.auto_reconnect or self._last_open is None or self._reconnect_timer is None
                or not cfg.reconnect_delays_s):
            return
        if self._reconnect_attempt >= max(1, cfg.reconnect_max_attempts):
            n = self._reconnect_attempt
            self._reconnect_attempt = 0
            msg = (f"Kamera {n} denemede yeniden bağlanamadı. Kabloyu kontrol edip "
                   "'Kamerayı Aç' ile elle açın.")
            log.warning(msg)
            self.reconnect_failed.emit(msg)
            return
        delays = cfg.reconnect_delays_s
        delay = float(delays[min(self._reconnect_attempt, len(delays) - 1)])
        self._reconnect_attempt += 1
        self.reconnecting.emit(self._reconnect_attempt, cfg.reconnect_max_attempts, delay)
        self._reconnect_timer.start(int(delay * 1000))

    @pyqtSlot()
    def _try_reconnect(self) -> None:
        assert self._manager is not None and self._timer is not None
        if self._last_open is None:
            return
        index, backend, width, height = self._last_open
        try:
            info = self._manager.open(index, backend, width or None, height or None)
        except Exception as exc:  # her türlü açılış hatası: bir sonraki denemeye geç
            log.info("Yeniden bağlanma denemesi %d başarısız: %s", self._reconnect_attempt, exc)
            self._schedule_reconnect()
            return
        not_restored = []
        for key, value in self._applied_props.items():
            try:
                res = self._manager.set_property(key, value)
                if not getattr(res, "applied", False):
                    not_restored.append(key)
            except Exception as exc:
                log.warning("Ayar geri yüklenemedi (%s): %s", key, exc)
                not_restored.append(key)
        try:
            props = self._manager.read_properties()
        except Exception as exc:
            log.warning("Yeniden bağlanınca özellikler okunamadı: %s", exc)
            self._manager.close()
            self._schedule_reconnect()
            return
        attempts = self._reconnect_attempt
        self._reconnect_attempt = 0
        self._latest_frame = None
        self._preview_free.set()
        self._fps_window_start = time.monotonic()
        self._fps_window_frames = 0
        log.info("Kamera %d. denemede yeniden bağlandı: %s", attempts, info.camera_id)
        if not_restored:
            self.error.emit("CAMERA_SETTINGS_NOT_RESTORED",
                            "Yeniden bağlanınca şu ayarlar geri yüklenemedi: " + ", ".join(not_restored))
        self.opened.emit(info, props)
        self.reconnected.emit(info)
        self._timer.start()

    @pyqtSlot(int)
    def set_frame_average(self, n: int) -> None:
        """Yakalamada son ``n`` kare ortalanır (1 = ortalama yok)."""
        self._avg_n = max(1, min(32, int(n)))
        self._recent = deque(list(self._recent)[-self._avg_n:], maxlen=self._avg_n)

    @pyqtSlot()
    def shutdown(self) -> None:
        """Kamerayı bırakır ve iş parçacığının olay döngüsünü sonlandırır."""
        self.close_camera()
        thread = self.thread()
        if thread is not None:
            thread.quit()

    # --- kare okuma -----------------------------------------------------

    def _grab(self) -> None:
        manager = self._manager
        if manager is None or not manager.is_open:
            if self._timer is not None:
                self._timer.stop()
            return
        try:
            frame = manager.read()
        except CameraDisconnectedError as exc:
            assert self._timer is not None
            self._timer.stop()
            self._latest_frame = None
            log.warning("Kamera bağlantısı kesildi: %s", exc)
            self.disconnected.emit(exc.message_tr)
            self._schedule_reconnect()
            return
        except Exception as exc:
            assert self._timer is not None
            self._timer.stop()
            manager.close()
            log.exception("Kare okunurken beklenmeyen hata")
            self.error.emit("CAMERA_READ_FAILED", f"Kare okunamadı, kamera kapatıldı: {exc}")
            self.closed.emit()
            return
        if frame is None:
            return  # geçici hata; eşik aşılmadı
        und = self._undistorter
        if und is not None:
            frame, applied = und.apply(frame)
            if not applied and not self._undistort_warned:
                self._undistort_warned = True
                self.error.emit("UNDISTORT_SIZE_MISMATCH",
                                f"Mercek düzeltmesi uygulanmadı: kare {und.mismatch[0]}×{und.mismatch[1]}, "
                                f"kalibrasyon {und.size[0]}×{und.size[1]} için alınmış.")

        now = time.monotonic()
        self._latest_frame = frame
        if self._avg_n > 1:
            self._recent.append(frame)
        self._latest_frame_time = now
        self._frame_counter += 1

        self._fps_window_frames += 1
        elapsed = now - self._fps_window_start
        if elapsed >= 1.0:
            self.fps_updated.emit(self._fps_window_frames / elapsed)
            self._fps_window_start = now
            self._fps_window_frames = 0

        if self._analysis is not None:
            self._analysis.offer(frame, now)   # meşgulse kare atlanır; okuma beklemez

        min_dt = 1.0 / self._config.preview_max_fps if self._config.preview_max_fps > 0 else 0.0
        if self._preview_free.is_set() and now - self._last_preview_time >= min_dt:
            self._preview_free.clear()
            self._last_preview_time = now
            self.frame_ready.emit(frame)

    # --- herhangi bir iş parçacığından çağrılabilir ------------------------

    def ack_preview(self) -> None:
        """GUI önizleme karesini çizdiğinde çağırır (iş parçacığı güvenli)."""
        self._preview_free.set()


class CameraController(QObject):
    """GUI tarafı arayüz. İşçiyi ve iş parçacığını yönetir."""

    # işçiye giden istekler (kuyruklu bağlantı)
    _req_scan = pyqtSignal()
    _req_open = pyqtSignal(int, str, int, int)
    _req_close = pyqtSignal()
    _req_capture = pyqtSignal()
    _req_properties = pyqtSignal(bool)
    _req_set_property = pyqtSignal(str, float)
    _req_shutdown = pyqtSignal()
    _req_live = pyqtSignal(bool)
    _req_roi = pyqtSignal(float)
    _req_scale = pyqtSignal(object)
    _req_rescan = pyqtSignal()
    _req_rescan_interval = pyqtSignal(float)
    _req_ai = pyqtSignal(bool)
    _req_verifier = pyqtSignal(object, float)
    _req_average = pyqtSignal(int)
    _req_seed = pyqtSignal(object)
    _req_learn_bg = pyqtSignal(int)
    _req_clear_bg = pyqtSignal()
    _req_reload_detector = pyqtSignal()
    _req_undistorter = pyqtSignal(object)

    # GUI'ye iletilen olaylar
    cameras_found = pyqtSignal(object)
    opened = pyqtSignal(object, object)
    closed = pyqtSignal()
    frame_ready = pyqtSignal(object)
    capture_ready = pyqtSignal(object, object)
    properties_ready = pyqtSignal(object)
    property_set = pyqtSignal(object)
    error = pyqtSignal(str, str)
    disconnected = pyqtSignal(str)
    fps_updated = pyqtSignal(float)
    analysis_rate = pyqtSignal(float, float)    # canlı analiz hızı (1/s), son analiz süresi (ms)
    ai_time = pyqtSignal(float)                 # Faz 3: AI aday önerisi süresi (ms), analizden ayrı
    reconnecting = pyqtSignal(int, int, float)
    reconnected = pyqtSignal(object)
    reconnect_failed = pyqtSignal(str)
    analysis_ready = pyqtSignal(object)
    quality_ready = pyqtSignal(object)
    ai_status = pyqtSignal(bool, str)
    background_status = pyqtSignal(bool, str)

    def __init__(
        self,
        config: CameraConfig | None = None,
        capture_factory: CaptureFactory = opencv_capture_factory,
        grab_interval_ms: int = 0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._thread = QThread()
        self._thread.setObjectName("CameraWorkerThread")
        self._analysis_thread = QThread()
        self._analysis_thread.setObjectName("AnalysisWorkerThread")
        self._analysis = AnalysisWorker()
        self._analysis.moveToThread(self._analysis_thread)
        self._analysis_thread.started.connect(self._analysis.initialize)
        self._analysis_thread.finished.connect(self._analysis.deleteLater)
        self._worker = CameraWorker(config or CameraConfig(), capture_factory, grab_interval_ms,
                                    analysis=self._analysis)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.initialize)
        self._thread.finished.connect(self._worker.deleteLater)

        self._req_scan.connect(self._worker.scan)
        self._req_open.connect(self._worker.open_camera)
        self._req_close.connect(self._worker.close_camera)
        self._req_capture.connect(self._worker.capture)
        self._req_properties.connect(self._worker.request_properties)
        self._req_set_property.connect(self._worker.set_property)
        self._req_shutdown.connect(self._worker.shutdown)
        an = self._analysis
        self._req_live.connect(an.set_live_analysis)
        self._req_roi.connect(an.set_roi_fraction)
        self._req_scale.connect(an.set_scale)
        self._req_rescan.connect(an.rescan_now)
        self._req_rescan_interval.connect(an.set_rescan_interval)
        self._req_ai.connect(an.set_ai_enabled)
        self._req_verifier.connect(an.set_verifier)
        self._req_average.connect(self._worker.set_frame_average)
        self._req_undistorter.connect(self._worker.set_undistorter)
        an.ai_status.connect(self._on_ai_status)
        self._req_seed.connect(an.set_seed)
        self._req_learn_bg.connect(an.learn_background)
        self._req_clear_bg.connect(an.clear_background)
        self._req_reload_detector.connect(an.reload_detector)
        an.background_status.connect(self.background_status)
        an.error.connect(self.error)
        self.ai_available = False
        self.ai_message = "AI durumu bekleniyor…"

        self._worker.cameras_found.connect(self.cameras_found)
        self._worker.opened.connect(self.opened)
        self._worker.closed.connect(self.closed)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.capture_ready.connect(self.capture_ready)
        self._worker.properties_ready.connect(self.properties_ready)
        self._worker.property_set.connect(self.property_set)
        self._worker.error.connect(self.error)
        self._worker.disconnected.connect(self.disconnected)
        self._worker.fps_updated.connect(self.fps_updated)
        self._worker.reconnecting.connect(self.reconnecting)
        self._worker.reconnected.connect(self.reconnected)
        self._worker.reconnect_failed.connect(self.reconnect_failed)
        an.rate_updated.connect(self.analysis_rate)
        an.ai_time_updated.connect(self.ai_time)
        an.analysis_ready.connect(self.analysis_ready)
        an.quality_ready.connect(self.quality_ready)
        self._running = False

    def start(self) -> None:
        if not self._running:
            self._analysis_thread.start()
            self._thread.start()
            self._running = True

    def scan(self) -> None:
        self._req_scan.emit()

    def open_camera(self, index: int, backend: str, width: int = 0, height: int = 0) -> None:
        self._req_open.emit(index, backend, width, height)

    def close_camera(self) -> None:
        self._req_close.emit()

    def capture(self) -> None:
        self._req_capture.emit()

    def request_properties(self, probe_resolutions: bool = False) -> None:
        self._req_properties.emit(probe_resolutions)

    def set_property(self, key: str, value: float) -> None:
        self._req_set_property.emit(key, float(value))

    def set_live_analysis(self, enabled: bool) -> None:
        self._req_live.emit(bool(enabled))

    def set_roi_fraction(self, fraction: float) -> None:
        self._req_roi.emit(float(fraction))

    def set_scale(self, scale) -> None:
        self._req_scale.emit(scale)

    def set_undistorter(self, undistorter) -> None:
        """``calibration.undistort.Undistorter`` veya None. Kareler işçi iş parçacığında düzeltilir."""
        self._req_undistorter.emit(undistorter)

    def rescan_now(self) -> None:
        self._req_rescan.emit()

    def set_rescan_interval(self, seconds: float) -> None:
        self._req_rescan_interval.emit(float(seconds))

    def set_ai_enabled(self, enabled: bool) -> None:
        self._req_ai.emit(bool(enabled))

    def set_verifier(self, model, threshold: float = 0.5) -> None:
        self._req_verifier.emit(model, float(threshold))

    def set_frame_average(self, n: int) -> None:
        self._req_average.emit(int(n))

    def set_seed(self, seed) -> None:
        """Canlı analizde aranacak nokta (tam kare px) veya None."""
        self._req_seed.emit(None if seed is None else (float(seed[0]), float(seed[1])))

    def learn_background(self, n_frames: int = 8) -> None:
        """Kablo yokken çağrılır: sonraki ``n_frames`` karenin ortalaması zemin olarak saklanır."""
        self._req_learn_bg.emit(int(n_frames))

    def clear_background(self) -> None:
        self._req_clear_bg.emit()

    def reload_detector(self) -> None:
        """Öğrenilmiş aday önericiyi diskteki modelden yeniden yükler (eğitimden sonra)."""
        self._req_reload_detector.emit()

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """Kamerayı kapatır, iş parçacığını durdurur. Başarılıysa True."""
        if not self._running:
            return True
        self._req_shutdown.emit()
        finished = self._thread.wait(timeout_ms)
        self._analysis_thread.quit()
        finished = self._analysis_thread.wait(timeout_ms) and finished
        if not finished:
            # Bazı sürücüler bağlantı koptuğunda read() içinde asılı kalabilir.
            log.error("Kamera iş parçacığı %d ms içinde durmadı", timeout_ms)
        self._running = False
        return bool(finished)

    @property
    def thread(self) -> QThread:
        return self._thread

    def _on_ai_status(self, available: bool, message: str) -> None:
        self.ai_available, self.ai_message = available, message
        self.ai_status.emit(available, message)

    def _on_frame(self, frame: np.ndarray) -> None:
        try:
            self.frame_ready.emit(frame)
        finally:
            self._worker.ack_preview()
