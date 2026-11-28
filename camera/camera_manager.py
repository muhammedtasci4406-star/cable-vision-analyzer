"""Kamera erişim katmanı (Qt bağımsız).

Bu sınıf OpenCV ``VideoCapture`` nesnesini sarar. Uygulamada bir
``CameraManager`` örneğine **yalnızca** ``CameraWorker`` iş parçacığı
erişir (şartname Bölüm 8). Testlerde ``capture_factory`` yerine sahte bir
kamera verilerek donanımsız çalıştırılabilir.

OpenCV ile ilgili bilinen sınırlamalar (tasarımı etkiler):

* OpenCV kamera *adını* ve desteklenen çözünürlük/format listesini vermez.
  Çözünürlükler deneme yoluyla bulunur; ad için ek bir Windows API'si
  gerekir (bkz. docs/FAZ0_KAPANIS_RAPORU.md, E-05).
* ``get()`` desteklenmeyen özelliklerde genellikle 0 veya -1 döndürür; 0
  bazı özellikler için geçerli bir değer de olabilir. Bu yüzden her okuma
  bir destek durumu ile birlikte raporlanır ve "desteklenmiyor" kesin
  bilinmiyorsa "doğrulanamadı" denir.
* ``CAP_PROP_FRAME_WIDTH/HEIGHT`` ile bildirilen boyut, gerçek kare boyutundan
  farklı olabilir. Gerçek boyut her zaman alınan karenin ``shape`` değerinden
  okunur.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from config import CameraConfig
from core.errors import (
    CameraDisconnectedError,
    CameraNotOpenError,
    CameraOpenError,
    CameraPropertyError,
)

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Arka uçlar ve VideoCapture arayüzü
# --------------------------------------------------------------------------

BACKEND_API: dict[str, int] = {
    "ANY": cv2.CAP_ANY,
    "DSHOW": cv2.CAP_DSHOW,
    "MSMF": cv2.CAP_MSMF,
    "V4L2": cv2.CAP_V4L2,
}


def backend_api(name: str) -> int:
    return BACKEND_API.get(name.upper(), cv2.CAP_ANY)


class VideoCaptureLike(Protocol):
    """``cv2.VideoCapture``'ın bu projede kullanılan alt kümesi."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def get(self, prop_id: int) -> float: ...
    def set(self, prop_id: int, value: float) -> bool: ...
    def release(self) -> None: ...
    def getBackendName(self) -> str: ...


CaptureFactory = Callable[[int, int], VideoCaptureLike]


def opencv_capture_factory(index: int, api_preference: int) -> VideoCaptureLike:
    return cv2.VideoCapture(index, api_preference)


# --------------------------------------------------------------------------
# Veri tipleri
# --------------------------------------------------------------------------


class CameraState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    DISCONNECTED = "DISCONNECTED"


class PropertySupport(str, Enum):
    REPORTED = "REPORTED"          # kamera anlamlı bir değer bildirdi
    NOT_REPORTED = "NOT_REPORTED"  # kamera/sürücü değer bildirmiyor (desteklenmiyor)
    UNVERIFIED = "UNVERIFIED"      # 0 döndü; gerçek değer mi destek yok mu ayırt edilemez


SUPPORT_TEXT_TR = {
    PropertySupport.REPORTED: "Okundu",
    PropertySupport.NOT_REPORTED: "Desteklenmiyor / bildirilmiyor",
    PropertySupport.UNVERIFIED: "Doğrulanamadı (0 döndü)",
}


@dataclass(frozen=True)
class PropertySpec:
    key: str
    prop_id: int
    label_tr: str
    zero_is_unsupported: bool = False


PROPERTY_SPECS: tuple[PropertySpec, ...] = (
    PropertySpec("width", cv2.CAP_PROP_FRAME_WIDTH, "Bildirilen genişlik (px)", True),
    PropertySpec("height", cv2.CAP_PROP_FRAME_HEIGHT, "Bildirilen yükseklik (px)", True),
    PropertySpec("fps", cv2.CAP_PROP_FPS, "Bildirilen FPS", True),
    PropertySpec("fourcc", cv2.CAP_PROP_FOURCC, "Görüntü formatı (FOURCC)", True),
    PropertySpec("autofocus", cv2.CAP_PROP_AUTOFOCUS, "Otomatik odak"),
    PropertySpec("focus", cv2.CAP_PROP_FOCUS, "Odak"),
    PropertySpec("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, "Otomatik pozlama"),
    PropertySpec("exposure", cv2.CAP_PROP_EXPOSURE, "Pozlama"),
    PropertySpec("gain", cv2.CAP_PROP_GAIN, "Kazanç"),
    PropertySpec("brightness", cv2.CAP_PROP_BRIGHTNESS, "Parlaklık"),
    PropertySpec("contrast", cv2.CAP_PROP_CONTRAST, "Kontrast"),
    PropertySpec("saturation", cv2.CAP_PROP_SATURATION, "Doygunluk"),
    PropertySpec("sharpness", cv2.CAP_PROP_SHARPNESS, "Keskinlik"),
    PropertySpec("auto_wb", cv2.CAP_PROP_AUTO_WB, "Otomatik beyaz dengesi"),
    PropertySpec("wb_temperature", cv2.CAP_PROP_WB_TEMPERATURE, "Beyaz dengesi sıcaklığı"),
    PropertySpec("zoom", cv2.CAP_PROP_ZOOM, "Yakınlaştırma"),
)
PROPERTY_BY_KEY = {spec.key: spec for spec in PROPERTY_SPECS}


def decode_fourcc(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    chars = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return chars if chars.isprintable() else None


@dataclass(frozen=True)
class PropertyReading:
    key: str
    label_tr: str
    value: float | None
    support: PropertySupport
    text: str | None = None  # ör. FOURCC için "MJPG"

    @property
    def display_value(self) -> str:
        if self.support is PropertySupport.NOT_REPORTED:
            return "—"
        if self.text is not None:
            return self.text
        assert self.value is not None
        return f"{self.value:g}"


@dataclass(frozen=True)
class CameraInfo:
    """Taramada bulunan bir kamera."""

    index: int
    backend: str
    display_name: str
    frame_width: int | None = None
    frame_height: int | None = None

    @property
    def camera_id(self) -> str:
        # DİKKAT: indeks kalıcı bir kimlik değildir (bkz. FAZ0 raporu E-06).
        return f"{self.backend}:{self.index}"


@dataclass(frozen=True)
class CameraProperties:
    camera_id: str
    backend_name: str
    frame_width: int | None
    frame_height: int | None
    readings: tuple[PropertyReading, ...]
    supported_resolutions: tuple[tuple[int, int], ...] | None = None
    warnings: tuple[str, ...] = ()

    def get(self, key: str) -> PropertyReading | None:
        return next((r for r in self.readings if r.key == key), None)

    def as_dict(self) -> dict[str, Any]:
        """JSON'a yazılabilir sözlük (PNG yan dosyası, ileride veritabanı)."""
        return {
            "camera_id": self.camera_id,
            "backend_name": self.backend_name,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "supported_resolutions": (
                [list(r) for r in self.supported_resolutions]
                if self.supported_resolutions is not None
                else None
            ),
            "properties": {
                r.key: {"value": r.value, "text": r.text, "support": r.support.value}
                for r in self.readings
            },
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PropertySetResult:
    key: str
    requested: float
    before: float | None
    after: float | None
    accepted_by_driver: bool
    applied: bool
    message_tr: str


@dataclass
class _OpenSession:
    capture: VideoCaptureLike
    info: CameraInfo
    requested_size: tuple[int, int] | None
    frame_size: tuple[int, int] | None = None  # (genişlik, yükseklik) gerçek kareden
    consecutive_failures: int = 0
    last_good_frame_time: float = 0.0
    frames_read: int = 0
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# CameraManager
# --------------------------------------------------------------------------


class CameraManager:
    """Tek bir kameranın açılması, okunması ve kapatılması.

    İş parçacığı güvenli **değildir**; tek bir iş parçacığından kullanılmalıdır
    (uygulamada ``CameraWorker``).
    """

    def __init__(
        self,
        config: CameraConfig | None = None,
        capture_factory: CaptureFactory = opencv_capture_factory,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or CameraConfig()
        self._factory = capture_factory
        self._clock = clock
        self._session: _OpenSession | None = None
        self._state = CameraState.CLOSED

    # ---- durum ---------------------------------------------------------

    @property
    def state(self) -> CameraState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._session is not None

    @property
    def current_info(self) -> CameraInfo | None:
        return self._session.info if self._session else None

    @property
    def frame_size(self) -> tuple[int, int] | None:
        return self._session.frame_size if self._session else None

    # ---- tarama --------------------------------------------------------

    def scan(
        self,
        backends: tuple[str, ...] | None = None,
        max_index: int | None = None,
        stop_after_misses: int = 2,
    ) -> list[CameraInfo]:
        """Bağlı kameraları deneme yoluyla bulur.

        Açık bir kamera varsa, onun indeksini yeniden açmaya çalışmaz
        (bazı sürücüler aynı kamerayı ikinci kez açınca ilkini bozar).
        """
        backends = backends or self.config.backends
        max_index = self.config.max_probe_index if max_index is None else max_index
        found: list[CameraInfo] = []
        for backend in backends:
            misses = 0
            for index in range(max_index):
                if (
                    self._session is not None
                    and self._session.info.index == index
                    and self._session.info.backend == backend
                ):
                    found.append(self._session.info)
                    misses = 0
                    continue
                info = self._probe(index, backend)
                if info is None:
                    misses += 1
                    if misses >= stop_after_misses:
                        break
                    continue
                misses = 0
                found.append(info)
        log.info("Kamera taraması: %d kamera bulundu", len(found))
        return found

    def _probe(self, index: int, backend: str) -> CameraInfo | None:
        cap = None
        try:
            cap = self._factory(index, backend_api(backend))
            if not cap.isOpened():
                return None
            ok, frame = self._read_first_frame(cap, attempts=10)
            w = h = None
            if ok and frame is not None:
                h, w = frame.shape[:2]
            return CameraInfo(
                index=index,
                backend=backend,
                display_name=f"Kamera {index} ({backend})",
                frame_width=w,
                frame_height=h,
            )
        except Exception as exc:  # sürücü hataları taramayı durdurmamalı
            log.warning("Kamera %s:%d denenirken hata: %s", backend, index, exc)
            return None
        finally:
            _safe_release(cap)

    # ---- açma / kapama -------------------------------------------------

    def open(
        self,
        index: int,
        backend: str,
        width: int | None = None,
        height: int | None = None,
    ) -> CameraInfo:
        if self._session is not None:
            self.close()

        # None → config'deki tercih; 0 veya negatif → kameraya ayar gönderilmez
        width = self.config.preferred_width if width is None else width
        height = self.config.preferred_height if height is None else height
        if width <= 0 or height <= 0:
            width = height = 0
        try:
            cap = self._factory(index, backend_api(backend))
        except Exception as exc:
            raise CameraOpenError(
                f"Kamera {index} ({backend}) açılamadı", detail=str(exc)
            ) from exc

        if not cap.isOpened():
            _safe_release(cap)
            raise CameraOpenError(
                f"Kamera {index} ({backend}) açılamadı. Kamera bağlı mı, başka bir "
                "program (Teams, Zoom, Kamera uygulaması) tarafından kullanılıyor mu?"
            )

        warnings: list[str] = []
        # Format (FOURCC) çözünürlükten ÖNCE istenmelidir: DirectShow aksi halde YUY2'de kalır
        # ve 1920×1080'de kare hızı ~5–15 FPS'e düşer.
        fourcc = (self.config.preferred_fourcc or "").strip()
        if len(fourcc) == 4:
            _safe_set(cap, cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*fourcc))
        if width and height:
            ok_w = _safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, width)
            ok_h = _safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not (ok_w and ok_h):
                warnings.append("Kamera çözünürlük ayarını kabul etmedi; varsayılan kullanılıyor.")

        if self.config.preferred_fps and self.config.preferred_fps > 0:
            _safe_set(cap, cv2.CAP_PROP_FPS, self.config.preferred_fps)

        ok, frame = self._read_first_frame(cap, attempts=30)
        if (not ok or frame is None) and len(fourcc) == 4:
            # Bazı kameralar istenen formatta kare vermez: formatsız yeniden aç
            _safe_release(cap)
            log.warning("Kamera %s formatında kare vermedi; varsayılan formatla yeniden deneniyor", fourcc)
            try:
                cap = self._factory(index, backend_api(backend))
            except Exception as exc:
                raise CameraOpenError(f"Kamera {index} ({backend}) açılamadı", detail=str(exc)) from exc
            if width and height:
                _safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, width)
                _safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = self._read_first_frame(cap, attempts=30)
            warnings.append(f"Kamera {fourcc} formatını desteklemiyor; kare hızı düşük olabilir.")
        if not ok or frame is None:
            _safe_release(cap)
            raise CameraOpenError(
                f"Kamera {index} ({backend}) açıldı ancak görüntü alınamadı. "
                "Farklı bir arka uç (DSHOW/MSMF) deneyin."
            )

        h, w = frame.shape[:2]
        if width and height and (w, h) != (width, height):
            warnings.append(
                f"İstenen çözünürlük {width}×{height} uygulanamadı; gerçek kare {w}×{h}."
            )

        actual = decode_fourcc(_safe_get(cap, cv2.CAP_PROP_FOURCC) or 0.0)
        if len(fourcc) == 4 and actual and actual.upper() != fourcc.upper():
            warnings.append(f"İstenen görüntü formatı {fourcc}, kamera {actual} kullanıyor: 1920×1080'de "
                            "kare hızı düşük olabilir (DSHOW arka ucunu deneyin).")
        info = CameraInfo(index, backend, f"Kamera {index} ({backend})", w, h)
        self._session = _OpenSession(
            capture=cap,
            info=info,
            requested_size=(width, height) if width and height else None,
            frame_size=(w, h),
            last_good_frame_time=self._clock(),
            frames_read=1,
            warnings=warnings,
        )
        self._state = CameraState.OPEN
        log.info("Kamera açıldı: %s, kare %dx%d", info.camera_id, w, h)
        return info

    def close(self) -> None:
        """Kamerayı güvenle kapatır. Birden fazla çağrılabilir."""
        session, self._session = self._session, None
        if session is not None:
            _safe_release(session.capture)
            log.info("Kamera kapatıldı: %s", session.info.camera_id)
        if self._state is not CameraState.DISCONNECTED:
            self._state = CameraState.CLOSED

    def _read_first_frame(
        self, cap: VideoCaptureLike, attempts: int
    ) -> tuple[bool, np.ndarray | None]:
        # Birçok USB kamera ilk birkaç okumada boş kare döndürür.
        for _ in range(attempts):
            try:
                ok, frame = cap.read()
            except cv2.error:
                ok, frame = False, None
            if ok and frame is not None and frame.size > 0:
                return True, frame
        return False, None

    # ---- okuma ---------------------------------------------------------

    def read(self) -> np.ndarray | None:
        """Bir kare okur.

        Dönüş: kare (BGR, uint8) veya geçici hata durumunda ``None``.
        Ardışık hata sayısı veya süre eşiği aşılırsa kamera kapatılır ve
        ``CameraDisconnectedError`` yükseltilir.
        """
        session = self._require_session()
        try:
            ok, frame = session.capture.read()
        except Exception as exc:  # cv2.error veya sürücü istisnası
            log.warning("Kare okuma istisnası: %s", exc)
            ok, frame = False, None

        now = self._clock()
        if ok and frame is not None and frame.size > 0:
            session.consecutive_failures = 0
            session.last_good_frame_time = now
            session.frames_read += 1
            h, w = frame.shape[:2]
            session.frame_size = (w, h)
            return frame

        session.consecutive_failures += 1
        timed_out = now - session.last_good_frame_time >= self.config.disconnect_timeout_s
        if session.consecutive_failures >= self.config.disconnect_fail_threshold or timed_out:
            camera_id = session.info.camera_id
            self._state = CameraState.DISCONNECTED
            self.close()
            raise CameraDisconnectedError(
                f"Kamera bağlantısı kesildi ({camera_id}). Kabloyu kontrol edip kamerayı "
                "yeniden açın.",
                detail=f"ardışık hata={session.consecutive_failures}, "
                f"son kareden beri {now - session.last_good_frame_time:.1f} s",
            )
        return None

    def _require_session(self) -> _OpenSession:
        if self._session is None:
            raise CameraNotOpenError("Kamera açık değil")
        return self._session

    # ---- özellikler ----------------------------------------------------

    def read_properties(
        self, supported_resolutions: tuple[tuple[int, int], ...] | None = None
    ) -> CameraProperties:
        session = self._require_session()
        cap = session.capture
        readings = tuple(_read_property(cap, spec) for spec in PROPERTY_SPECS)
        try:
            backend_name = cap.getBackendName()
        except Exception:
            backend_name = session.info.backend
        warnings = list(session.warnings)
        w_rep = next(r for r in readings if r.key == "width")
        h_rep = next(r for r in readings if r.key == "height")
        if (
            session.frame_size
            and w_rep.value is not None
            and h_rep.value is not None
            and (int(w_rep.value), int(h_rep.value)) != session.frame_size
        ):
            warnings.append(
                "Kameranın bildirdiği boyut gerçek kare boyutundan farklı; gerçek kare "
                "boyutu kullanılıyor."
            )
        fw, fh = session.frame_size if session.frame_size else (None, None)
        return CameraProperties(
            camera_id=session.info.camera_id,
            backend_name=backend_name,
            frame_width=fw,
            frame_height=fh,
            readings=readings,
            supported_resolutions=supported_resolutions,
            warnings=tuple(warnings),
        )

    def set_property(self, key: str, value: float, tolerance: float = 1e-3) -> PropertySetResult:
        """Bir kamera ayarını yazar ve geri okuyarak gerçekten uygulandığını doğrular.

        Ayar desteklenmiyorsa hata yükseltmez; sonucu ``applied=False`` ve
        Türkçe bir açıklama ile döndürür (şartname SORU-1).
        """
        spec = PROPERTY_BY_KEY.get(key)
        if spec is None:
            raise CameraPropertyError(f"Bilinmeyen kamera ayarı: {key}")
        cap = self._require_session().capture
        before = _safe_get(cap, spec.prop_id)
        accepted = _safe_set(cap, spec.prop_id, value)
        after = _safe_get(cap, spec.prop_id)
        applied = after is not None and math.isclose(after, value, rel_tol=tolerance, abs_tol=tolerance)
        if applied:
            msg = f"{spec.label_tr} = {value:g} uygulandı."
        elif not accepted:
            msg = (
                f"{spec.label_tr} ayarı bu kamera/sürücü tarafından desteklenmiyor; "
                "yazılımdan değiştirilemiyor, gerekiyorsa kameranın kendi aracıyla elle ayarlayın."
            )
        else:
            msg = (
                f"{spec.label_tr} için sürücü isteği kabul etti ancak geri okunan değer "
                f"({'—' if after is None else f'{after:g}'}) istenen ({value:g}) ile aynı değil; "
                "ayarın uygulandığı doğrulanamadı."
            )
        return PropertySetResult(key, value, before, after, accepted, applied, msg)

    def probe_resolutions(
        self, candidates: tuple[tuple[int, int], ...] | None = None
    ) -> tuple[tuple[int, int], ...]:
        """Aday çözünürlükleri tek tek dener; gerçek kare boyutu eşleşenleri döndürür.

        Bu işlem kamerayı birkaç kez yeniden yapılandırır ve birkaç saniye
        sürebilir. Sonunda orijinal çözünürlük geri yüklenir.
        """
        session = self._require_session()
        cap = session.capture
        candidates = candidates or self.config.candidate_resolutions
        original = session.frame_size
        supported: list[tuple[int, int]] = []
        for w, h in candidates:
            _safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, w)
            _safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok, frame = self._read_first_frame(cap, attempts=5)
            if ok and frame is not None and frame.shape[1] == w and frame.shape[0] == h:
                supported.append((w, h))
        if original:
            _safe_set(cap, cv2.CAP_PROP_FRAME_WIDTH, original[0])
            _safe_set(cap, cv2.CAP_PROP_FRAME_HEIGHT, original[1])
            ok, frame = self._read_first_frame(cap, attempts=10)
            if ok and frame is not None:
                session.frame_size = (frame.shape[1], frame.shape[0])
                session.last_good_frame_time = self._clock()
        return tuple(supported)


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------


def _safe_release(cap: VideoCaptureLike | None) -> None:
    if cap is None:
        return
    try:
        cap.release()
    except Exception as exc:
        log.warning("Kamera serbest bırakılırken hata (yok sayıldı): %s", exc)


def _safe_get(cap: VideoCaptureLike, prop_id: int) -> float | None:
    try:
        value = float(cap.get(prop_id))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _safe_set(cap: VideoCaptureLike, prop_id: int, value: float) -> bool:
    try:
        return bool(cap.set(prop_id, float(value)))
    except Exception:
        return False


def _read_property(cap: VideoCaptureLike, spec: PropertySpec) -> PropertyReading:
    value = _safe_get(cap, spec.prop_id)
    if value is None or value == -1:
        return PropertyReading(spec.key, spec.label_tr, None, PropertySupport.NOT_REPORTED)
    if spec.key == "fourcc":
        text = decode_fourcc(value)
        if text is None:
            return PropertyReading(spec.key, spec.label_tr, None, PropertySupport.NOT_REPORTED)
        return PropertyReading(spec.key, spec.label_tr, value, PropertySupport.REPORTED, text)
    if value == 0:
        if spec.zero_is_unsupported:
            return PropertyReading(spec.key, spec.label_tr, None, PropertySupport.NOT_REPORTED)
        return PropertyReading(spec.key, spec.label_tr, 0.0, PropertySupport.UNVERIFIED)
    return PropertyReading(spec.key, spec.label_tr, value, PropertySupport.REPORTED)
