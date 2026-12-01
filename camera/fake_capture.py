"""Donanımsız geliştirme ve test için sahte kamera.

``cv2.VideoCapture`` arayüzünü taklit eder. Testlerde ve kamera olmayan
bilgisayarda arayüzü denemek için (``python main.py --fake-camera``)
kullanılır. Ürettiği görüntü sentetiktir ve **ölçüm amaçlı değildir**.

Simüle edilebilen durumlar:
* belirli indekste kamera olmaması / açılamaması,
* açılışta ilk birkaç karenin boş gelmesi,
* desteklenmeyen ayarlar (``get`` 0/-1 döndürür, ``set`` False döndürür),
* sürücünün ``set``i kabul edip değeri uygulamaması,
* çalışma sırasında bağlantının kopması (``unplug``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class FakeDevice:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"
    supported_resolutions: tuple[tuple[int, int], ...] = ((640, 480), (1280, 720), (1920, 1080))
    # Okunabilen ayarlar (prop_id -> değer). Listede olmayanlar -1 döner.
    properties: dict[int, float] = field(
        default_factory=lambda: {
            cv2.CAP_PROP_AUTOFOCUS: 1.0,
            cv2.CAP_PROP_FOCUS: 0.0,
            cv2.CAP_PROP_AUTO_EXPOSURE: 0.75,
            cv2.CAP_PROP_EXPOSURE: -6.0,
            cv2.CAP_PROP_BRIGHTNESS: 128.0,
            cv2.CAP_PROP_CONTRAST: 32.0,
        }
    )
    # set() çağrısını kabul eden ve uygulayan ayarlar
    settable: set[int] = field(
        default_factory=lambda: {cv2.CAP_PROP_AUTOFOCUS, cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_BRIGHTNESS}
    )
    # set() True döndürüp değeri değiştirmeyen ayarlar (gerçek sürücülerde görülür)
    silently_ignored: set[int] = field(default_factory=set)
    open_fails: bool = False
    empty_first_frames: int = 2
    fail_after_reads: int | None = None  # bu kadar başarılı okumadan sonra kopar
    backend_name: str = "FAKE"
    unplugged: bool = False
    pattern: str = "side"   # "side": yan görünüş bandı, "round": uç kesit dairesi
    # v0.10: (genişlik, yükseklik, kare no) → BGR kare üreten kaynak (ör. simulation.live_scene.SimulationScene)
    frame_source: object | None = None


class FakeCapture:
    def __init__(self, device: FakeDevice | None, lock: threading.Lock) -> None:
        self._device = device
        self._lock = lock
        self._opened = device is not None and not device.open_fails
        self._frame_index = 0
        self._reads = 0
        self.released = False
        if device is not None:
            self._w, self._h = device.width, device.height
            self._req = (self._w, self._h)

    # --- VideoCapture API -------------------------------------------------

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        dev = self._device
        if not self._opened or dev is None:
            return False, None
        with self._lock:
            unplugged = dev.unplugged
        if unplugged:
            return False, None
        self._reads += 1
        if self._reads <= dev.empty_first_frames:
            return False, None
        if dev.fail_after_reads is not None and self._reads > dev.fail_after_reads + dev.empty_first_frames:
            return False, None
        self._frame_index += 1
        if dev.frame_source is not None:
            return True, dev.frame_source(self._w, self._h, self._frame_index)
        return True, synthetic_frame(self._w, self._h, self._frame_index, dev.pattern)

    def get(self, prop_id: int) -> float:
        dev = self._device
        if not self._opened or dev is None:
            return 0.0
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        if prop_id == cv2.CAP_PROP_FPS:
            return dev.fps
        if prop_id == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter.fourcc(*dev.fourcc))
        return dev.properties.get(prop_id, -1.0)

    def set(self, prop_id: int, value: float) -> bool:
        dev = self._device
        if not self._opened or dev is None:
            return False
        if prop_id in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
                self._req = (int(value), self._req[1])
            else:
                self._req = (self._req[0], int(value))
            # Sürücü gibi davran: desteklenen en yakın çözünürlüğe yuvarla
            want = self._req
            self._w, self._h = min(
                dev.supported_resolutions,
                key=lambda r: abs(r[0] - want[0]) + abs(r[1] - want[1]),
            )
            return True
        if prop_id in dev.silently_ignored:
            return True
        if prop_id in dev.settable:
            dev.properties[prop_id] = float(value)
            return True
        return False

    def release(self) -> None:
        self._opened = False
        self.released = True

    def getBackendName(self) -> str:
        return self._device.backend_name if self._device else "FAKE"


class FakeCameraFactory:
    """``CameraManager`` için sahte ``capture_factory``.

    ``devices``: indeks -> FakeDevice. Sözlükte olmayan indeks "kamera yok"tur.
    """

    def __init__(self, devices: dict[int, FakeDevice] | None = None) -> None:
        self.devices = devices if devices is not None else {0: FakeDevice()}
        self.created: list[FakeCapture] = []
        self.requested_indices: list[int] = []
        self._lock = threading.Lock()

    def __call__(self, index: int, api_preference: int) -> FakeCapture:
        self.requested_indices.append(index)
        cap = FakeCapture(self.devices.get(index), self._lock)
        self.created.append(cap)
        return cap

    def unplug(self, index: int) -> None:
        """Kameranın USB kablosunun çekilmesini simüle eder (iş parçacığı güvenli)."""
        with self._lock:
            self.devices[index].unplugged = True

    def replug(self, index: int) -> None:
        with self._lock:
            self.devices[index].unplugged = False


_WOUND_CACHE: dict = {}


def _wound_frame(width: int, height: int, kind: str) -> np.ndarray:
    key = (width, height, kind)
    if key not in _WOUND_CACHE:
        from winding.synthetic import render_wound_cable

        img, _ = render_wound_cable(kind, alpha_deg=35.0 if kind == "braid" else 30.0, n_wires=24,
                                    diameter_px=0.5 * height, width=width, height=height, axis_angle_deg=4.0)
        _WOUND_CACHE[key] = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return _WOUND_CACHE[key].copy()


def synthetic_frame(width: int, height: int, frame_index: int, pattern: str = "side") -> np.ndarray:
    """Sentetik kare: "side" = açık zeminde koyu yatay bant (kablo silüeti),
    "round" = koyu zeminde açık daire ve iç boşluk (uç kesit),
    "ring" = gri kâğıt üzerinde gölgeli metal yüzük, "section" = 4 damarlı (3+1) kablo uç kesiti,
    "print" = kılıf baskısı yazılı kablo (``ocr.synthetic``),
    "spiral"/"braid" = sargılı kablo yan görünüşü
    (``winding.synthetic``). Ölçüm amaçlı değildir."""
    offset = int((height / 10) * np.sin(frame_index / 15.0))
    if pattern in ("spiral", "braid", "cross"):
        frame = _wound_frame(width, height, pattern)
    elif pattern == "section":
        key = (width, height, "section")
        if key not in _WOUND_CACHE:
            from cross_section.synthetic import render_cross_section

            _WOUND_CACHE[key] = render_cross_section(4, outer_d=0.6 * height, width=width, height=height,
                                                     n_reduced=1, seed=3)[0]
        frame = _WOUND_CACHE[key].copy()
    elif pattern == "print":
        key = (width, height, "print")
        if key not in _WOUND_CACHE:
            from ocr.synthetic import render_print

            _WOUND_CACHE[key] = render_print(width=width, height=height, angle_deg=3.0)
        frame = _WOUND_CACHE[key].copy()
    elif pattern == "ring":
        # gri kâğıt üzerinde parlak metal yüzük + gölge (zor durum; ölçüm amaçlı değildir)
        rng = np.random.default_rng(frame_index)
        g = np.clip(160 + rng.normal(0, 3, (height, width)), 0, 255).astype(np.uint8)
        frame = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        ro = max(10, height // 5)
        ri = int(ro * 0.8)
        c = (width // 2 + offset, height // 2)
        shadow = frame.copy()
        cv2.circle(shadow, (c[0] + ro // 6, c[1] + ro // 6), ro, (110, 110, 110), -1, cv2.LINE_AA)
        frame = cv2.GaussianBlur(cv2.addWeighted(shadow, 0.6, frame, 0.4, 0), (0, 0), 6)
        for k in range(36):
            a0 = k * 10
            level = int(150 + 80 * np.cos(np.radians(a0 - 135)))
            cv2.ellipse(frame, c, (ro - (ro - ri) // 2,) * 2, 0, a0, a0 + 11, (level,) * 3,
                        ro - ri, cv2.LINE_AA)
        cv2.circle(frame, c, ri, (160, 160, 160), -1, cv2.LINE_AA)
    elif pattern == "round":
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        r = max(6, height // 6)
        c = (width // 2 + offset, height // 2)
        cv2.circle(frame, c, r, (200, 200, 200), -1, cv2.LINE_AA)
        cv2.circle(frame, c, r // 2, (60, 60, 60), -1, cv2.LINE_AA)
    else:
        frame = np.full((height, width, 3), 235, dtype=np.uint8)
        band_h = max(4, height // 6)
        y0 = height // 2 - band_h // 2 + offset
        frame[max(0, y0) : max(0, y0 + band_h), :] = (40, 40, 40)
    cv2.putText(
        frame,
        f"SAHTE KAMERA  #{frame_index}",
        (10, max(20, height // 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.4, width / 1600),
        (0, 0, 200),
        max(1, width // 640),
        cv2.LINE_AA,
    )
    return frame
