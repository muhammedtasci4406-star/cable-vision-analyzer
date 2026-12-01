"""Canlı simülasyon sahnesi: sanal kablo kameraya "gösterilir" (kadraja girer, durur, hafifçe titrer).

Uygulamanın canlı akışında sahte kamera kaynağı olarak kullanılır (``python main.py --sim-camera``
veya Simülasyon penceresi). Her kare ``VirtualCamera.apply`` ile gürültü/bulanıklık/JPEG alır ve
sol üstte "SİMÜLASYON" etiketi taşır.
"""

from __future__ import annotations

import math
import threading
from dataclasses import replace

import cv2
import numpy as np

from simulation.cable_model import CableSpec, compose, render_cable
from simulation.runner import prepare_camera
from simulation.virtual_camera import VirtualCamera


class SimulationScene:
    """Zaman/kare indeksine göre sanal kamera karesi üreten sahne."""

    def __init__(self, spec: CableSpec, cam: VirtualCamera | None = None, distance_mm: float | None = None,
                 enter_s: float = 1.2, fixture: bool = True, fps: float = 30.0, seed: int = 0,
                 lighting_override: str | None = None, label: bool = True) -> None:
        self.spec = spec
        self.cam = prepare_camera(spec, cam or VirtualCamera(), distance_mm)
        self.enter_s, self.fixture, self.fps, self.seed, self.label = enter_s, fixture, fps, seed, label
        lit = lighting_override or ("back" if spec.view == "side" and spec.lighting == "both" else spec.lighting)
        self._rc = render_cable(replace(spec, lighting=lit), self.cam, seed)
        self._rng = np.random.default_rng(seed + 7)
        self._lock = threading.Lock()
        self.truth = self._rc.truth

    def pose(self, t: float) -> tuple[float, float, float, tuple[float, float]]:
        """(dx, dy, dönme°, hareket bulanıklığı vektörü px) — kablonun kadraja girişi ve duruşu."""
        h, w = self.cam.height, self.cam.width
        if self.spec.view == "side":
            start = -(h / 2 + self.truth["outer_d_px"])     # yukarıdan iner
            u = min(1.0, t / self.enter_s)
            e = 1 - (1 - u) ** 3
            dy, dx = start * (1 - e), 0.0
            v = start * 3 * (1 - u) ** 2 / self.enter_s / self.fps if u < 1 else 0.0
            mot = (0.0, -v)
        else:
            start = w / 2 + self.truth["outer_d_px"]           # sağdan gelir
            u = min(1.0, t / self.enter_s)
            e = 1 - (1 - u) ** 3
            dx, dy = start * (1 - e), 0.0
            v = start * 3 * (1 - u) ** 2 / self.enter_s / self.fps if u < 1 else 0.0
            mot = (-v, 0.0)
        rot = 0.0
        if not self.fixture and t > self.enter_s:              # elde tutma: küçük titreme
            dx += 1.5 * math.sin(t * 5.1) + 0.7 * math.sin(t * 13.3)
            dy += 1.2 * math.sin(t * 4.3 + 1)
            rot = 0.4 * math.sin(t * 2.2)
        return dx, dy, rot, mot

    def frame_at(self, t: float) -> np.ndarray:
        dx, dy, rot, mot = self.pose(t)
        img, _ = compose(self._rc, dx, dy, rot)
        with self._lock:
            out = self.cam.apply(img, self._rng, motion_px=mot)
        if self.label:
            s = max(1, out.shape[1] // 640)
            x0 = out.shape[1] - int(260 * s)
            cv2.rectangle(out, (x0, 0), (out.shape[1], 22 * s), (0, 0, 160), -1)
            cv2.putText(out, "SIMULASYON - sanal kamera", (x0 + 8, 16 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s,
                        (255, 255, 255), s, cv2.LINE_AA)
        return out

    def frame_source(self, width: int, height: int, frame_index: int) -> np.ndarray:
        """``FakeDevice.frame_source`` imzası. İstenen çözünürlük sahnenin değilse yeniden boyutlanır."""
        f = self.frame_at(frame_index / self.fps)
        if (f.shape[1], f.shape[0]) != (width, height):
            f = cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA)
        return f
