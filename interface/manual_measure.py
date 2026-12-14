"""Manuel ölçüm penceresi (CVA 1.0 Faz 2): dondurulmuş karede iki nokta → uzaklık (px, kalibrasyonla mm).

Sol tık: nokta (1., 2.; üçüncü tık yeni ölçüme başlar). "Kenara yapıştır" açıksa noktalar iki nokta
doğrultusundaki en yakın kenara ESF ile alt piksel taşınır. Hesap ``measurement.manual`` içindedir; bu pencere
yalnız gösterir ve kaydeder (CSV + çalışma alanı günlüğü). Kalibrasyon geçersizse mm gösterilmez.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from interface.camera_widget import ImageView, format_number
from measurement.manual import ManualMeasurement, measure_two_points

CSV_HEADER = ["zaman", "x1", "y1", "x2", "y2", "uzaklik_px", "u_px", "uzaklik_mm", "U_mm_k2", "durum", "yontem",
              "kalibrasyon", "notlar"]


class ManualMeasureDialog(QDialog):
    measured = pyqtSignal(object)            # ManualMeasurement
    log = pyqtSignal(str)

    def __init__(self, out_dir: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manuel ölçüm (iki nokta)")
        self.resize(980, 720)
        self.out_dir = Path(out_dir)
        self.frame_provider: Callable[[], Any] = lambda: None
        self.scale_provider: Callable[[], Any] = lambda: None
        self.validity_provider: Callable[[], Any] = lambda: None
        self.frame: np.ndarray | None = None
        self.points: list[tuple[float, float]] = []
        self.result: ManualMeasurement | None = None

        self.view = ImageView("Kare yok: kamerayı açın ve 'Kareyi al' düğmesine basın.", smooth=True)
        self.view.image_clicked.connect(self.on_click)
        top = QHBoxLayout()
        self.grab_btn = QPushButton("Kareyi al (dondur)")
        self.grab_btn.clicked.connect(self.grab_frame)
        self.snap = QCheckBox("Kenara yapıştır (alt piksel)")
        self.snap.setChecked(True)
        self.snap.toggled.connect(lambda _c: self._recompute())
        self.clear_btn = QPushButton("Noktaları temizle")
        self.clear_btn.clicked.connect(self.clear_points)
        self.save_btn = QPushButton("Ölçümü kaydet")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_result)
        for wdg in (self.grab_btn, self.snap, self.clear_btn, self.save_btn):
            top.addWidget(wdg)
        top.addStretch(1)
        self.readout = QLabel("İki nokta seçin.")
        self.readout.setWordWrap(True)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(130)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.readout)
        lay.addWidget(self.details)

    # ------------------------------------------------------------------
    def grab_frame(self) -> bool:
        frame = self.frame_provider()
        if frame is None:
            self.readout.setText("Canlı kare yok: kamerayı açın.")
            return False
        self.set_frame(frame)
        return True

    def set_frame(self, frame: np.ndarray) -> None:
        self.frame = frame.copy()
        self.clear_points()

    def clear_points(self) -> None:
        self.points = []
        self.result = None
        self.save_btn.setEnabled(False)
        self._redraw()
        self.readout.setText("İki nokta seçin (sol tık).")
        self.details.setPlainText("")

    def on_click(self, x: float, y: float, button: int = 1) -> None:
        if self.frame is None or button != 1:
            return
        if len(self.points) >= 2:
            self.points = []
        self.points.append((x, y))
        self._recompute()

    def _recompute(self) -> None:
        if self.frame is None or len(self.points) < 2:
            self.result = None
            self.save_btn.setEnabled(False)
            self._redraw()
            if self.points:
                self.readout.setText("1. nokta seçildi; 2. noktayı seçin.")
            return
        r = measure_two_points(self.points[0], self.points[1], self.scale_provider(), self.frame,
                               snap=self.snap.isChecked(), validity=self.validity_provider())
        self.result = r
        self.save_btn.setEnabled(True)
        self._redraw()
        self.readout.setText(self.result_text(r))
        self.details.setPlainText("\n".join(dict.fromkeys(list(r.distance_px.notes) + list(r.distance_mm.notes))))
        self.measured.emit(r)

    @staticmethod
    def result_text(r: ManualMeasurement) -> str:
        px = r.distance_px
        t = f"Uzaklık: {format_number(px.value, 2)} px (± {format_number(px.expanded_uncertainty, 2)} px, k=2)"
        mm = r.distance_mm
        if mm.value is not None:
            t += f" = {format_number(mm.value, 3)} mm"
            if mm.expanded_uncertainty is not None:
                t += f" ± {format_number(mm.expanded_uncertainty, 3)} mm (k=2)"
            if mm.status.value != "OK":
                t += f" [{mm.status.value}]"
        else:
            t += f" — mm yok ({mm.status.value})"
        t += f"; açı {format_number(r.angle_deg, 1)}°"
        if any(r.snapped):
            t += "; kenara yapıştırıldı: " + ", ".join("evet" if s else "hayır" for s in r.snapped)
        return t

    def _redraw(self) -> None:
        if self.frame is None:
            return
        img = self.frame.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        pts = [self.result.p1, self.result.p2] if self.result is not None else self.points
        th = max(1, round(max(img.shape[:2]) / 600))
        for i, (x, y) in enumerate(pts):
            c = (int(round(x)), int(round(y)))
            cv2.drawMarker(img, c, (0, 200, 255), cv2.MARKER_CROSS, 6 * th + 8, th)
            cv2.putText(img, str(i + 1), (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, (0, 200, 255), th)
        if len(pts) == 2:
            cv2.line(img, tuple(int(round(v)) for v in pts[0]), tuple(int(round(v)) for v in pts[1]),
                     (0, 255, 0), th, cv2.LINE_AA)
        self.view.show_frame(img)

    def save_result(self) -> Path | None:
        r = self.result
        if r is None:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / "manuel_olcumler.csv"
        new = not p.exists()
        mm = r.distance_mm
        row = [datetime.now().astimezone().isoformat(timespec="seconds"), f"{r.p1[0]:.3f}", f"{r.p1[1]:.3f}",
               f"{r.p2[0]:.3f}", f"{r.p2[1]:.3f}", f"{r.distance_px.value:.4f}",
               f"{r.distance_px.std_uncertainty:.4f}", "" if mm.value is None else f"{mm.value:.5f}",
               "" if mm.expanded_uncertainty is None else f"{mm.expanded_uncertainty:.5f}", mm.status.value,
               r.distance_px.method, mm.calibration_id or "",
               " | ".join(dict.fromkeys(list(r.distance_px.notes) + list(mm.notes)))]
        try:
            with p.open("a", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh, delimiter=";")
                if new:
                    w.writerow(CSV_HEADER)
                w.writerow(row)
        except OSError as exc:
            self.readout.setText(f"Kaydedilemedi: {exc}")
            return None
        self.log.emit(f"Manuel ölçüm kaydedildi: {self.result_text(r)} → {p.name}")
        return p
