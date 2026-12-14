"""Manuel ölçüm penceresi (CVA 1.0 Faz 2, Faz 4'te genişletildi): dondurulmuş karede elle ölçüm.

Modlar (Faz 4): iki nokta · çok noktalı çizgi (kırık çizgi uzunluğu) · çember (≥3 kenar noktası → çap) ·
çizgi profili (çizgi boyunca kenarlar ve ardışık kenarlar arası genişlikler, ör. yalıtım kalınlığı). Otomatik
ölçüm varsa manuel sonuçla karşılaştırılır (fark ve En sayısı). Sağ tık son noktayı siler.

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
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from interface.camera_widget import ImageView, format_number
from measurement.manual import (
    ManualMeasurement,
    compare_with_auto,
    line_profile,
    measure_circle,
    measure_polyline,
    measure_two_points,
)

CSV_HEADER = ["zaman", "x1", "y1", "x2", "y2", "uzaklik_px", "u_px", "uzaklik_mm", "U_mm_k2", "durum", "yontem",
              "kalibrasyon", "notlar", "mod", "noktalar"]
MODES = {"IKI_NOKTA": "İki nokta", "COK_NOKTA": "Çok noktalı çizgi (uzunluk)",
         "CEMBER": "Çember (≥3 kenar noktası → çap)", "PROFIL": "Çizgi profili (kenarlar arası genişlik)"}
MIN_POINTS = {"IKI_NOKTA": 2, "COK_NOKTA": 2, "CEMBER": 3, "PROFIL": 2}


class ManualMeasureDialog(QDialog):
    measured = pyqtSignal(object)            # ManualMeasurement
    log = pyqtSignal(str)

    def __init__(self, out_dir: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manuel ölçüm")
        self.resize(980, 720)
        self.out_dir = Path(out_dir)
        self.frame_provider: Callable[[], Any] = lambda: None
        self.scale_provider: Callable[[], Any] = lambda: None
        self.validity_provider: Callable[[], Any] = lambda: None
        self.auto_provider: Callable[[], Any] = lambda: None      # son otomatik ölçüm (MeasuredValue) | None
        self.frame: np.ndarray | None = None
        self.points: list[tuple[float, float]] = []
        self.result: ManualMeasurement | None = None
        self.result_any: Any = None                               # mod sonucu (Polyline/Circle/LineProfile)
        self.rows: list[tuple[str, Any, Any, list]] = []          # kaydedilecek (yöntem, px, mm, noktalar)

        self.view = ImageView("Kare yok: kamerayı açın ve 'Kareyi al' düğmesine basın.", smooth=True)
        self.view.image_clicked.connect(self.on_click)
        top = QHBoxLayout()
        self.mode = QComboBox()
        for k, v in MODES.items():
            self.mode.addItem(v, k)
        self.mode.currentIndexChanged.connect(lambda _i: self.clear_points())
        top.addWidget(self.mode)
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

    @property
    def mode_key(self) -> str:
        return self.mode.currentData()

    def set_mode(self, key: str) -> None:
        self.mode.setCurrentIndex(self.mode.findData(key))

    def clear_points(self) -> None:
        self.points = []
        self.result = None
        self.result_any = None
        self.rows = []
        self.save_btn.setEnabled(False)
        self._redraw()
        n = MIN_POINTS[self.mode_key]
        self.readout.setText(f"{MODES[self.mode_key]}: en az {n} nokta seçin (sol tık; sağ tık son noktayı siler).")
        self.details.setPlainText("")

    def on_click(self, x: float, y: float, button: int = 1) -> None:
        if self.frame is None:
            return
        if button == 2:
            if self.points:
                self.points.pop()
                self._recompute()
            return
        if button != 1:
            return
        if self.mode_key in ("IKI_NOKTA", "PROFIL") and len(self.points) >= 2:
            self.points = []
        self.points.append((x, y))
        self._recompute()

    def _finish(self, text: str, notes, rows, emit=None) -> None:
        self.rows = rows
        self.save_btn.setEnabled(bool(rows))
        self._redraw()
        self.readout.setText(text)
        lines = list(dict.fromkeys(notes))
        auto = self.auto_provider()
        if auto is not None and rows:
            cmp_ = compare_with_auto(rows[0][2] if rows[0][2].value is not None else rows[0][1], auto)
            if cmp_ is not None:
                lines.insert(0, "Otomatik ölçümle: " + cmp_.text_tr())
        self.details.setPlainText("\n".join(lines))
        if emit is not None:
            self.measured.emit(emit)

    def _recompute(self) -> None:
        mode = self.mode_key
        self.result = None
        self.result_any = None
        if self.frame is None or len(self.points) < MIN_POINTS[mode]:
            self.rows = []
            self.save_btn.setEnabled(False)
            self._redraw()
            if self.points:
                self.readout.setText(f"{len(self.points)} nokta seçildi; en az {MIN_POINTS[mode]} gerekir.")
            return
        sc, val = self.scale_provider(), self.validity_provider()
        try:
            if mode == "IKI_NOKTA":
                r = measure_two_points(self.points[0], self.points[1], sc, self.frame, snap=self.snap.isChecked(),
                                       validity=val)
                self.result = r
                self._finish(self.result_text(r), list(r.distance_px.notes) + list(r.distance_mm.notes),
                             [(r.distance_px.method, r.distance_px, r.distance_mm, [r.p1, r.p2])], r)
            elif mode == "COK_NOKTA":
                r = measure_polyline(self.points, sc, validity=val)
                self.result_any = r
                self._finish(self._mv_text("Uzunluk", r.length_px, r.length_mm) + f" ({len(r.points) - 1} parça)",
                             list(r.length_px.notes) + list(r.length_mm.notes),
                             [(r.length_px.method, r.length_px, r.length_mm, list(r.points))], r)
            elif mode == "CEMBER":
                r = measure_circle(self.points, sc, self.frame, snap=self.snap.isChecked(), validity=val)
                self.result_any = r
                self._finish(self._mv_text("Çap", r.diameter_px, r.diameter_mm)
                             + f"; {len(r.points)} nokta, artık {r.rms_px:.2f} px, yapıştırılan {r.n_snapped}",
                             list(r.diameter_px.notes) + list(r.diameter_mm.notes),
                             [(r.diameter_px.method, r.diameter_px, r.diameter_mm, list(r.points))], r)
            else:
                r = line_profile(self.frame, self.points[0], self.points[1], sc, validity=val)
                self.result_any = r
                parts = [f"Kenar sayısı: {len(r.edges)}"]
                rows = []
                for i, wm in enumerate(r.widths, 1):
                    parts.append(f"{i}. aralık: " + self._mv_text("", wm.distance_px, wm.distance_mm).strip(": "))
                    rows.append(("manuel_cizgi_profili_esf", wm.distance_px, wm.distance_mm, [wm.p1, wm.p2]))
                if not r.edges:
                    parts.append("Çizgi üzerinde belirgin kenar bulunamadı")
                self._finish("; ".join(parts[:4]) + (" …" if len(parts) > 4 else ""),
                             parts[1:] + [n for wm in r.widths for n in wm.distance_mm.notes], rows, r)
        except ValueError as exc:
            self.rows = []
            self.save_btn.setEnabled(False)
            self._redraw()
            self.readout.setText(f"Hesaplanamadı: {exc}")

    @staticmethod
    def _mv_text(label: str, px, mm) -> str:
        t = f"{label}: {format_number(px.value, 2)} px"
        if px.expanded_uncertainty is not None:
            t += f" (± {format_number(px.expanded_uncertainty, 2)} px)"
        if mm.value is not None:
            t += f" = {format_number(mm.value, 3)} mm"
            if mm.expanded_uncertainty is not None:
                t += f" ± {format_number(mm.expanded_uncertainty, 3)} mm (k=2)"
            if mm.status.value != "OK":
                t += f" [{mm.status.value}]"
        else:
            t += f" — mm yok ({mm.status.value})"
        return t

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
        pts = [self.result.p1, self.result.p2] if self.result is not None else list(self.points)
        if self.result_any is not None and hasattr(self.result_any, "points") and self.mode_key == "CEMBER":
            pts = list(self.result_any.points)
        th = max(1, round(max(img.shape[:2]) / 600))
        ra = self.result_any
        if ra is not None and self.mode_key == "CEMBER":
            cv2.circle(img, (int(round(ra.center[0])), int(round(ra.center[1]))),
                       int(round(ra.diameter_px.value / 2)), (0, 255, 0), th, cv2.LINE_AA)
        if len(pts) > 2 and self.mode_key == "COK_NOKTA":
            cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, (0, 255, 0), th, cv2.LINE_AA)
        if ra is not None and self.mode_key == "PROFIL":
            for e in ra.edges:
                cv2.circle(img, (int(round(e.x)), int(round(e.y))), 3 * th, (255, 0, 255), -1, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            c = (int(round(x)), int(round(y)))
            cv2.drawMarker(img, c, (0, 200, 255), cv2.MARKER_CROSS, 6 * th + 8, th)
            cv2.putText(img, str(i + 1), (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, (0, 200, 255), th)
        if len(pts) == 2 and self.mode_key != "CEMBER":
            cv2.line(img, tuple(int(round(v)) for v in pts[0]), tuple(int(round(v)) for v in pts[1]),
                     (0, 255, 0), th, cv2.LINE_AA)
        self.view.show_frame(img)

    def save_result(self) -> Path | None:
        if not self.rows:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / "manuel_olcumler.csv"
        new = not p.exists()
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        out_rows = []
        for method, px, mm, pts in self.rows:
            (x1, y1), (x2, y2) = pts[0], pts[-1]
            out_rows.append([now, f"{x1:.3f}", f"{y1:.3f}", f"{x2:.3f}", f"{y2:.3f}", f"{px.value:.4f}",
                             "" if px.std_uncertainty is None else f"{px.std_uncertainty:.4f}",
                             "" if mm.value is None else f"{mm.value:.5f}",
                             "" if mm.expanded_uncertainty is None else f"{mm.expanded_uncertainty:.5f}",
                             mm.status.value, method, mm.calibration_id or "",
                             " | ".join(dict.fromkeys(list(px.notes) + list(mm.notes))), self.mode_key,
                             " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)])
        try:
            with p.open("a", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh, delimiter=";")
                if new:
                    w.writerow(CSV_HEADER)
                w.writerows(out_rows)
        except OSError as exc:
            self.readout.setText(f"Kaydedilemedi: {exc}")
            return None
        self.log.emit(f"Manuel ölçüm kaydedildi ({MODES[self.mode_key]}): {self.readout.text()} → {p.name}")
        return p
