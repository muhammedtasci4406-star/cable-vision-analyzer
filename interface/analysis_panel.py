"""Yakalanan kare üzerinde ayrıntılı analizler: sargı (yan görünüş), uç kesit, baskı okuma.

Analizler tam çözünürlüklü yakalanan karede, isteğe bağlı olarak çalışır (canlı akışı
yavaşlatmaz). Sonuçlar ``results`` sözlüğünde tutulur ve ölçüm kaydına eklenir.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "muted")
    return lab


class AnalysisPanel(QWidget):
    overlay_ready = pyqtSignal(object, str)      # BGR görüntü, açıklama
    log = pyqtSignal(str)
    capture_requested = pyqtSignal(str)          # analiz türü: kare yoksa önce yakala

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame_provider: Callable[[], np.ndarray | None] = lambda: None
        self.scale_provider: Callable[[str], tuple[float | None, str | None]] = lambda kind: (None, None)
        self.catalog_provider: Callable[[], object] = lambda: None
        self.expected_cores_provider: Callable[[], int | None] = lambda: None
        self.results: dict[str, dict] = {}
        self.last_winding = None
        self.last_section = None

        # --- sargı
        self.winding_button = QPushButton("Sargı analizi (yakalanan kare)")
        self.winding_label = QLabel("—")
        self.winding_label.setWordWrap(True)
        wb = QGroupBox("Sargı Analizi (yan görünüş, ön ışık)")
        wv = QVBoxLayout(wb)
        wv.addWidget(self.winding_button)
        wv.addWidget(self.winding_label)
        wv.addWidget(_muted(
            "Kablo yüzeyi açılıp 2B frekans analiziyle tel aileleri bulunur: tip, tel açısı α, adım P = π·D/tan α, "
            "eksen boyunca aralık ve görünen boşluk. Sınıf kural tabanlıdır ve gerçek numunelerle doğrulanmamıştır; "
            "skor olasılık değildir. Uzunluklar ölçek yoksa piksel olarak verilir. Kabloyu yatay ve çerçeveyi "
            "boydan boya geçecek şekilde, en az 5–6 tel periyodu görünecek kadar yakın çekin."))

        # --- uç kesit
        self.section_button = QPushButton("Uç kesit analizi (yakalanan kare)")
        self.section_label = QLabel("—")
        self.section_label.setWordWrap(True)
        sb = QGroupBox("Uç Kesit: Damar Sayısı ve Çapları")
        sv = QVBoxLayout(sb)
        sv.addWidget(self.section_button)
        sv.addWidget(self.section_label)
        sv.addWidget(_muted(
            "Kablonun düz kesilmiş ucunu kameraya dik, açık renkli düz bir zemin üzerinde çekin. Dış kılıf, "
            "yuvarlak damarlar, iletken çapları ve damar renkleri bulunur; katalogda damar sayısı tutan kayıtlar "
            "listelenir. Sektör (dilim) biçimli iletkenler bu sürümde desteklenmez. Uç kesit ölçeği "
            "(yuvarlak referansla alınmış) yoksa çaplar piksel olarak verilir. Sonuçlar doğrulanmamıştır."))

        v = QVBoxLayout(self)
        v.addWidget(sb)
        v.addWidget(wb)
        v.addStretch(1)
        self.winding_button.clicked.connect(lambda: self.run("winding"))
        self.section_button.clicked.connect(lambda: self.run("section"))

    def reset(self) -> None:
        """Yeni kare yakalandı: önceki analiz sonuçları bu kareye ait değildir."""
        self.results.clear()
        self.last_winding = None
        self.last_section = None
        self.winding_label.setText("—")
        self.section_label.setText("—")

    def run(self, kind: str):
        frame = self.frame_provider()
        if frame is None:
            self.capture_requested.emit(kind)
            return None
        if kind == "winding":
            return self.run_winding(frame)
        if kind == "section":
            return self.run_section(frame)
        return None

    def run_winding(self, frame: np.ndarray):
        from winding.analysis import analyze_winding, draw_winding_overlay

        k, sid = self.scale_provider("SIDE")
        res = analyze_winding(frame, mm_per_px=k, scale_id=sid)
        self.last_winding = res
        self.results["winding"] = res.as_dict()
        lines = [res.summary_tr()]
        lines += [f"Uyarı: {w}" for w in res.warnings]
        lines.append(f"Süre: {res.processing_ms:.0f} ms")
        self.winding_label.setText("\n".join(lines))
        self.overlay_ready.emit(draw_winding_overlay(frame, res), "Sargı analizi: " + res.label_tr)
        self.log.emit("Sargı analizi: " + res.summary_tr().replace("\n", " | "))
        return res

    def run_section(self, frame: np.ndarray):
        from cross_section.analysis import analyze_cross_section, draw_cross_section_overlay

        k, sid = self.scale_provider("ROUND")
        res = analyze_cross_section(frame, mm_per_px=k, scale_id=sid, catalog=self.catalog_provider(),
                                    expected_cores=self.expected_cores_provider())
        self.last_section = res
        self.results["section"] = res.as_dict()
        lines = [res.summary_tr()] + [f"Uyarı: {w}" for w in res.warnings] + [f"Süre: {res.processing_ms:.0f} ms"]
        self.section_label.setText("\n".join(lines))
        self.overlay_ready.emit(draw_cross_section_overlay(frame, res),
                                f"Uç kesit analizi: {res.n_cores or 0} damar")
        self.log.emit("Uç kesit analizi: " + res.summary_tr().replace("\n", " | "))
        return res
