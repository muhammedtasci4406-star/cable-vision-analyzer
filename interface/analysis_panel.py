"""Yakalanan kare üzerinde ayrıntılı analizler: sargı (yan görünüş), uç kesit, kılıf baskısı (OCR).

Analizler tam çözünürlüklü yakalanan karede, isteğe bağlı olarak çalışır (canlı akışı
yavaşlatmaz). Sonuçlar ``results`` sözlüğünde tutulur ve ölçüm kaydına eklenir.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QApplication, QGroupBox, QLabel, QPushButton, QVBoxLayout, QWidget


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
        self.overlays: dict[str, np.ndarray] = {}    # kayıtta PNG olarak saklanır (rapor için)
        self.last_winding = None
        self.last_section = None
        self.last_print = None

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

        # --- kılıf baskısı (OCR)
        self.print_button = QPushButton("Kılıf baskısını oku (yakalanan kare)")
        self.print_label = QLabel("—")
        self.print_label.setWordWrap(True)
        self.print_engine_label = _muted("")
        pb = QGroupBox("Kılıf Baskısı (OCR) ve Katalog Eşleşmesi")
        pv = QVBoxLayout(pb)
        pv.addWidget(self.print_button)
        pv.addWidget(self.print_label)
        pv.addWidget(self.print_engine_label)
        pv.addWidget(_muted(
            "Kablonun üzerindeki baskı (üretici, tip, damar x kesit, gerilim, standart, yıl, metre) okunur ve "
            "katalogla eşleştirilir. Yazının kameraya bakan yüzde, keskin ve parlamasız olmasına dikkat edin; "
            "kabartma veya aşınmış baskıda okuma başarısız olabilir. Okunan değerler baskıdaki metindir, ölçüm "
            "değildir. OCR motoru isteğe bağlıdır (requirements-ocr.txt)."))

        v = QVBoxLayout(self)
        v.addWidget(sb)
        v.addWidget(pb)
        v.addWidget(wb)
        v.addStretch(1)
        self.winding_button.clicked.connect(lambda: self.run("winding"))
        self.section_button.clicked.connect(lambda: self.run("section"))
        self.print_button.clicked.connect(lambda: self.run("print"))
        self.print_engine = None          # testler için motor enjeksiyonu (None: otomatik)
        self._update_engine_label()

    def _update_engine_label(self) -> None:
        if self.print_engine is not None:
            self.print_engine_label.setText("OCR motoru: özel")
            return
        from ocr.engine import get_engine

        eng, _, msg = get_engine()
        self.print_engine_label.setText(msg)
        self.print_button.setToolTip("" if eng else msg)

    def reset(self) -> None:
        """Yeni kare yakalandı: önceki analiz sonuçları bu kareye ait değildir."""
        self.results.clear()
        self.overlays.clear()
        self.last_winding = None
        self.last_section = None
        self.last_print = None
        self.winding_label.setText("—")
        self.section_label.setText("—")
        self.print_label.setText("—")

    def run(self, kind: str):
        frame = self.frame_provider()
        if frame is None:
            self.capture_requested.emit(kind)
            return None
        if kind == "winding":
            return self.run_winding(frame)
        if kind == "section":
            return self.run_section(frame)
        if kind == "print":
            return self.run_print(frame)
        return None

    def run_winding(self, frame: np.ndarray):
        from winding.analysis import analyze_winding, draw_winding_overlay

        k, sid = self.scale_provider("SIDE")
        assist = _yolo_assist(frame)
        geo = assist.get("geometry")
        kw = {} if geo is None else {"center": geo[0], "axis_angle_deg": geo[1], "diameter_px": geo[2]}
        res = analyze_winding(frame, mm_per_px=k, scale_id=sid, **kw)
        if geo is not None and not res.families:          # YOLO konumu işe yaramadıysa modülün kendi bulucusu
            res = analyze_winding(frame, mm_per_px=k, scale_id=sid)
            geo = None
        self.last_winding = res
        extra = []
        if geo is not None:
            extra.append(f"Kablo konumu: YOLO11 segmentasyon maskesi (tespit skoru {assist['detection_score']:.2f})")
        if assist.get("note_tr"):
            extra.append(assist["note_tr"])
            lab = res.classification.label
            if lab is not None and assist["cls"][0] not in (lab.value, "PLAIN" if lab.value == "UNKNOWN" else ""):
                extra.append("UYARI: kural tabanlı sınıf ile YOLO önerisi uyuşmuyor; görüntüyü kontrol edin.")
        summary = res.summary_tr() + ("\n" + "\n".join(extra) if extra else "")
        self.results["winding"] = dict(res.as_dict(), summary_tr=summary,
                                       yolo={"class": assist["cls"][0] if assist.get("cls") else None,
                                             "score": assist["cls"][1] if assist.get("cls") else None,
                                             "geometry_used": geo is not None})
        lines = [summary]
        lines += [f"Uyarı: {w}" for w in res.warnings]
        lines.append(f"Süre: {res.processing_ms:.0f} ms")
        self.winding_label.setText("\n".join(lines))
        self.overlays["winding"] = draw_winding_overlay(frame, res)
        self.overlay_ready.emit(self.overlays["winding"], "Sargı analizi: " + res.label_tr)
        self.log.emit("Sargı analizi: " + res.summary_tr().replace("\n", " | "))
        return res

    def run_section(self, frame: np.ndarray):
        from cross_section.analysis import analyze_cross_section, draw_cross_section_overlay

        k, sid = self.scale_provider("ROUND")
        res = analyze_cross_section(frame, mm_per_px=k, scale_id=sid, catalog=self.catalog_provider(),
                                    expected_cores=self.expected_cores_provider())
        self.last_section = res
        self.results["section"] = dict(res.as_dict(), summary_tr=res.summary_tr())
        lines = [res.summary_tr()] + [f"Uyarı: {w}" for w in res.warnings] + [f"Süre: {res.processing_ms:.0f} ms"]
        self.section_label.setText("\n".join(lines))
        self.overlays["section"] = draw_cross_section_overlay(frame, res)
        self.overlay_ready.emit(self.overlays["section"], f"Uç kesit analizi: {res.n_cores or 0} damar")
        self.log.emit("Uç kesit analizi: " + res.summary_tr().replace("\n", " | "))
        return res

    def run_print(self, frame: np.ndarray):
        from ocr.engine import read_print

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = read_print(frame, catalog=self.catalog_provider(), engine=self.print_engine)
        finally:
            QApplication.restoreOverrideCursor()
        self.last_print = res
        self.results["print"] = dict(res.as_dict(), summary_tr=res.summary_tr())
        lines = [res.summary_tr()] + [f"Not: {n}" for n in res.info.notes] + [f"Uyarı: {w}" for w in res.warnings]
        if res.engine:
            lines.append(f"Motor: {res.engine}" + (f", motor skoru {res.confidence:.2f} (olasılık değil)"
                                                     if res.confidence is not None else ""))
        self.print_label.setText("\n".join(lines))
        self.log.emit("Baskı okuma: " + res.summary_tr().replace("\n", " | "))
        return res


def _yolo_assist(frame: np.ndarray) -> dict:
    try:
        from ai.yolo_runtime import winding_assist

        return winding_assist(frame)
    except Exception:  # YOLO isteğe bağlıdır
        return {}
