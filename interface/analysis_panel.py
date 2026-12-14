"""Yakalanan kare üzerinde ayrıntılı analizler: sargı (yan görünüş), uç kesit, kılıf baskısı (OCR).

Analizler tam çözünürlüklü yakalanan karede, isteğe bağlı olarak çalışır (canlı akışı
yavaşlatmaz). Sonuçlar ``results`` sözlüğünde tutulur ve ölçüm kaydına eklenir.

v0.11: düğmeden başlatılan analiz (``run``) ayrı bir ``QThread``'de hesaplanır; arayüz donmaz
(1080p sargı analizi saniyeler sürebilir). Hesap kısmı (``compute_*``) Qt bilmez; sonuç GUI
iş parçacığında ``_apply_*`` ile ekrana yazılır. ``run_winding/run_section/run_print`` geriye
uyumluluk için eşzamanlı çalışmaya devam eder.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
from PyQt5.QtCore import QObject, QThread, pyqtSignal
from PyQt5.QtWidgets import QComboBox, QGridLayout, QGroupBox, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

log_ = logging.getLogger(__name__)

KIND_LABEL_TR = {"winding": "Sargı analizi", "section": "Uç kesit analizi", "print": "Baskı okuma",
                 "defects": "Yüzey kusur adayları"}


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "muted")
    return lab


# --------------------------------------------------------------------------
# Hesap (Qt'siz; iş parçacığında çalışır)
# --------------------------------------------------------------------------


def compute_winding(frame: np.ndarray, scale: tuple[float | None, str | None]) -> tuple[Any, dict]:
    from winding.analysis import analyze_winding

    k, sid, *_ = scale                      # uzunluklar (adım, aralık) yalnızca a ile çevrilir; b çap terimidir
    assist = _yolo_assist(frame)
    geo = assist.get("geometry")
    kw = {} if geo is None else {"center": geo[0], "axis_angle_deg": geo[1], "diameter_px": geo[2]}
    res = analyze_winding(frame, mm_per_px=k, scale_id=sid, **kw)
    if geo is not None and not res.families:          # YOLO konumu işe yaramadıysa modülün kendi bulucusu
        res = analyze_winding(frame, mm_per_px=k, scale_id=sid)
        geo = None
    return res, {"assist": assist, "geo": geo}


def compute_section(frame: np.ndarray, scale: tuple[float | None, str | None], catalog,
                    expected_cores: int | None) -> tuple[Any, dict]:
    from cross_section.analysis import analyze_cross_section

    k, sid, *rest = scale                   # (mm/px, kimlik[, ScaleCalibration]) — 3. öğe v0.15
    sc = rest[0] if rest else None
    if sc is not None:
        return analyze_cross_section(frame, scale=sc, catalog=catalog, expected_cores=expected_cores), {}
    return analyze_cross_section(frame, mm_per_px=k, scale_id=sid, catalog=catalog,
                                 expected_cores=expected_cores), {}


def compute_defects(frame: np.ndarray, scale: tuple) -> tuple[Any, dict]:
    """Faz 4: yan görünüşte yüzey kusur ADAYLARI. Kablo konumu YOLO (kablo_yan) veya klasik bant bulucudan."""
    import cv2

    from surface.defects import find_surface_defects
    from winding.analysis import _locate_band

    _k, _sid, *rest = scale
    sc = rest[0] if rest else None
    assist = _yolo_assist(frame)
    geo = assist.get("geometry")
    src = "YOLO kablo_yan"
    if geo is None:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        band = _locate_band(gray)
        if band is None:
            raise ValueError("Kablo yan görünüşü bulunamadı (kabloyu yatay ve çerçeveyi boydan boya geçecek "
                             "şekilde çekin)")
        ang, d, c = band
        geo, src = (c, ang, d), "klasik bant bulucu"
    return find_surface_defects(frame, geo, scale=sc), {"geo": geo, "source": src}


def compute_print(frame: np.ndarray, catalog, engine) -> tuple[Any, dict]:
    from ocr.engine import read_print

    return read_print(frame, catalog=catalog, engine=engine), {}


class _AnalysisWorker(QObject):
    finished = pyqtSignal(str, object, object, str)      # tür, sonuç, ek bilgi, hata metni

    def __init__(self, kind: str, fn: Callable[[], tuple[Any, dict]]) -> None:
        super().__init__()
        self.kind = kind
        self.fn = fn

    def run(self) -> None:
        try:
            res, extra = self.fn()
            self.finished.emit(self.kind, res, extra, "")
        except Exception as exc:  # kullanıcıya gösterilir, sessizce yutulmaz
            log_.exception("%s başarısız", self.kind)
            self.finished.emit(self.kind, None, None, f"{type(exc).__name__}: {exc}")


class AnalysisPanel(QWidget):
    overlay_ready = pyqtSignal(object, str)      # BGR görüntü, açıklama
    log = pyqtSignal(str)
    capture_requested = pyqtSignal(str)          # analiz türü: kare yoksa önce yakala
    analysis_finished = pyqtSignal(str, bool)    # tür, başarılı mı
    # v0.17 aktif öğrenme: görev, tahmin, düzeltme, skor (yoksa None), kare
    correction_requested = pyqtSignal(str, str, str, object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame_provider: Callable[[], np.ndarray | None] = lambda: None
        self.scale_provider: Callable[[str], tuple] = lambda kind: (None, None)   # (k, kimlik[, ScaleCalibration])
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

        # --- Faz 4: dış yüzey kusur adayları
        self.last_defects = None
        self.defects_button = QPushButton("Yüzey kusur adaylarını bul (yakalanan kare)")
        self.defects_label = QLabel("—")
        self.defects_label.setWordWrap(True)
        db = QGroupBox("Dış Yüzey: Kusur Adayları (yan görünüş)")
        dv = QVBoxLayout(db)
        dv.addWidget(self.defects_button)
        dv.addWidget(self.defects_label)
        dv.addWidget(_muted(
            "Yüzeyin geri kalanından belirgin biçimde farklı bölgeler (çizik, ezik, kabarcık, kir olabilir) "
            "işaretlenir. Sargı / örgü gibi düzenli desen kusur sayılmaz. Kusur TÜRÜ söylenmez: o model gerçek "
            "kusurlu numunelerle eğitilmedi. Adayları gözle kontrol edin."))
        self.defects_button.clicked.connect(lambda: self.run("defects"))
        self._defects_box = db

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

        # --- v0.17 düzelt ve öğret (aktif öğrenme)
        from winding.analysis import CLASS_TR
        self.last_frames: dict[str, np.ndarray] = {}
        self.fix_class_combo = QComboBox()
        for wc, tr in CLASS_TR.items():
            if wc.value != "UNKNOWN":
                self.fix_class_combo.addItem(tr, wc.value)
        self.fix_class_button = QPushButton("Doğru sargı tipini kaydet")
        self.fix_cores_spin = QSpinBox()
        self.fix_cores_spin.setRange(1, 61)
        self.fix_cores_spin.setValue(3)
        self.fix_cores_button = QPushButton("Doğru damar sayısını kaydet")
        self.fix_class_button.setEnabled(False)
        self.fix_cores_button.setEnabled(False)
        self.learning_label = _muted("Sonuç yanlışsa doğrusunu seçip kaydedin: kare veri setine etiketli eklenir, "
                                     "yeterli düzeltme birikince model atölyesinden yeniden eğitim önerilir.")
        fb = QGroupBox("Düzelt ve Öğret (aktif öğrenme)")
        fg = QGridLayout(fb)
        fg.addWidget(self.fix_class_combo, 0, 0)
        fg.addWidget(self.fix_class_button, 0, 1)
        fg.addWidget(self.fix_cores_spin, 1, 0)
        fg.addWidget(self.fix_cores_button, 1, 1)
        fg.addWidget(self.learning_label, 2, 0, 1, 2)
        self.fix_class_button.clicked.connect(self.on_fix_class)
        self.fix_cores_button.clicked.connect(self.on_fix_cores)

        v = QVBoxLayout(self)
        v.addWidget(sb)
        v.addWidget(pb)
        v.addWidget(wb)
        v.addWidget(self._defects_box)
        v.addWidget(fb)
        v.addStretch(1)
        self.winding_button.clicked.connect(lambda: self.run("winding"))
        self.section_button.clicked.connect(lambda: self.run("section"))
        self.print_button.clicked.connect(lambda: self.run("print"))
        self.print_engine = None          # testler için motor enjeksiyonu (None: otomatik)
        self._thread: QThread | None = None
        self._worker: _AnalysisWorker | None = None
        self._generation = 0              # reset() artırır: eski kareye ait geç sonuç gösterilmez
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
        self._generation += 1
        self.results.clear()
        self.overlays.clear()
        self.last_winding = None
        self.last_section = None
        self.last_print = None
        self.last_frames = {}
        self.fix_class_button.setEnabled(False)
        self.fix_cores_button.setEnabled(False)
        self.winding_label.setText("—")
        self.section_label.setText("—")
        self.print_label.setText("—")

    # ------------------------------------------------------------ iş parçacığı
    @property
    def busy(self) -> bool:
        return self._thread is not None

    def _job(self, kind: str, frame: np.ndarray) -> Callable[[], tuple[Any, dict]] | None:
        # Sağlayıcılar GUI iş parçacığında okunur; iş parçacığına yalnızca değerler geçer.
        if kind == "winding":
            scale = self.scale_provider("SIDE")
            return lambda: compute_winding(frame, scale)
        if kind == "section":
            scale, cat, n = self.scale_provider("ROUND"), self.catalog_provider(), self.expected_cores_provider()
            return lambda: compute_section(frame, scale, cat, n)
        if kind == "print":
            cat, eng = self.catalog_provider(), self.print_engine
            return lambda: compute_print(frame, cat, eng)
        if kind == "defects":
            scale = self.scale_provider("SIDE")
            return lambda: compute_defects(frame, scale)
        return None

    def run(self, kind: str) -> bool:
        """Analizi arka planda başlatır. Dönüş: başlatıldı mı. Sonuç ``analysis_finished`` ile bildirilir."""
        if self.busy:
            self.log.emit("Başka bir analiz sürüyor; bitmesini bekleyin.")
            return False
        frame = self.frame_provider()
        if frame is None:
            self.capture_requested.emit(kind)
            return False
        fn = self._job(kind, frame.copy())
        if fn is None:
            return False
        self._set_buttons_enabled(False)
        label = self._labels()[kind]
        label.setText("Analiz sürüyor… (arka planda; arayüz kullanılabilir)")
        self._thread = QThread(self)
        self._worker = _AnalysisWorker(kind, fn)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        gen = self._generation
        self._worker.finished.connect(lambda k, r, e, err, f=frame, g=gen: self._on_done(k, r, e, err, f, g))
        self._thread.start()
        return True

    def _on_done(self, kind: str, res, extra, error: str, frame: np.ndarray, generation: int | None = None) -> None:
        self._thread.quit()
        self._thread.wait(5000)
        self._thread = None
        self._worker = None
        self._set_buttons_enabled(True)
        if generation is not None and generation != self._generation:
            self.log.emit(f"{KIND_LABEL_TR.get(kind, kind)} sonucu atıldı: bu sırada yeni kare yakalandı.")
            self.analysis_finished.emit(kind, False)
            return
        if error:
            label = self._labels()[kind]
            label.setText(f"Hata: {error}")
            self.log.emit(f"{KIND_LABEL_TR.get(kind, kind)} başarısız: {error}")
            self.analysis_finished.emit(kind, False)
            return
        self.last_frames[kind] = frame
        {"winding": self._apply_winding, "section": self._apply_section, "print": self._apply_print,
         "defects": self._apply_defects}[kind](frame, res, extra)
        self.analysis_finished.emit(kind, True)

    def on_fix_class(self) -> bool:
        frame = self.last_frames.get("winding")
        if frame is None or self.last_winding is None:
            return False
        c = self.last_winding.classification
        self.correction_requested.emit("winding_cls", c.label.value if c.label is not None else "",
                                       self.fix_class_combo.currentData(), c.score, frame)
        return True

    def on_fix_cores(self) -> bool:
        frame = self.last_frames.get("section")
        if frame is None or self.last_section is None:
            return False
        self.correction_requested.emit("core_count", str(self.last_section.n_cores or ""),
                                       str(self.fix_cores_spin.value()), None, frame)
        return True

    def wait_idle(self, timeout_ms: int = 30000) -> bool:
        """Testler ve kapanış için: süren analiz bitene kadar bekler (olay döngüsünü işletir)."""
        from PyQt5.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while self.busy and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            QThread.msleep(5)
        return not self.busy

    def _labels(self) -> dict:
        return {"winding": self.winding_label, "section": self.section_label, "print": self.print_label,
                "defects": self.defects_label}

    def _set_buttons_enabled(self, on: bool) -> None:
        for b in (self.winding_button, self.section_button, self.print_button, self.defects_button):
            b.setEnabled(on)

    # ------------------------------------------------------------ eşzamanlı API (geriye uyum)
    def run_winding(self, frame: np.ndarray):
        res, extra = compute_winding(frame, self.scale_provider("SIDE"))
        return self._apply_winding(frame, res, extra)

    def run_section(self, frame: np.ndarray):
        res, extra = compute_section(frame, self.scale_provider("ROUND"), self.catalog_provider(),
                                     self.expected_cores_provider())
        return self._apply_section(frame, res, extra)

    def run_print(self, frame: np.ndarray):
        res, extra = compute_print(frame, self.catalog_provider(), self.print_engine)
        return self._apply_print(frame, res, extra)

    # ------------------------------------------------------------ sonuçları göster (GUI iş parçacığı)
    def _apply_winding(self, frame: np.ndarray, res, extra: dict):
        from winding.analysis import draw_winding_overlay

        assist, geo = extra["assist"], extra["geo"]
        self.last_winding = res
        self.last_frames["winding"] = frame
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
        from dataset_tools.active_learning import needs_confirmation
        c = res.classification
        lab = c.label.value if c.label is not None else None
        self.fix_class_button.setEnabled(True)
        if lab:
            i = self.fix_class_combo.findData(lab)
            if i >= 0:
                self.fix_class_combo.setCurrentIndex(i)
        if needs_confirmation(lab, c.score):
            lines.append("EMİN DEĞİLİM: lütfen aşağıdaki 'Düzelt ve Öğret' bölümünden doğru sargı tipini seçip "
                         "kaydedin (model bu örnekten öğrenir).")
        self.winding_label.setText("\n".join(lines))
        self.overlays["winding"] = draw_winding_overlay(frame, res)
        self.overlay_ready.emit(self.overlays["winding"], "Sargı analizi: " + res.label_tr)
        self.log.emit("Sargı analizi: " + res.summary_tr().replace("\n", " | "))
        return res

    def _apply_section(self, frame: np.ndarray, res, extra: dict):
        from cross_section.analysis import draw_cross_section_overlay

        self.last_section = res
        self.last_frames["section"] = frame
        self.results["section"] = dict(res.as_dict(), summary_tr=res.summary_tr())
        lines = [res.summary_tr()] + [f"Uyarı: {w}" for w in res.warnings] + [f"Süre: {res.processing_ms:.0f} ms"]
        self.section_label.setText("\n".join(lines))
        self.fix_cores_button.setEnabled(True)
        if res.n_cores:
            self.fix_cores_spin.setValue(int(res.n_cores))
        self.overlays["section"] = draw_cross_section_overlay(frame, res)
        self.overlay_ready.emit(self.overlays["section"], f"Uç kesit analizi: {res.n_cores or 0} damar")
        self.log.emit("Uç kesit analizi: " + res.summary_tr().replace("\n", " | "))
        return res

    def _apply_defects(self, frame: np.ndarray, res, extra: dict):
        from surface.defects import draw_defects

        self.last_defects = res
        self.results["defects"] = dict(res.as_dict(), summary_tr=res.summary_tr(), locator=extra.get("source"))
        self.defects_label.setText(res.summary_tr() + f"\nKablo konumu: {extra.get('source')}")
        self.overlays["defects"] = draw_defects(frame, res)
        self.overlay_ready.emit(self.overlays["defects"], f"Yüzey kusur adayları: {len(res.candidates)}")
        self.log.emit(f"Yüzey kusur adayları: {len(res.candidates)} ({extra.get('source')})")
        return res

    def _apply_print(self, frame: np.ndarray, res, extra: dict):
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
    except Exception as exc:  # YOLO isteğe bağlıdır; hata günlüğe yazılır
        log_.warning("YOLO yardımı kullanılamadı: %s", exc)
        return {}
