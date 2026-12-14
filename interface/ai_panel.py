"""Yapay zekâ paneli: doğrulayıcı modeli, etiketleme, tek tıkla eğitim ve değerlendirme raporu.

Akış: kare yakala → "Kareyi etiketle" (adayları onayla/reddet, numuneye bağla) → yeterli
veri olunca "Modeli eğit" → rapor (sentetik test + kullanıcı test numuneleri + gerçek yüzük)
→ model otomatik etkin olur. "Yerleşik modele dön" kullanıcı modelini yedekleyip kaldırır.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ai.verifier import BUILTIN_MODEL, VerifierModel, load_active_model


def _pct(v) -> str:
    return "—" if v is None else f"%{v * 100:.1f}"


def _score(v) -> str:
    """Model skoru 0–1 ölçeğinde yazılır; yüzde gibi gösterilmez (ölçüm doğruluğu / olasılık değildir)."""
    return "—" if v is None else f"{v:.2f}"


def report_html(report: dict | None) -> str:
    if not report:
        return "<i>Bu modelin değerlendirme raporu yok.</i>"
    s = report.get("synthetic", {})
    cm = s.get("candidate_metrics") or {}
    parts = ["<b>Sentetik test (eğitimde kullanılmayan ayrı sahneler)</b>",
             f"Aday düzeyi: kesinlik {_pct(cm.get('precision'))}, duyarlılık {_pct(cm.get('recall'))}, "
             f"AUC {cm.get('auc', 0) or 0:.3f} ({cm.get('n', 0)} aday)"]
    sl = s.get("scene_level") or {}
    if sl:
        k, a = sl.get("klasik", {}), sl.get("klasik+AI", {})
        parts.append(f"Sahne düzeyi nesne kesinliği: klasik {_pct(k.get('precision'))} → AI ile "
                     f"{_pct(a.get('precision'))}; duyarlılık {_pct(k.get('recall'))} → {_pct(a.get('recall'))}")
    u = report.get("user")
    if u:
        parts.append("<br><b>Kullanıcı verisi</b>")
        parts.append(f"{u.get('images', 0)} görüntü, {u.get('groups', 0)} numune grubu, "
                     f"{u.get('positive', 0)} onaylı nesne / {u.get('candidates', 0)} aday")
        tm = u.get("test_metrics")
        if tm:
            parts.append(f"Test numunelerinde ({u.get('test_groups', 0)} numune, eğitimde yok): kesinlik "
                         f"{_pct(tm.get('precision'))}, duyarlılık {_pct(tm.get('recall'))}")
        if u.get("warning"):
            parts.append(f"<span style='color:#d08a00'>⚠ {u['warning']}</span>")
    rr = report.get("real_ring") or {}
    if "ai_found" in rr:
        d = rr.get("ai_diameter_px")
        parts.append("<br><b>Tek gerçek kare (kullanıcının yüzüğü)</b>")
        parts.append(f"Klasik: {rr.get('classic_found')} nesne, AI ile: {rr.get('ai_found')} nesne"
                     + (f", AI skoru {_score(rr.get('ai_score'))} (olasılık değil), dış çap {d:.1f} px (AI çapı değiştirmez)"
                        if d else ""))
    parts.append("<br><span style='color:#888'>Bu sayılar sentetik veriye ve tek gerçek kareye dayanır; "
                 "gerçek kamera başarımı ancak sizin etiketlediğiniz numunelerle ölçülür.</span>")
    return "<br>".join(parts)


def _to_pixmap(bgr: np.ndarray, max_w: int = 640) -> QPixmap:
    h, w = bgr.shape[:2]
    s = min(1.0, max_w / w)
    img = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1 else bgr
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    rgb = np.ascontiguousarray(rgb)
    q = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class _DragLabel(QLabel):
    """Önizleme: fareyle sürükleyerek kutu çizilir (v0.9), sağ tık son elle çizilen kutuyu siler."""

    box_drawn = pyqtSignal(float, float, float, float)     # görüntü koordinatında x, y, w, h
    undo = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.scale = 1.0           # gösterilen piksel / görüntü pikseli
        self._start = None
        self._cur = None

    def _to_image(self, pos):
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        ox = (self.width() - pm.width()) / 2.0
        oy = (self.height() - pm.height()) / 2.0
        x = min(max(pos.x() - ox, 0.0), pm.width() - 1.0)
        y = min(max(pos.y() - oy, 0.0), pm.height() - 1.0)
        return x / self.scale, y / self.scale

    def mousePressEvent(self, ev):
        if ev.button() == Qt.RightButton:
            self.undo.emit()
            return
        self._start = self._to_image(ev.pos())

    def mouseReleaseEvent(self, ev):
        if self._start is None or ev.button() != Qt.LeftButton:
            return
        end = self._to_image(ev.pos())
        (x0, y0), self._start = self._start, None
        if end is None:
            return
        x, y = min(x0, end[0]), min(y0, end[1])
        w, h = abs(end[0] - x0), abs(end[1] - y0)
        if w >= 6 and h >= 6:
            self.box_drawn.emit(x, y, w, h)


class LabelDialog(QDialog):
    """Yakalanan karedeki adayları onaylama/reddetme; listede olmayan nesne için elle kutu çizme."""

    def __init__(self, frame: np.ndarray, proposals: list[dict], sample_text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Kareyi etiketle — AI veri seti")
        self.frame = frame
        self.proposals = proposals
        self.manual: list[list[float]] = []
        self.preview = _DragLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setCursor(Qt.CrossCursor)
        self.preview.box_drawn.connect(self.add_manual_box)
        self.preview.undo.connect(self.undo_manual_box)
        self.list = QListWidget()
        for i, p in enumerate(proposals):
            s = "AI skoru —" if p["ai_score"] is None else f"AI skoru {p['ai_score']:.2f}"
            it = QListWidgetItem(f"#{i + 1}: Ø {p['diameter_px']:.1f} px, {s}, kaynak {', '.join(p['sources'])}"
                                 + (" , iç kenar var" if p["inner"] else ""))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if p["accept"] else Qt.Unchecked)
            self.list.addItem(it)
        self.list.itemChanged.connect(lambda _: self._draw())
        info = QLabel(f"Numune: <b>{sample_text}</b><br>İşaretli olanlar <b>gerçek yuvarlak nesne</b> "
                      "(kablo kesiti, halka, pim) olarak, işaretsizler <b>yanıltıcı</b> (yazı, gölge, parlama) "
                      "olarak kaydedilir. Listede olmayan bir kablo için <b>görüntü üzerinde fareyle sürükleyip kutu "
                      "çizin</b> (sarı); sağ tık son çizilen kutuyu siler.")
        info.setWordWrap(True)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addWidget(self.preview, 1)
        v.addWidget(info)
        v.addWidget(self.list)
        v.addWidget(bb)
        self._draw()
        self.resize(720, 760)

    def checked(self) -> list[bool]:
        return [self.list.item(i).checkState() == Qt.Checked for i in range(self.list.count())]

    def add_manual_box(self, x: float, y: float, w: float, h: float) -> None:
        self.manual.append([float(x), float(y), float(w), float(h)])
        self._draw()

    def undo_manual_box(self) -> None:
        if self.manual:
            self.manual.pop()
            self._draw()

    def _draw(self) -> None:
        img = self.frame.copy() if self.frame.ndim == 3 else cv2.cvtColor(self.frame, cv2.COLOR_GRAY2BGR)
        t = max(1, img.shape[1] // 400)
        for i, (p, ok) in enumerate(zip(self.proposals, self.checked())):
            c = (60, 200, 60) if ok else (60, 60, 230)
            cx, cy = map(int, p["center"])
            cv2.circle(img, (cx, cy), int(p["diameter_px"] / 2), c, t * 2, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (cx - 8 * t, cy + 6 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, c, 2 * t)
        for x, y, w, h in self.manual:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 215, 255), t * 2, cv2.LINE_AA)
        self.preview.scale = min(1.0, 640 / img.shape[1])
        self.preview.setPixmap(_to_pixmap(img))


class _TrainWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(object, str)      # rapor | None, hata

    def __init__(self, out_path: Path, dataset_dir: Path, scene_eval: int):
        super().__init__()
        self.out_path, self.dataset_dir, self.scene_eval = out_path, dataset_dir, scene_eval

    def run(self) -> None:
        from ai.training import load_synthetic_cache, train_and_evaluate

        try:
            n_scenes = 1200 if load_synthetic_cache() is not None else 300
            rep = train_and_evaluate(self.out_path, self.dataset_dir, n_scenes=n_scenes, n_test_scenes=100,
                                     progress=self.progress.emit, use_cache=True, scene_eval=self.scene_eval)
            self.finished.emit(rep, "")
        except Exception as exc:  # eğitim hatası arayüzü düşürmemeli
            self.finished.emit(None, f"{type(exc).__name__}: {exc}")


MIN_DETECTOR_FRAMES = 5


class _DetTrainWorker(QObject):
    progress = pyqtSignal(str)
    finished = pyqtSignal(object, str)

    def __init__(self, out_path: Path, dataset_dir: Path, steps: int):
        super().__init__()
        self.out_path, self.dataset_dir, self.steps = out_path, dataset_dir, steps
        self.stop = False

    def run(self) -> None:
        from ai.learned_detector import BUILTIN_MODEL_PATH
        from ai.round_detector_net import train

        try:
            meta = train(self.out_path, self.dataset_dir, steps=self.steps, lr=1e-3, workers=0,
                         init_from=BUILTIN_MODEL_PATH.with_suffix(".pt"), progress=self.progress.emit,
                         eval_scenes=60, should_stop=lambda: self.stop)
            self.finished.emit(meta, "")
        except Exception as exc:  # eğitim hatası arayüzü düşürmemeli
            self.finished.emit(None, f"{type(exc).__name__}: {exc}")


class AIPanel(QWidget):
    verifier_changed = pyqtSignal(object, float)     # VerifierModel | None, eşik
    detector_changed = pyqtSignal()                  # yeni dedektör modeli diskte: yeniden yükle
    log = pyqtSignal(str)

    def __init__(self, user_model_path: Path, dataset_dir: Path, parent=None):
        super().__init__(parent)
        self.user_model_path = Path(user_model_path)
        self.dataset_dir = Path(dataset_dir)
        self.model: VerifierModel | None = None
        self.model_text = ""
        self.scene_eval = 40
        self._thread: QThread | None = None
        self._worker: _TrainWorker | None = None
        self.frame_provider = None           # () -> (frame | None, sample_text, sample_code, session)

        # --- doğrulayıcı
        self.verifier_check = QCheckBox("AI nesne doğrulayıcıyı kullan")
        self.verifier_check.setToolTip("Klasik dedektörün adaylarından yazı, gölge, parlama ve dokuyu ayıklar. "
                                       "Çapı ölçmez; çap her zaman klasik kenar ölçümünden gelir.")
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.05, 0.95)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(0.5)
        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        self.report_view = QTextBrowser()
        self.report_view.setMinimumHeight(150)
        vb = QGroupBox("AI Nesne Doğrulayıcı")
        g = QGridLayout(vb)
        g.addWidget(self.verifier_check, 0, 0, 1, 2)
        g.addWidget(QLabel("Kabul eşiği (sınıflandırma skoru):"), 1, 0)
        g.addWidget(self.threshold_spin, 1, 1)
        g.addWidget(self.model_label, 2, 0, 1, 2)
        g.addWidget(self.report_view, 3, 0, 1, 2)

        # --- veri seti ve eğitim
        self.dataset_label = QLabel()
        self.dataset_label.setWordWrap(True)
        self.label_button = QPushButton("Yakalanan kareyi etiketle…")
        self.label_button.setEnabled(False)
        self.train_button = QPushButton("Modeli eğit ve değerlendir")
        self.revert_button = QPushButton("Yerleşik modele dön")
        self.train_log = QPlainTextEdit()
        self.train_log.setReadOnly(True)
        self.train_log.setMaximumHeight(110)
        self.train_log.setMaximumBlockCount(300)
        tb = QGroupBox("Veri Toplama ve Eğitim")
        tv = QVBoxLayout(tb)
        tv.addWidget(self.dataset_label)
        tv.addWidget(self.label_button)
        hb = QHBoxLayout()
        hb.addWidget(self.train_button)
        hb.addWidget(self.revert_button)
        tv.addLayout(hb)
        tv.addWidget(self.train_log)
        steps = QLabel("1) Numune seçin ve kamerayı açın  2) Farklı ışık/konumda kare yakalayın  "
                       "3) Kareyi etiketleyin  4) En az 2–3 farklı numune olunca modeli eğitin. "
                       "Değerlendirme numune düzeyinde ayrılır (aynı kablo hem eğitimde hem testte olmaz).")
        steps.setWordWrap(True)
        steps.setProperty("role", "muted")
        tv.addWidget(steps)

        # --- isteğe bağlı YOLO
        self.yolo_check = QCheckBox("Öğrenilmiş aday önerici (YOLO biçimli ONNX dedektör)")
        self.yolo_check.setEnabled(False)
        self.yolo_label = QLabel()
        self.yolo_label.setWordWrap(True)
        self.yolo_label.setProperty("role", "muted")
        self.det_train_button = QPushButton("Dedektörü kendi karelerimle eğit")
        self.det_train_button.setToolTip("Veri setindeki etiketli kareler + sentetik sahnelerle yerleşik dedektörü "
                                         "ince ayarlar (torch gerekir: pip install -r requirements-ml.txt). "
                                         "Kamera çalışmaya devam eder.")
        self.det_revert_button = QPushButton("Yerleşik dedektöre dön")
        self.det_log = QPlainTextEdit()
        self.det_log.setReadOnly(True)
        self.det_log.setMaximumHeight(90)
        self.det_log.setMaximumBlockCount(200)
        yb = QGroupBox("Gelişmiş: öğrenilmiş dedektör")
        yv = QVBoxLayout(yb)
        yv.addWidget(self.yolo_check)
        yv.addWidget(self.yolo_label)
        dh = QHBoxLayout()
        dh.addWidget(self.det_train_button)
        dh.addWidget(self.det_revert_button)
        yv.addLayout(dh)
        yv.addWidget(self.det_log)
        self._det_thread: QThread | None = None
        self._det_worker = None
        self.det_train_button.clicked.connect(lambda: self.start_detector_training())
        self.det_revert_button.clicked.connect(self.on_detector_revert)

        v = QVBoxLayout(self)
        v.addWidget(vb)
        v.addWidget(tb)
        v.addWidget(yb)
        v.addStretch(1)

        self.verifier_check.toggled.connect(lambda _: self._emit())
        self.threshold_spin.valueChanged.connect(lambda _: self._emit())
        self.label_button.clicked.connect(self.on_label)
        self.train_button.clicked.connect(self.start_training)
        self.revert_button.clicked.connect(self.on_revert)
        self.reload_model()
        self.update_dataset_label()

    # -------------------------------------------------------------- model
    def reload_model(self) -> None:
        self.model, self.model_text = load_active_model(self.user_model_path)
        ok = self.model is not None
        self.verifier_check.setEnabled(ok)
        if not ok:
            self.verifier_check.setChecked(False)
        elif not self.verifier_check.isChecked():
            self.verifier_check.setChecked(True)
        meta = self.model.meta if ok else {}
        when = str(meta.get("trained_at", ""))[:16].replace("T", " ")
        self.model_label.setText(f"<b>Etkin model:</b> {self.model_text}" + (f", eğitim {when}" if when else "")
                                 + ("" if ok else " — klasik dedektör tek başına çalışır."))
        self.report_view.setHtml(report_html(meta.get("report")))
        self.revert_button.setEnabled(self.user_model_path.exists())
        self._emit()

    def _emit(self) -> None:
        model = self.model if self.verifier_check.isChecked() else None
        self.verifier_changed.emit(model, float(self.threshold_spin.value()))

    @property
    def active_model(self) -> VerifierModel | None:
        return self.model if self.verifier_check.isChecked() else None

    def on_revert(self) -> None:
        if not self.user_model_path.exists():
            return
        backup = self.user_model_path.with_name(
            f"{self.user_model_path.stem}_yedek_{_dt.datetime.now():%Y%m%d_%H%M%S}.npz")
        self.user_model_path.rename(backup)
        self.log.emit(f"Kullanıcı modeli kaldırıldı (yedek: {backup.name}); yerleşik model etkin.")
        self.reload_model()

    def set_yolo_status(self, available: bool, message: str) -> None:
        self.yolo_check.setEnabled(available)
        if not available:
            self.yolo_check.setChecked(False)
        self.yolo_label.setText(message + ("" if available else
                                           " Bu isteğe bağlıdır; AI doğrulayıcı onsuz çalışır."))

    # ---------------------------------------------------------- veri seti
    def update_dataset_label(self) -> None:
        from ai.training import dataset_summary

        s = dataset_summary(self.dataset_dir)
        txt = (f"Veri seti: {s['images']} görüntü, {s['objects']} onaylı nesne, {s['samples']} numune"
               f"<br><span style='color:#888'>{self.dataset_dir}</span>")
        if s["images_without_sample"]:
            txt += f"<br>⚠ {s['images_without_sample']} görüntüde numune bilgisi yok (sızıntı riski)."
        self.dataset_label.setText(txt)

    def set_frame_available(self, ok: bool) -> None:
        self.label_button.setEnabled(ok)

    def label_frame(self, frame: np.ndarray, accept: list[bool] | None = None, sample_code: str | None = None,
                    session: str | None = None, sample_text: str = "", interactive: bool = True,
                    manual_boxes: list | None = None):
        """Kareyi etiketleyip veri setine yazar. ``interactive=False`` testler/otomasyon içindir."""
        from ai.training import propose_labels, save_labeled_sample

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        props = propose_labels(gray, self.model, self.threshold_spin.value())
        if interactive:
            dlg = LabelDialog(frame, props, sample_text or "— (numune seçilmedi)", self)
            if dlg.exec_() != QDialog.Accepted:
                return None
            accept = dlg.checked()
            manual_boxes = list(dlg.manual)
        accept = accept if accept is not None else [p["accept"] for p in props]
        acc = [p["bbox_xywh"] for p, a in zip(props, accept) if a] + [list(b) for b in (manual_boxes or [])]
        rej = [p["bbox_xywh"] for p, a in zip(props, accept) if not a]
        stem = (f"{sample_code}_" if sample_code else "") + _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)
        out = save_labeled_sample(self.dataset_dir, frame, acc, rej, stem, sample_code, session)
        self.log.emit(f"Veri setine eklendi: {out[0].name} ({len(acc)} nesne, {len(rej)} yanıltıcı)")
        self.update_dataset_label()
        return out

    def on_label(self) -> None:
        if self.frame_provider is None:
            return
        frame, text, code, session = self.frame_provider()
        if frame is None:
            QMessageBox.information(self, "Kare yok", "Önce bir kare yakalayın.")
            return
        self.label_frame(frame, sample_code=code, session=session, sample_text=text)

    # -------------------------------------------------------------- eğitim
    @property
    def training(self) -> bool:
        return self._thread is not None

    def start_training(self) -> None:
        if self._thread is not None:
            return
        self.train_button.setEnabled(False)
        self.train_log.clear()
        self.train_log.appendPlainText("Eğitim başladı (arka planda; kamera çalışmaya devam eder)…")
        self._thread = QThread(self)
        self._worker = _TrainWorker(self.user_model_path, self.dataset_dir, self.scene_eval)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.train_log.appendPlainText)
        self._worker.finished.connect(self._on_trained)
        self._thread.start()

    def _on_trained(self, report, error: str) -> None:
        self._thread.quit()
        self._thread.wait(5000)
        self._thread = None
        self._worker = None
        self.train_button.setEnabled(True)
        if error:
            self.train_log.appendPlainText("Hata: " + error)
            self.log.emit("AI eğitimi başarısız: " + error)
            return
        self.train_log.appendPlainText("Bitti. Yeni model etkin.")
        self.log.emit("AI modeli eğitildi: " + str(self.user_model_path))
        self.reload_model()

    # -------------------------------------------------- dedektör eğitimi
    def detector_model_path(self) -> Path:
        from ai.learned_detector import DEFAULT_MODEL_PATH

        return DEFAULT_MODEL_PATH

    def start_detector_training(self, steps: int = 600) -> bool:
        if self._det_thread is not None:
            return False
        try:
            import torch  # noqa: F401
        except ImportError:
            msg = ("Dedektör eğitimi için PyTorch gerekir. Komut isteminde proje klasöründe çalıştırın:\n"
                   "pip install -r requirements-ml.txt\nUygulama ve hazır dedektör torch olmadan çalışır.")
            self.det_log.appendPlainText(msg)
            QMessageBox.information(self, "PyTorch kurulu değil", msg)
            return False
        from ai.round_detector_net import load_user_dataset

        n = len(load_user_dataset(self.dataset_dir))
        if n < MIN_DETECTOR_FRAMES:
            msg = (f"Etiketli gerçek kare sayısı {n}; en az {MIN_DETECTOR_FRAMES} gerekir.\n"
                   "Kamerada kabloyu gösterin, 'Görüntü Yakala' ile yakalayın ve 'Yakalanan kareyi etiketle…' ile "
                   "kablonun kutusunu işaretleyin. Farklı kablo, ışık ve konumlardan 20–30 kare idealdir.")
            self.det_log.appendPlainText(msg)
            QMessageBox.information(self, "Etiketli kare yetersiz", msg)
            return False
        self.det_train_button.setEnabled(False)
        self.det_log.clear()
        self.det_log.appendPlainText(f"Dedektör eğitimi başladı ({steps} adım, arka planda)…")
        self._det_thread = QThread(self)
        self._det_worker = _DetTrainWorker(self.detector_model_path(), self.dataset_dir, steps)
        self._det_worker.moveToThread(self._det_thread)
        self._det_thread.started.connect(self._det_worker.run)
        self._det_worker.progress.connect(self.det_log.appendPlainText)
        self._det_worker.finished.connect(self._on_detector_trained)
        self._det_thread.start()
        return True

    def _on_detector_trained(self, meta, error: str) -> None:
        self._det_thread.quit()
        self._det_thread.wait(5000)
        self._det_thread = None
        self._det_worker = None
        self.det_train_button.setEnabled(True)
        if error:
            self.det_log.appendPlainText("Hata: " + error)
            self.log.emit("Dedektör eğitimi başarısız: " + error)
            return
        self.det_log.appendPlainText("Bitti. Yeni dedektör etkin.")
        self.log.emit("Dedektör eğitildi: " + str(self.detector_model_path()))
        self.detector_changed.emit()

    def on_detector_revert(self) -> None:
        p = self.detector_model_path()
        if not p.exists():
            self.det_log.appendPlainText("Kullanıcı dedektörü yok; yerleşik (sentetik) dedektör zaten etkin.")
            return
        stamp = f"{_dt.datetime.now():%Y%m%d_%H%M%S}"
        for suf in (".onnx", ".json", ".pt"):
            q = p.with_suffix(suf)
            if q.exists():
                q.rename(q.with_name(f"{p.stem}_yedek_{stamp}{suf}"))
        self.log.emit(f"Kullanıcı dedektörü kaldırıldı (yedek: {p.stem}_yedek_{stamp}); yerleşik dedektör etkin.")
        self.detector_changed.emit()

    def shutdown(self) -> None:
        if self._det_worker is not None:
            self._det_worker.stop = True
        if self._det_thread is not None:
            self._det_thread.quit()
            self._det_thread.wait(10000)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)


__all__ = ["AIPanel", "LabelDialog", "report_html", "BUILTIN_MODEL"]
