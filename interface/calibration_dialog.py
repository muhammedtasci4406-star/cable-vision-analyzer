"""Kalibrasyon sihirbazı: 1) mercek (satranç tahtası / ChArUco), 2) pim regresyonu (ölçek),
3) düzlem (ChArUco homografi, X/Y ölçek), 4) kayıtlar.

Hesaplar ``TaskRunner`` ile arka planda yapılır. Etkinleştirilen kayıt ``record_activated`` sinyaliyle ana
pencereye gider; ana pencere kamera uyumunu (``check_match``) denetler.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from calibration.charuco import DICTIONARIES, BoardSpec, calibrate_charuco, write_board_pdf
from calibration.intrinsics import IntrinsicCalibration, calibrate
from calibration.plane import PlaneCalibration, PlaneCalibrationError, calibrate_plane_from_image
from calibration.record import CalibrationRecord, list_records
from calibration.scale import ScaleFitError, fit_pin_regression
from core.errors import ImageSaveError
from core.image_io import save_png
from dataset_tools.manifest import IMAGE_EXTS, read_image
from interface.task_runner import TaskRunner

VIEW_ITEMS = (("Yan görünüş (dış çap)", "SIDE"), ("Uç kesit (yuvarlak)", "ROUND"))


def _intrinsics_job(folder: str, pattern: tuple[int, int], square: float, model: str,
                    charuco: dict | None = None) -> dict[str, Any]:
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    imgs = [im for im in (read_image(p) for p in files) if im is not None]
    if charuco is not None:
        calib, failed = calibrate_charuco(imgs, BoardSpec.from_dict(charuco), model=model)
    else:
        calib, failed = calibrate(imgs, pattern, square, model=model)
    return {"calib": calib, "failed": [files[i].name for i in failed], "n_files": len(files)}


class CalibrationDialog(QDialog):
    record_activated = pyqtSignal(object)          # CalibrationRecord
    record_cleared = pyqtSignal()
    log = pyqtSignal(str)
    # Pim ölçümü için canlı görüntüye mercek düzeltmesi önizlemesi: (IntrinsicCalibration | None, kaynak adı)
    undistort_preview = pyqtSignal(object, str)

    def __init__(self, cal_dir: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kalibrasyon")
        self.resize(720, 620)
        self.cal_dir = Path(cal_dir)
        self.cal_dir.mkdir(parents=True, exist_ok=True)
        self.frame_provider: Callable[[], Any] = lambda: None       # son canlı kare (BGR)
        self.result_provider: Callable[[], Any] = lambda: None      # son LiveDiameterResult
        self.camera_provider: Callable[[], dict | None] = lambda: None
        self.undistort_provider: Callable[[], str | None] = lambda: None   # canlı akışta etkin düzeltmenin kaynağı
        self.active_id: str | None = None
        self._calib: IntrinsicCalibration | None = None
        self._plane: PlaneCalibration | None = None
        self._runner = TaskRunner(self)
        self._runner.finished.connect(self._on_intrinsics_done)

        tabs = QTabWidget()
        tabs.addTab(self._build_intrinsics(), "1. Mercek (satranç / ChArUco)")
        tabs.addTab(self._build_pins(), "2. Ölçek (pimler)")
        tabs.addTab(self._build_plane(), "3. Düzlem (ChArUco)")
        tabs.addTab(self._build_records(), "4. Kayıtlar")
        self.tabs = tabs
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        self.reload_records()

    # ------------------------------------------------------------ 1. mercek
    def _build_intrinsics(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.board_dir = QLineEdit(str(self.cal_dir / "tahta"))
        b = QPushButton("Klasör…")
        b.clicked.connect(lambda: self._pick_dir(self.board_dir))
        row = QHBoxLayout()
        row.addWidget(self.board_dir, 1)
        row.addWidget(b)
        f.addRow("Tahta görüntüleri:", row)
        self.target = QComboBox()
        self.target.addItem("Satranç tahtası", "SATRANC")
        self.target.addItem("ChArUco (kısmi görünüşte de çalışır — önerilir)", "CHARUCO")
        self.target.currentIndexChanged.connect(self._on_target_changed)
        f.addRow("Hedef:", self.target)
        self.cols = QSpinBox()
        self.cols.setRange(3, 30)
        self.cols.setValue(9)
        self.rows = QSpinBox()
        self.rows.setRange(3, 30)
        self.rows.setValue(6)
        pr = QHBoxLayout()
        pr.addWidget(self.cols)
        pr.addWidget(QLabel("×"))
        pr.addWidget(self.rows)
        pr.addStretch(1)
        self.pattern_label = QLabel("İç köşe sayısı (sütun × satır):")
        f.addRow(self.pattern_label, pr)
        self.square = QDoubleSpinBox()
        self.square.setRange(1.0, 100.0)
        self.square.setDecimals(3)
        self.square.setValue(10.0)
        self.square.setSuffix(" mm")
        f.addRow("Kare kenarı (kumpasla ölçün):", self.square)
        self.marker = QDoubleSpinBox()
        self.marker.setRange(0.5, 99.0)
        self.marker.setDecimals(3)
        self.marker.setValue(7.5)
        self.marker.setSuffix(" mm")
        self.dictionary = QComboBox()
        for d in DICTIONARIES:
            self.dictionary.addItem(d, d)
        self.dictionary.setCurrentText("DICT_5X5_100")
        mr = QHBoxLayout()
        mr.addWidget(self.marker)
        mr.addWidget(self.dictionary)
        self.pdf_btn = QPushButton("Tahta PDF'i oluştur…")
        self.pdf_btn.clicked.connect(self.export_board_pdf)
        mr.addWidget(self.pdf_btn)
        self.marker_label = QLabel("ChArUco işaretçi kenarı / sözlük:")
        f.addRow(self.marker_label, mr)
        self.model = QComboBox()
        self.model.addItem("Tam model (k1 k2 p1 p2 k3)", "k1k2p1p2k3")
        self.model.addItem("Basit model (k1 k2) — az görüntüde", "k1k2")
        f.addRow("Bozulma modeli:", self.model)
        self.add_frame_btn = QPushButton("Canlı kareyi tahta klasörüne ekle")
        self.add_frame_btn.clicked.connect(self.add_live_board_frame)
        self.board_count = QLabel("")
        f.addRow(self.add_frame_btn, self.board_count)
        self.calc_btn = QPushButton("Hesapla")
        self.calc_btn.clicked.connect(self.run_intrinsics)
        self.save_ic_btn = QPushButton("Mercek kalibrasyonunu kaydet")
        self.save_ic_btn.setEnabled(False)
        self.save_ic_btn.clicked.connect(self.save_intrinsics)
        br = QHBoxLayout()
        br.addWidget(self.calc_btn)
        br.addWidget(self.save_ic_btn)
        f.addRow(br)
        self.ic_out = QPlainTextEdit()
        self.ic_out.setReadOnly(True)
        self.ic_out.setPlainText("Tahtayı 15–20 farklı açı ve konumda gösterin; görüntünün köşeleri de kapsanmalı. "
                                 "Otomatik odak kapalı olmalı.")
        f.addRow(self.ic_out)
        self._update_board_count()
        self._on_target_changed()
        return w

    def _on_target_changed(self, _i: int = 0) -> None:
        ch = self.target.currentData() == "CHARUCO"
        self.pattern_label.setText("Kare sayısı (sütun × satır):" if ch else "İç köşe sayısı (sütun × satır):")
        for wdg in (self.marker, self.dictionary, self.pdf_btn, self.marker_label):
            wdg.setEnabled(ch)

    def board_spec(self) -> BoardSpec:
        """Formdaki ChArUco tahta tanımı (sütun/satır = kare sayısı)."""
        return BoardSpec(self.cols.value(), self.rows.value(), self.square.value(), self.marker.value(),
                         self.dictionary.currentData())

    def export_board_pdf(self, path: str | Path | None = None) -> Path | None:
        try:
            spec = self.board_spec()
        except ValueError as exc:
            self.ic_out.setPlainText(f"Tahta tanımı geçersiz: {exc}")
            return None
        if path is None:
            name, _ = QFileDialog.getSaveFileName(self, "ChArUco tahtası", str(self.cal_dir / "charuco_tahta.pdf"),
                                                  "PDF (*.pdf)")
            if not name:
                return None
            path = name
        try:
            out = write_board_pdf(spec, path)
        except (OSError, ValueError) as exc:
            self.ic_out.setPlainText(f"PDF oluşturulamadı: {exc}")
            return None
        self.ic_out.setPlainText(f"Tahta PDF'i: {out}\n%100 / gerçek boyutta yazdırın, 100 mm kontrol çizgisini ve "
                                 "bir kare kenarını kumpasla ölçün; ölçtüğünüz kare kenarını yukarıya girin.")
        self.log.emit(f"ChArUco tahta PDF'i oluşturuldu: {out}")
        return out

    def _pick_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Klasör seç", edit.text())
        if d:
            edit.setText(d)
            self._update_board_count()

    def _update_board_count(self) -> None:
        p = Path(self.board_dir.text())
        n = len([x for x in p.iterdir() if x.suffix.lower() in IMAGE_EXTS]) if p.is_dir() else 0
        self.board_count.setText(f"{n} görüntü")

    def add_live_board_frame(self) -> Path | None:
        if self.undistort_provider():
            self.ic_out.setPlainText("Canlı görüntüde mercek düzeltmesi açık. Satranç tahtası kareleri HAM görüntüden "
                                     "alınmalı: önce kalibrasyonu devre dışı bırakın / önizlemeyi kapatın.")
            return None
        frame = self.frame_provider()
        if frame is None:
            self.ic_out.setPlainText("Canlı kare yok: kamerayı açın.")
            return None
        d = Path(self.board_dir.text())
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"tahta_{datetime.now():%Y%m%d-%H%M%S-%f}.png"
        try:
            save_png(p, frame)           # Unicode (Türkçe) klasör adlarında da güvenli
        except ImageSaveError as exc:
            self.ic_out.setPlainText(f"Kare kaydedilemedi: {exc.message_tr}")
            return None
        self._update_board_count()
        return p

    def run_intrinsics(self) -> bool:
        if not Path(self.board_dir.text()).is_dir():
            self.ic_out.setPlainText("Klasör yok.")
            return False
        self.calc_btn.setEnabled(False)
        self.ic_out.setPlainText("Hesaplanıyor…")
        charuco = None
        if self.target.currentData() == "CHARUCO":
            try:
                charuco = self.board_spec().as_dict()
            except ValueError as exc:
                self.calc_btn.setEnabled(True)
                self.ic_out.setPlainText(f"Tahta tanımı geçersiz: {exc}")
                return False
        return self._runner.start(_intrinsics_job, self.board_dir.text(), (self.cols.value(), self.rows.value()),
                                  self.square.value(), self.model.currentData(), charuco)

    def _on_intrinsics_done(self, res: dict | None, err: str) -> None:
        self.calc_btn.setEnabled(True)
        if err or res is None:
            self._calib = None
            self.save_ic_btn.setEnabled(False)
            self.ic_out.setPlainText(f"Kalibrasyon yapılamadı: {err}")
            return
        c: IntrinsicCalibration = res["calib"]
        self._calib = c
        self.save_ic_btn.setEnabled(c.quality != "RED")
        lines = [f"Hedef: {'ChArUco' if c.target == 'CHARUCO' else 'satranç tahtası'}",
                 f"Kalite: {c.quality}  (RMS {c.rms_px:.3f} px, kapsama %{c.coverage * 100:.0f}, "
                 f"{c.n_views}/{res['n_files']} görüntü kullanıldı)",
                 f"fx = {c.K[0, 0]:.1f} px, fy = {c.K[1, 1]:.1f} px, merkez = ({c.K[0, 2]:.1f}, {c.K[1, 2]:.1f})",
                 "Bozulma: " + ", ".join(f"{v:+.4f}" for v in c.dist_coeffs)]
        lines += [f"Uyarı: {w}" for w in c.warnings]
        if res["failed"]:
            lines.append("Tahta bulunamayanlar: " + ", ".join(res["failed"][:10]))
        if c.quality == "RED":
            lines.append("RED: kaydedilemez, görüntüleri yeniden çekin.")
        self.ic_out.setPlainText("\n".join(lines))

    def save_intrinsics(self) -> Path | None:
        if self._calib is None:
            return None
        p = self.cal_dir / f"ic_{datetime.now():%Y%m%d-%H%M%S}.json"
        p.write_text(json.dumps(self._calib.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.log.emit(f"Mercek kalibrasyonu kaydedildi: {p.name} (RMS {self._calib.rms_px:.3f} px)")
        self._fill_intrinsics_combo(select=p.name)
        self.ic_out.appendPlainText(f"\nKaydedildi: {p}")
        return p

    # ------------------------------------------------------------ 2. pimler
    def _build_pins(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.view = QComboBox()
        for label, val in VIEW_ITEMS:
            self.view.addItem(label, val)
        f.addRow("Görünüş:", self.view)
        self.ref_mm = QDoubleSpinBox()
        self.ref_mm.setRange(0.1, 200.0)
        self.ref_mm.setDecimals(3)
        self.ref_mm.setValue(3.0)
        self.ref_mm.setSuffix(" mm")
        self.u_ref = QDoubleSpinBox()
        self.u_ref.setRange(0.0, 1.0)
        self.u_ref.setDecimals(4)
        self.u_ref.setValue(0.002)
        self.u_ref.setSuffix(" mm")
        f.addRow("Pimin sertifikalı çapı:", self.ref_mm)
        f.addRow("Sertifika std. belirsizliği:", self.u_ref)
        self.add_pin_btn = QPushButton("Canlı ölçümden ekle")
        self.add_pin_btn.clicked.connect(self.add_pin_from_live)
        f.addRow(self.add_pin_btn)
        v.addLayout(f)
        self.pin_table = QTableWidget(0, 4)
        self.pin_table.setHorizontalHeaderLabels(["Referans (mm)", "Ölçülen (px)", "u_ref (mm)", "Mercek düzeltmesi"])
        self.pin_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        v.addWidget(self.pin_table, 1)
        rb = QHBoxLayout()
        rm = QPushButton("Seçili satırı sil")
        rm.clicked.connect(lambda: self.pin_table.removeRow(self.pin_table.currentRow()))
        rb.addWidget(rm)
        rb.addStretch(1)
        v.addLayout(rb)
        f2 = QFormLayout()
        self.distance = QDoubleSpinBox()
        self.distance.setRange(0.0, 2000.0)
        self.distance.setSpecialValueText("bilinmiyor")
        self.distance.setSuffix(" mm")
        f2.addRow("Kamera ↔ ölçüm düzlemi:", self.distance)
        self.operator = QLineEdit()
        f2.addRow("Operatör:", self.operator)
        self.instrument = QLineEdit()
        self.instrument.setPlaceholderText("ör. kalibre pim seti, sertifika no …")
        f2.addRow("Referans alet:", self.instrument)
        self.ic_combo = QComboBox()
        self.ic_combo.currentIndexChanged.connect(self._on_ic_changed)
        f2.addRow("Mercek kalibrasyonu:", self.ic_combo)
        v.addLayout(f2)
        bb = QHBoxLayout()
        self.fit_btn = QPushButton("Hesapla")
        self.fit_btn.clicked.connect(self.fit_pins)
        self.save_rec_btn = QPushButton("Kaydet ve etkinleştir")
        self.save_rec_btn.clicked.connect(self.save_and_activate)
        bb.addWidget(self.fit_btn)
        bb.addWidget(self.save_rec_btn)
        v.addLayout(bb)
        self.pin_out = QPlainTextEdit()
        self.pin_out.setReadOnly(True)
        self.pin_out.setMaximumHeight(150)
        self.pin_out.setPlainText("En az 3 farklı çaplı pim (önerilen 5+), ölçüm aralığını kapsayacak şekilde, kablonun "
                                  "konacağı yerde ve AYNI kamera ayarlarıyla ölçülür. Mercek kalibrasyonu seçilirse "
                                  "pimler düzeltilmiş görüntüde ölçülmüş olmalıdır.")
        v.addWidget(self.pin_out)
        self._fill_intrinsics_combo()
        return w

    def _fill_intrinsics_combo(self, select: str | None = None) -> None:
        self.ic_combo.clear()
        self.ic_combo.addItem("Yok (bozulma düzeltmesi yapılmaz)", None)
        for p in sorted(self.cal_dir.glob("ic_*.json"), reverse=True):
            self.ic_combo.addItem(p.name, str(p))
        if select:
            i = self.ic_combo.findText(select)
            if i >= 0:
                self.ic_combo.setCurrentIndex(i)

    def _ic_tag(self) -> str:
        """Seçili mercek kalibrasyonunun adı ("" = düzeltme yok)."""
        d = self.ic_combo.currentData()
        return Path(d).name if d else ""

    def _on_ic_changed(self, _i: int = 0) -> None:
        d = self.ic_combo.currentData()
        calib = None
        if d:
            try:
                calib = IntrinsicCalibration.from_dict(json.loads(Path(d).read_text("utf-8")))
            except (OSError, ValueError, KeyError) as exc:
                self.pin_out.setPlainText(f"Mercek kalibrasyonu okunamadı: {exc}")
        self.undistort_preview.emit(calib, self._ic_tag() if calib is not None else "")

    def add_pin(self, ref_mm: float, px: float, u_ref: float, tag: str = "") -> None:
        """``tag``: pim ölçülürken canlı görüntüde etkin olan mercek düzeltmesi ("" = ham görüntü)."""
        r = self.pin_table.rowCount()
        self.pin_table.insertRow(r)
        for c, val in enumerate((f"{ref_mm:.4f}", f"{px:.4f}", f"{u_ref:.4f}", tag or "yok (ham)")):
            it = QTableWidgetItem(val)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            if c == 3:
                it.setData(Qt.UserRole, tag)
            self.pin_table.setItem(r, c, it)

    def add_pin_from_live(self) -> bool:
        res = self.result_provider()
        view = self.view.currentData()
        if res is None or res.diameter_px.value is None or res.kind is None:
            self.pin_out.setPlainText("Canlı ölçüm yok: canlı çap analizini açın ve pimi çerçeveye yerleştirin.")
            return False
        if res.kind.value != view:
            self.pin_out.setPlainText(f"Canlı ölçüm {res.kind.label_tr} görünüşünde; seçili görünüş farklı.")
            return False
        self.add_pin(self.ref_mm.value(), float(res.diameter_px.value), self.u_ref.value(),
                     self.undistort_provider() or "")
        self.pin_out.setPlainText(f"Eklendi: {self.ref_mm.value():.3f} mm = {res.diameter_px.value:.2f} px")
        return True

    def _pins(self) -> tuple[list[float], list[float], list[float]]:
        ref, px, u = [], [], []
        for r in range(self.pin_table.rowCount()):
            ref.append(float(self.pin_table.item(r, 0).text()))
            px.append(float(self.pin_table.item(r, 1).text()))
            u.append(float(self.pin_table.item(r, 2).text()))
        return ref, px, u

    def fit_pins(self):
        ref, px, u = self._pins()
        try:
            reg = fit_pin_regression(ref, px, u)
        except ScaleFitError as exc:
            self.pin_out.setPlainText(f"Hesaplanamadı: {exc}")
            return None
        lines = [f"a = {reg.a * 1000:.3f} µm/px, b = {reg.b:+.4f} mm, artık std = {reg.residual_std_mm * 1000:.1f} µm, "
                 f"n = {reg.n}",
                 "Artıklar (mm): " + ", ".join(f"{x:+.4f}" for x in reg.residuals_mm)]
        lines += [f"Uyarı: {w}" for w in reg.warnings]
        self.pin_out.setPlainText("\n".join(lines))
        return reg

    def save_and_activate(self) -> CalibrationRecord | None:
        reg = self.fit_pins()
        if reg is None:
            return None
        cam = self.camera_provider()
        if not cam:
            self.pin_out.appendPlainText("\nKamera bilgisi yok: kamerayı açın (kayıt kamera ayarlarıyla saklanır).")
            return None
        intr = None
        if self.ic_combo.currentData():
            intr = IntrinsicCalibration.from_dict(json.loads(Path(self.ic_combo.currentData()).read_text("utf-8")))
            if tuple(intr.image_size) != (cam.get("width"), cam.get("height")):
                self.pin_out.appendPlainText(f"\nMercek kalibrasyonu {intr.image_size[0]}×{intr.image_size[1]} için; "
                                             f"kamera {cam.get('width')}×{cam.get('height')}. Kaydedilmedi.")
                return None
        need = self._ic_tag()
        tags = {self.pin_table.item(r, 3).data(Qt.UserRole) or "" for r in range(self.pin_table.rowCount())}
        if tags != {need}:
            self.pin_out.appendPlainText(
                "\nPimler seçili mercek düzeltmesiyle ölçülmemiş (pimlerde: "
                + ", ".join(sorted(t or "ham" for t in tags)) + f"; seçili: {need or 'ham'}). Pimleri aynı "
                "düzeltme durumunda yeniden ölçün. Kaydedilmedi.")
            return None
        view = self.view.currentData()
        plane = None
        if self._plane is not None and self.plane_view.currentData() == view:
            if (self._plane.intrinsics is None) != (intr is None) or (
                    intr is not None and self._plane.intrinsics.as_dict() != intr.as_dict()):
                self.pin_out.appendPlainText("\nNot: düzlem kalibrasyonu başka mercek kalibrasyonuyla yapılmış; "
                                             "kayda eklenmedi.")
            else:
                plane = self._plane
        rec = CalibrationRecord(CalibrationRecord.new_id(view), view, cam, reg, intr,
                                self.distance.value() or None, self.operator.text(), self.instrument.text(),
                                plane=plane)
        p = rec.save(self.cal_dir)
        self.log.emit(f"Kalibrasyon kaydedildi: {p.name}")
        self.reload_records()
        self.record_activated.emit(rec)            # ana pencere uyumu denetleyip set_active() çağırır
        return rec

    # ------------------------------------------------------------ 3. düzlem
    def _build_plane(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        info = QLabel("ChArUco tahtasını kablonun ölçüleceği düzleme koyun. Yan görünüşte tahta, kablo EKSENİ "
                      "yüksekliğinde olmalı (altına kablo yarıçapı kadar altlık). Tahta tanımı 1. sekmedeki "
                      "ChArUco alanlarından alınır; mercek kalibrasyonu 2. sekmede seçilendir.")
        info.setWordWrap(True)
        v.addWidget(info)
        f = QFormLayout()
        self.plane_view = QComboBox()
        for label, val in VIEW_ITEMS:
            self.plane_view.addItem(label, val)
        f.addRow("Görünüş:", self.plane_view)
        v.addLayout(f)
        hb = QHBoxLayout()
        self.plane_live_btn = QPushButton("Canlı kareden hesapla")
        self.plane_live_btn.clicked.connect(self.compute_plane_from_live)
        self.plane_file_btn = QPushButton("Görüntü dosyasından…")
        self.plane_file_btn.clicked.connect(lambda: self.compute_plane_from_file())
        hb.addWidget(self.plane_live_btn)
        hb.addWidget(self.plane_file_btn)
        v.addLayout(hb)
        self.plane_out = QPlainTextEdit()
        self.plane_out.setReadOnly(True)
        v.addWidget(self.plane_out, 1)
        hb2 = QHBoxLayout()
        self.plane_save_btn = QPushButton("Yalnız düzlemle kaydet ve etkinleştir")
        self.plane_save_btn.setEnabled(False)
        self.plane_save_btn.clicked.connect(self.save_plane_only)
        hb2.addWidget(self.plane_save_btn)
        v.addLayout(hb2)
        note = QLabel("Pim regresyonu da yapılacaksa 2. sekmede \"Kaydet ve etkinleştir\" düzlemi de kayda ekler "
                      "(çap pim regresyonuyla, iki nokta / X–Y ölçek düzlemle ölçülür).")
        note.setWordWrap(True)
        v.addWidget(note)
        return w

    def _selected_intrinsics(self) -> IntrinsicCalibration | None:
        d = self.ic_combo.currentData()
        if not d:
            return None
        return IntrinsicCalibration.from_dict(json.loads(Path(d).read_text("utf-8")))

    def compute_plane(self, image, source: str, undistorted: bool | None = None) -> PlaneCalibration | None:
        """``undistorted``: kare mercek düzeltmeli mi? Verilmezse canlı akıştaki düzeltme durumundan çıkarılır."""
        try:
            spec = self.board_spec()
            intr = self._selected_intrinsics()
        except (ValueError, OSError, KeyError) as exc:
            self.plane_out.setPlainText(f"Tahta tanımı / mercek kalibrasyonu okunamadı: {exc}")
            return None
        if undistorted is None:
            active = self.undistort_provider() or ""
            if intr is not None and active and active != self._ic_tag():
                self.plane_out.setPlainText(f"Canlı görüntüde başka bir mercek düzeltmesi açık ({active}); seçili "
                                            f"{self._ic_tag()}. Aynı düzeltmeyi seçin.")
                return None
            if intr is None and active:
                self.plane_out.setPlainText("Canlı görüntü mercek düzeltmeli ama 2. sekmede mercek kalibrasyonu "
                                            "seçili değil. Seçin veya düzeltmeyi kapatın.")
                return None
            undistorted = bool(active)
        try:
            pc = calibrate_plane_from_image(image, spec, intr, points_undistorted=undistorted)
        except (PlaneCalibrationError, ValueError) as exc:
            self._plane = None
            self.plane_save_btn.setEnabled(False)
            self.plane_out.setPlainText(f"Düzlem kalibrasyonu yapılamadı: {exc}")
            return None
        self._plane = pc
        self.plane_save_btn.setEnabled(pc.quality != "RED")
        lines = [f"Kaynak: {source}",
                 f"Kalite: {pc.quality}  (artık {pc.rms_px:.3f} px = {pc.rms_mm * 1000:.1f} µm RMS, en büyük "
                 f"{pc.max_mm * 1000:.1f} µm, {pc.n_points} köşe, kapsama %{pc.coverage * 100:.0f})",
                 f"Ölçek (görüntü merkezi): X {pc.sx_mm_per_px * 1000:.3f} µm/px, Y {pc.sy_mm_per_px * 1000:.3f} µm/px "
                 f"(fark %{pc.anisotropy * 100:+.2f}); eksenler arası açı {pc.axis_angle_deg:.2f}°",
                 f"Eğiklik: {'iç kalibrasyon yok — hesaplanamadı' if pc.tilt_deg is None else f'{pc.tilt_deg:.2f}°'}"]
        lines += [f"Uyarı: {x}" for x in pc.warnings]
        if pc.quality == "RED":
            lines.append("RED: kaydedilemez.")
        self.plane_out.setPlainText("\n".join(lines))
        return pc

    def compute_plane_from_live(self) -> PlaneCalibration | None:
        frame = self.frame_provider()
        if frame is None:
            self.plane_out.setPlainText("Canlı kare yok: kamerayı açın.")
            return None
        return self.compute_plane(frame, "canlı kare")

    def compute_plane_from_file(self, path: str | Path | None = None,
                                undistorted: bool = False) -> PlaneCalibration | None:
        if path is None:
            name, _ = QFileDialog.getOpenFileName(self, "Tahta görüntüsü", str(self.cal_dir),
                                                  "Görüntü (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
            if not name:
                return None
            path = name
        img = read_image(Path(path))
        if img is None:
            self.plane_out.setPlainText(f"Görüntü okunamadı: {path}")
            return None
        return self.compute_plane(img, Path(path).name, undistorted)

    def save_plane_only(self) -> CalibrationRecord | None:
        if self._plane is None:
            return None
        cam = self.camera_provider()
        if not cam:
            self.plane_out.appendPlainText("\nKamera bilgisi yok: kamerayı açın (kayıt kamera ayarlarıyla saklanır).")
            return None
        if tuple(self._plane.image_size) != (cam.get("width"), cam.get("height")):
            self.plane_out.appendPlainText(f"\nDüzlem {self._plane.image_size[0]}×{self._plane.image_size[1]} "
                                           f"görüntüden; kamera {cam.get('width')}×{cam.get('height')}. Kaydedilmedi.")
            return None
        view = self.plane_view.currentData()
        rec = CalibrationRecord(CalibrationRecord.new_id(view), view, cam, None, self._plane.intrinsics,
                                self.distance.value() or None, self.operator.text(), self.instrument.text(),
                                plane=self._plane)
        p = rec.save(self.cal_dir)
        self.log.emit(f"Düzlem kalibrasyonu kaydedildi: {p.name}")
        self.reload_records()
        self.record_activated.emit(rec)
        return rec

    # ------------------------------------------------------------ 4. kayıtlar
    def _build_records(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.rec_list = QListWidget()
        v.addWidget(self.rec_list, 1)
        self.rec_info = QPlainTextEdit()
        self.rec_info.setReadOnly(True)
        self.rec_info.setMaximumHeight(140)
        v.addWidget(self.rec_info)
        self.rec_list.currentItemChanged.connect(self._show_record)
        hb = QHBoxLayout()
        act = QPushButton("Etkinleştir")
        act.clicked.connect(self.activate_selected)
        clr = QPushButton("Kalibrasyonu devre dışı bırak")
        clr.clicked.connect(self._clear)
        hb.addWidget(act)
        hb.addWidget(clr)
        v.addLayout(hb)
        return w

    def reload_records(self) -> None:
        self.rec_list.clear()
        for r in list_records(self.cal_dir):
            mark = "● " if r.calibration_id == self.active_id else ""
            it = QListWidgetItem(f"{mark}{r.calibration_id}  —  {r.view}, "
                                 f"{r.camera.get('width')}×{r.camera.get('height')}, "
                                 + (f"{r.regression.n} pim ölçümü" if r.regression else "düzlem")
                                 + (", düzlem" if r.regression and r.plane else "")
                                 + (", mercek düzeltmeli" if r.intrinsics else ""))
            it.setData(Qt.UserRole, r)
            self.rec_list.addItem(it)

    def _show_record(self, item, _prev=None) -> None:
        if item is None:
            self.rec_info.setPlainText("")
            return
        r: CalibrationRecord = item.data(Qt.UserRole)
        self.rec_info.setPlainText(
            f"{r.calibration_id} ({r.created})\nGörünüş: {r.view}; kamera: {r.camera}\n"
            f"{r.summary()}\n"
            f"Operatör: {r.operator or '—'}; referans: {r.reference_instrument or '—'}")

    def activate_selected(self) -> CalibrationRecord | None:
        it = self.rec_list.currentItem()
        if it is None:
            return None
        rec = it.data(Qt.UserRole)
        self.record_activated.emit(rec)
        return rec

    def set_active(self, calibration_id: str | None) -> None:
        self.active_id = calibration_id
        self.reload_records()

    def _clear(self) -> None:
        self.record_cleared.emit()

    def shutdown(self) -> None:
        self._runner.wait_idle(15000)
