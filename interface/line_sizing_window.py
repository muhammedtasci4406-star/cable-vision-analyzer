"""Hat hesabı penceresi (v0.26, v0.27 kablo tipi kataloğu ve üretici verisi): ayrı sekmelerde girdi, kesit seçimi,
gerilim düşümü, akım kapasitesi, koruma/kısa devre ve kaynak tabloları. Hesap ``line_sizing`` paketinde (Qt'siz); burada yalnız arayüz var.
Hesap birkaç milisaniye sürdüğü için GUI iş parçacığında çalışır."""

from __future__ import annotations

import logging

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from line_sizing.calc import (
    DEVICE_CB,
    DEVICE_FUSE,
    DEVICE_MCB,
    DEVICE_TR,
    DEVICES,
    SYSTEM_1P,
    SYSTEM_3P,
    SYSTEM_DC,
    TEMP_ESTIMATED,
    TEMP_MAX,
    CheckStatus,
    LineInput,
    LineInputError,
    SizingResult,
    evaluate_section,
    size_line,
    vdrop_profile,
)
from line_sizing.cable_types import cable_types
from line_sizing.manufacturer import ManufacturerDataError, ManufacturerStore, read_file, template_csv
from line_sizing.tables import INSULATION_TR, INSULATIONS, MATERIAL_TR, METHOD_D, METHOD_TR, METHODS, load_tables

log = logging.getLogger(__name__)

STATUS_COLOR = {CheckStatus.PASS: "#2e7d32", CheckStatus.FAIL: "#c62828",
                CheckStatus.NO_DATA: "#8a6d00", CheckStatus.NOT_CHECKED: "#666666"}
CHECK_COLUMNS = ("Akım kapasitesi", "Gerilim düşümü", "Aşırı yük koruması", "Kısa devre ısıl dayanımı",
                 "Hat sonu kısa devrede açma")
CUSTOM_LIMIT = "OZEL"
CONF_COLOR = {"ÜRETİCİ VERİSİ": "#2e7d32", "STANDART TABLO": "#1f5fa8", "VARSAYIMLI": "#8a6d00", "VERİ YOK": "#c62828"}


def _dspin(lo, hi, val, dec=2, suffix="", step=1.0):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(" " + suffix)
    return s


def _opt_float(edit: QLineEdit) -> float | None:
    t = edit.text().strip().replace(",", ".")
    if not t:
        return None
    try:
        return float(t)
    except ValueError as exc:
        raise LineInputError(f"'{edit.placeholderText() or edit.objectName()}' alanı sayı olmalı (girilen: {t}).") from exc


def _scroll(w: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setWidget(w)
    return s


class LineSizingWindow(QMainWindow):
    """Ayrı pencere; ana penceredeki ölçüm akışını etkilemez."""

    calculated = pyqtSignal(object)      # SizingResult

    def __init__(self, parent=None, results_dir=None):
        super().__init__(parent)
        self.setWindowTitle("Hat Hesabı — kablo kesiti seçimi (IEC 60364-5-52, kablo tipi ve üretici verisi)")
        self.resize(1100, 760)
        self.tables = load_tables()
        self.types = cable_types(self.tables)
        if results_dir is None:
            from config import DATA_ROOT

            results_dir = DATA_ROOT / "results"
        self.store = ManufacturerStore(results_dir)
        self.result: SizingResult | None = None
        self.selected = None          # SectionEvaluation
        self.tabs = QTabWidget()
        self.tabs.addTab(_scroll(self._build_input_tab()), "1. Hat Bilgileri")
        self.tabs.addTab(self._build_selection_tab(), "2. Kesit Seçimi")
        self.tabs.addTab(self._build_vdrop_tab(), "3. Gerilim Düşümü")
        self.tabs.addTab(self._build_ampacity_tab(), "4. Akım Kapasitesi")
        self.tabs.addTab(self._build_protection_tab(), "5. Koruma ve Kısa Devre")
        self.tabs.addTab(self._build_sources_tab(), "6. Kaynak Tablolar")
        from interface.installation_panel import InstallationPanel
        self.installation_panel = InstallationPanel()
        self.tabs.addTab(_scroll(self.installation_panel), "7. Tesisat")      # v0.30
        from interface.earthing_panel import EarthingPanel
        self.earthing_panel = EarthingPanel(results_dir, line_window=self)
        self.tabs.addTab(_scroll(self.earthing_panel), "8. Topraklama ve Kabul")   # v0.32
        self.setCentralWidget(self.tabs)
        self._on_type_changed()
        self._on_system_changed()
        self._on_device_changed()
        self._on_limit_preset()

    # ------------------------------------------------------------ 1. girdiler
    def apply_measured(self, mc) -> None:
        """v0.30: kamerayla ölçülen ve katalogdan tahmin edilen kabloyu forma aktarır (line_sizing.transfer)."""
        from line_sizing.transfer import match_cable_type

        self.measured_cable = mc
        tid = match_cable_type(self.types, mc.family)
        if tid is not None:
            self.type_combo.setCurrentIndex(max(self.type_combo.findData(tid), 0))
        if mc.cores:
            self.cores_spin.setValue(mc.cores)
        if mc.material and self.material_combo.isEnabled():
            i = self.material_combo.findData(mc.material)
            if i >= 0:
                self.material_combo.setCurrentIndex(i)
        d = f"{mc.outer_d_mm:.2f} mm".replace(".", ",") if mc.outer_d_mm else "—"
        sec = f"{mc.section_mm2:g} mm²".replace(".", ",") if mc.section_mm2 else "VERİ YOK"
        typ = self.type_combo.currentText() if tid else "eşleşen hat hesabı tipi yok (genel IEC hesabı)"
        self.measured_label.setText(
            f"<b>{mc.title or mc.family or '—'}</b> · ölçülen dış çap {d} · katalogdaki kesit {sec} · tip: {typ}"
            + "".join(f"<br>⚠ {w}" for w in mc.warnings()))
        self.r20_label.setText("")
        self.measured_box.setVisible(True)
        self.installation_panel.set_measured(mc.outer_d_mm, None, mc.family, mc.cores, apply=True)
        self.tabs.setCurrentIndex(0)

    def check_r20(self):
        from line_sizing.transfer import section_from_r20

        mc = self.measured_cable
        try:
            r = float(self.r20_edit.text().replace(",", "."))
            res = section_from_r20(self.tables, self.material_combo.currentData() or "CU", r,
                                   mc.section_mm2 if mc else None)
        except ValueError as exc:
            self.r20_label.setText(f"Geçersiz direnç: {exc}")
            return None
        self.r20_label.setText(res.note)
        return res

    def _build_input_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        # v0.30: ölçümden aktarım bandı (gizli; apply_measured ile görünür)
        self.measured_box = QGroupBox("Kameradan aktarılan kablo")
        mb = QFormLayout(self.measured_box)
        self.measured_label = QLabel()
        self.measured_label.setWordWrap(True)
        self.r20_edit = QLineEdit()
        self.r20_edit.setPlaceholderText("ör. 7,2 (isteğe bağlı, mikroohmmetreyle ölçülen)")
        self.r20_button = QPushButton("Kesiti dirençle denetle (IEC 60228)")
        self.r20_button.clicked.connect(self.check_r20)
        self.r20_label = QLabel()
        self.r20_label.setWordWrap(True)
        mb.addRow(self.measured_label)
        mb.addRow("Ölçülen 20 °C DC direnç (Ω/km):", self.r20_edit)
        mb.addRow("", self.r20_button)
        mb.addRow(self.r20_label)
        self.measured_box.setVisible(False)
        self.measured_cable = None
        v.addWidget(self.measured_box)
        g_line = QGroupBox("Hat ve yük")
        f = QFormLayout(g_line)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("ör. Kompresör besleme hattı")
        self.system_combo = QComboBox()
        self.system_combo.addItem("Tek faz (faz + nötr)", SYSTEM_1P)
        self.system_combo.addItem("Üç faz (dengeli)", SYSTEM_3P)
        self.system_combo.addItem("Doğru akım (DC, ör. güneş paneli dizisi)", SYSTEM_DC)
        self.system_combo.currentIndexChanged.connect(self._on_system_changed)
        self.voltage_spin = _dspin(1, 1500, 230, 0, "V")
        self.voltage_hint = QLabel()
        self.voltage_hint.setProperty("role", "hint")
        self.length_spin = _dspin(0.1, 100000, 50, 1, "m")
        self.current_spin = _dspin(0.1, 10000, 20, 2, "A")
        self.cos_spin = _dspin(0.05, 1.0, 0.9, 2, "", 0.05)
        self.neutral_check = QCheckBox("Nötr iletkeni var (3F+N)")
        self.neutral_check.setChecked(True)
        f.addRow("Hat adı:", self.label_edit)
        f.addRow("Sistem:", self.system_combo)
        f.addRow("Anma gerilimi:", self.voltage_spin)
        f.addRow("", self.voltage_hint)
        f.addRow("Hat uzunluğu:", self.length_spin)
        f.addRow("Yük (tasarım) akımı IB:", self.current_spin)
        f.addRow("cos φ:", self.cos_spin)
        f.addRow("", self.neutral_check)

        g_cable = QGroupBox("Kablo ve döşeme")
        f2 = QFormLayout(g_cable)
        self.type_combo = QComboBox()
        self.type_combo.addItem("Genel (yalnız malzeme + yalıtım; IEC 60364-5-52 tabloları)", None)
        for tid, ct in self.types.items():
            self.type_combo.addItem(ct.label, tid)
        self.type_combo.currentIndexChanged.connect(self._on_type_changed)
        self.type_info = QLabel()
        self.type_info.setWordWrap(True)
        self.type_info.setProperty("role", "hint")
        self.product_combo = QComboBox()
        self.product_combo.currentIndexChanged.connect(self._on_product_changed)
        self.import_button = QPushButton("Üretici verisi içe aktar (CSV/Excel)…")
        self.import_button.clicked.connect(self.on_import_manufacturer)
        self.template_button = QPushButton("Boş şablon kaydet…")
        self.template_button.clicked.connect(self.on_save_template)
        prow = QHBoxLayout()
        prow.addWidget(self.import_button)
        prow.addWidget(self.template_button)
        prow.addStretch(1)
        self.cores_spin = QSpinBox()
        self.cores_spin.setRange(0, 61)
        self.cores_spin.setSpecialValueText("belirtilmedi")
        self.layout_combo = QComboBox()
        self.layout_combo.addItem("Otomatik (tipe ve yönteme göre)", None)
        for k, (lab, x) in self.tables.reactance_layouts().items():
            self.layout_combo.addItem(f"{lab} (X ≈ {x:g} Ω/km)", k)
        self.material_combo = QComboBox()
        for k, t in MATERIAL_TR.items():
            self.material_combo.addItem(t, k)
        self.material_combo.currentIndexChanged.connect(self._on_material_changed)
        self.insulation_combo = QComboBox()
        self.class_combo = QComboBox()
        self.method_combo = QComboBox()
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self.ambient_spin = _dspin(-10, 80, 30, 0, "°C")
        self.ground_spin = _dspin(-10, 80, 20, 0, "°C")
        self.soil_spin = _dspin(0.1, 5, 2.5, 2, "K·m/W", 0.1)
        self.duct_check = QCheckBox("Kanal/boru içinde (D1); işaretsiz: doğrudan gömülü (D2)")
        self.duct_check.setChecked(True)
        self.arr_combo = QComboBox()
        self.clear_combo = QComboBox()
        t = self.tables.raw["k4_ground"]
        for key, lab in zip(t["clearances"], t["clearance_labels_tr"]):
            self.clear_combo.addItem(lab, key)
        self.circuits_spin = QSpinBox()
        self.circuits_spin.setRange(1, 50)
        self.harm_spin = _dspin(0, 100, 0, 0, "%")
        f2.addRow("Kablo tipi:", self.type_combo)
        f2.addRow("", self.type_info)
        f2.addRow("Üretici verisi:", self.product_combo)
        f2.addRow("", prow)
        f2.addRow("Damar sayısı (çok damarlı):", self.cores_spin)
        f2.addRow("Dizilim (reaktans için):", self.layout_combo)
        f2.addRow("İletken:", self.material_combo)
        f2.addRow("Yalıtım:", self.insulation_combo)
        f2.addRow("İletken sınıfı (IEC 60228):", self.class_combo)
        f2.addRow("Döşeme yöntemi:", self.method_combo)
        f2.addRow("Ortam (hava) sıcaklığı:", self.ambient_spin)
        f2.addRow("Toprak sıcaklığı:", self.ground_spin)
        f2.addRow("Toprak ısıl direnci:", self.soil_spin)
        f2.addRow("", self.duct_check)
        f2.addRow("Gruplama dizilimi:", self.arr_combo)
        f2.addRow("Kablolar arası açıklık:", self.clear_combo)
        f2.addRow("Gruptaki devre sayısı:", self.circuits_spin)
        f2.addRow("3. harmonik oranı:", self.harm_spin)
        self._env_rows = {"air": [self.ambient_spin, self.arr_combo],
                          "ground": [self.ground_spin, self.soil_spin, self.duct_check, self.clear_combo]}

        g_vd = QGroupBox("Gerilim düşümü")
        f3 = QFormLayout(g_vd)
        self.limit_combo = QComboBox()
        for k, (lab, val) in self.tables.vdrop_presets_tr().items():
            self.limit_combo.addItem(lab, (k, val))
        for k, (lab, val) in self.tables.vdrop_presets().items():
            self.limit_combo.addItem(f"{lab} — IEC 60364-5-52 G.52.1", (k, val))
        self.limit_combo.addItem("Özel sınır (ör. yönetmelikteki değer)", (CUSTOM_LIMIT, None))
        self.limit_combo.currentIndexChanged.connect(self._on_limit_preset)
        self.limit_spin = _dspin(0.1, 20, 3, 2, "%", 0.5)
        self.upstream_spin = _dspin(0, 19, 0, 2, "%", 0.5)
        self.limit_hint = QLabel()
        self.limit_hint.setWordWrap(True)
        self.limit_hint.setProperty("role", "hint")
        self.reactance_edit = QLineEdit()
        self.reactance_edit.setPlaceholderText("boş = üretici değeri, yoksa dizilime göre tipik değer")
        self.temp_combo = QComboBox()
        self.temp_combo.addItem("İletken en yüksek çalışma sıcaklığında (ihtiyatlı)", TEMP_MAX)
        self.temp_combo.addItem("Yüke göre tahmini iletken sıcaklığı", TEMP_ESTIMATED)
        f3.addRow("Sınır:", self.limit_combo)
        f3.addRow("Sınır değeri:", self.limit_spin)
        f3.addRow("Önceki (panoya kadar) düşüm:", self.upstream_spin)
        f3.addRow("", self.limit_hint)
        f3.addRow("Reaktans X (Ω/km):", self.reactance_edit)
        f3.addRow("Direnç sıcaklığı:", self.temp_combo)

        g_pr = QGroupBox("Koruma ve kısa devre (isteğe bağlı; girilmezse 'KONTROL EDİLMEDİ')")
        f4 = QFormLayout(g_pr)
        self.device_combo = QComboBox()
        for d in DEVICES:
            self.device_combo.addItem(DEVICE_TR[d], d)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("In (A)")
        self.curve_combo = QComboBox()
        self.curve_combo.addItems(["B", "C", "D"])
        self.curve_combo.setCurrentText("C")
        self.im_edit = QLineEdit()
        self.im_edit.setPlaceholderText("Im ayarı (A)")
        self.ia_edit = QLineEdit()
        self.ia_edit.setPlaceholderText("Ia (A), üretici eğrisinden")
        self.ik_edit = QLineEdit()
        self.ik_edit.setPlaceholderText("Ik (kA), hat başında")
        self.t_edit = QLineEdit()
        self.t_edit.setPlaceholderText("t (s), açma süresi")
        self.i2t_edit = QLineEdit()
        self.i2t_edit.setPlaceholderText("I²t (A²s), cihaz föyünden; girilirse Ik·t yerine kullanılır")
        f4.addRow("Koruma cihazı:", self.device_combo)
        f4.addRow("Anma akımı In (A):", self.in_edit)
        f4.addRow("MCB eğrisi:", self.curve_combo)
        f4.addRow("Kesici Im ayarı (A):", self.im_edit)
        f4.addRow("Sigorta Ia (A):", self.ia_edit)
        f4.addRow("Hat başı kısa devre Ik (kA):", self.ik_edit)
        f4.addRow("Açma süresi t (s):", self.t_edit)
        f4.addRow("Geçirilen enerji I²t (A²s):", self.i2t_edit)

        self.calc_button = QPushButton("Hesapla")
        self.calc_button.setDefault(True)
        self.calc_button.clicked.connect(self.calculate)
        self.input_status = QLabel("Girdileri doldurup Hesapla'ya basın.")
        self.input_status.setWordWrap(True)
        for g in (g_line, g_cable, g_vd, g_pr):
            v.addWidget(g)
        row = QHBoxLayout()
        row.addWidget(self.calc_button)
        row.addWidget(self.input_status, 1)
        v.addLayout(row)
        v.addStretch(1)
        return w

    # --------------------------------------------------------- 2. kesit seçimi
    def _build_selection_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.summary_label = QLabel("Henüz hesap yapılmadı.")
        self.summary_label.setWordWrap(True)
        f = self.summary_label.font()
        f.setBold(True)
        self.summary_label.setFont(f)
        self.warn_label = QLabel()
        self.warn_label.setWordWrap(True)
        self.warn_label.setStyleSheet("color:#8a4b00")
        self.conf_label = QLabel()
        self.conf_label.setWordWrap(True)
        self.sens_label = QLabel()
        self.sens_label.setWordWrap(True)
        self.sel_table = QTableWidget(0, 6 + len(CHECK_COLUMNS))
        self.sel_table.setHorizontalHeaderLabels(["Kesit (mm²)", "Karar", "I'z (A)", "ΔU (%)", "Toplam ΔU (%)",
                                                  "Kayıp (W)"] + list(CHECK_COLUMNS))
        self.sel_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.sel_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.sel_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.sel_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.sel_table.itemSelectionChanged.connect(self._on_row_selected)
        self.pdf_button = QPushButton("PDF rapor…")
        self.pdf_button.setEnabled(False)
        self.pdf_button.clicked.connect(self.on_export_pdf)
        self.copy_button = QPushButton("Özeti kopyala")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self._copy_summary)
        v.addWidget(self.summary_label)
        v.addWidget(self.conf_label)
        v.addWidget(self.sens_label)
        v.addWidget(self.warn_label)
        v.addWidget(QLabel("Satıra tıklayınca diğer sekmeler o kesitin ayrıntısını gösterir. Kalın satır önerilen kesittir."))
        v.addWidget(self.sel_table, 1)
        row = QHBoxLayout()
        row.addWidget(self.copy_button)
        row.addWidget(self.pdf_button)
        row.addStretch(1)
        v.addLayout(row)
        return w

    # -------------------------------------------------------- 3. gerilim düşümü
    def _build_vdrop_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.vd_text = QTextBrowser()
        self.vd_text.setMaximumHeight(230)
        v.addWidget(self.vd_text)
        self.vd_plot = None
        try:
            import pyqtgraph as pg

            self.vd_plot = pg.PlotWidget()
            self.vd_plot.setBackground("w")
            self.vd_plot.setLabel("bottom", "Hat başından uzaklık (m)")
            self.vd_plot.setLabel("left", "Toplam gerilim düşümü (%)")
            self.vd_plot.showGrid(x=True, y=True, alpha=0.3)
            v.addWidget(self.vd_plot, 1)
        except Exception as exc:  # pragma: no cover - pyqtgraph eksikse
            log.error("pyqtgraph yüklenemedi: %s", exc)
            v.addWidget(QLabel(f"Grafik için pyqtgraph gerekli ({exc})."))
        return w

    # ------------------------------------------------------- 4. akım kapasitesi
    def _build_ampacity_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.amp_label = QLabel("—")
        self.amp_label.setWordWrap(True)
        self.amp_table = QTableWidget(0, 3)
        self.amp_table.setHorizontalHeaderLabels(["Katsayı", "Değer", "Tablo / açıklama"])
        self.amp_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.amp_table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.amp_label)
        v.addWidget(self.amp_table, 1)
        return w

    # ------------------------------------------------- 5. koruma ve kısa devre
    def _build_protection_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.prot_table = QTableWidget(0, 3)
        self.prot_table.setHorizontalHeaderLabels(["Kontrol", "Durum", "Ayrıntı"])
        self.prot_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.prot_table.horizontalHeader().setStretchLastSection(True)
        self.prot_note = QLabel(
            "Kurallar: IB ≤ In ≤ I'z (gG sigortada In ≤ I'z/k3); kısa devre ısıl dayanımı S ≥ Ik·√t/k (t ≤ 5 s); "
            "hat sonundaki en düşük kısa devre (0,8·U/Zd) ani açma akımından büyük olmalı. İnsan güvenliği için "
            "toprak arıza (TN/TT) çevrim empedansı ve kaçak akım koruması ayrıca denetlenmelidir.")
        self.prot_note.setWordWrap(True)
        v.addWidget(self.prot_table, 1)
        v.addWidget(self.prot_note)
        return w

    # --------------------------------------------------------- 6. kaynaklar
    def _build_sources_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel("Hesapta kullanılan bütün sayılar aşağıdaki tablolardan gelir (line_sizing/data/*.json). "
                           "Durum KAYNAKTAN_AKTARILDI: yayımlanmış kopyadan aktarıldı, resmî standart metniyle "
                           "karşılaştırılmadı."))
        metas = self.tables.all_meta()
        self.src_table = QTableWidget(len(metas), 6)
        self.src_table.setHorizontalHeaderLabels(["Standart tablo", "Başlık", "Kaynak", "Erişim", "Durum", "Notlar"])
        self.src_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for r, m in enumerate(metas):
            vals = [m["standard_ref"] or m["table_id"], m["title_tr"],
                    f"{m['source_name'] or ''}\n{m['source_url']}", m["accessed"], m["status"],
                    "\n".join(m["notes"] or [])]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(str(val))
                it.setToolTip(str(val))
                self.src_table.setItem(r, c, it)
        self.src_table.resizeRowsToContents()
        self.src_table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.src_table, 1)
        return w

    # ----------------------------------------------------------- olaylar
    @property
    def cable(self):
        tid = self.type_combo.currentData()
        return self.types.get(tid) if tid else None

    def _set_combo(self, combo: QComboBox, items: list[tuple[str, object]], keep=None) -> None:
        prev = combo.currentData() if keep is None else keep
        combo.blockSignals(True)
        combo.clear()
        for lab, data in items:
            combo.addItem(lab, data)
        i = combo.findData(prev)
        combo.setCurrentIndex(i if i >= 0 else 0)
        combo.blockSignals(False)

    def _on_type_changed(self) -> None:
        ct = self.cable
        cls_tr = {2: "Sınıf 2 (çok telli / som)", 5: "Sınıf 5 (esnek)"}
        if ct is None:
            self._set_combo(self.insulation_combo, [(INSULATION_TR[k], k) for k in INSULATIONS])
            self._set_combo(self.class_combo, [(cls_tr[2], 2), (cls_tr[5] + ", yalnız bakır", 5)])
            self._set_combo(self.method_combo, [(METHOD_TR[m], m) for m in METHODS],
                            keep=self.method_combo.currentData() or "C")
            for wdg in (self.material_combo, self.insulation_combo):
                wdg.setEnabled(True)
            self._on_material_changed()
            self.type_info.setText("Kablo tipi seçilmedi: yalnız PVC/XLPE için IEC tabloları kullanılır. Daha kesin "
                                   "sonuç için kablo tipini ve varsa üretici verisini seçin.")
        else:
            self.material_combo.setCurrentIndex(self.material_combo.findData(ct.material))
            self._set_combo(self.insulation_combo, [(INSULATION_TR[ct.insulation], ct.insulation)])
            self._set_combo(self.class_combo, [(cls_tr[c], c) for c in ct.conductor_classes],
                            keep=ct.conductor_class)
            items = []
            for m in ct.methods:
                lab = METHOD_TR.get(m, m)
                if m in ct.forbidden_methods:
                    lab += " — UYGUN DEĞİL"
                items.append((lab, m))
            self._set_combo(self.method_combo, items or [("Kaynaklı yöntem yok", "C")])
            self.material_combo.setEnabled(False)
            self.insulation_combo.setEnabled(False)
            self.class_combo.setEnabled(len(ct.conductor_classes) > 1)
            model = ("tablo yok — üretici verisi gerekli" if ct.ampacity_model is None else
                     "IEC 60364-5-52" if ct.ampacity_model == "IEC" else
                     self.tables.tab(ct.ampacity_model)["standard_ref"])
            temp = self.tables.max_conductor_temp(ct.insulation, ct.ampacity_model) if ct.ampacity_model else None
            info = [f"Anma gerilimi {ct.rated_voltage}; {'DC' if ct.is_dc else 'AC'}; akım tablosu: {model}"
                    + (f"; en yüksek iletken sıcaklığı {temp:g} °C" if temp else "")]
            info += list(ct.notes)
            self.type_info.setText("\n".join(info))
            want = SYSTEM_DC if ct.is_dc else (self.system_combo.currentData() if self.system_combo.currentData() != SYSTEM_DC
                                               else SYSTEM_3P)
            if self.system_combo.currentData() != want:
                self.system_combo.setCurrentIndex(self.system_combo.findData(want))
        self._fill_products()
        self._on_method_changed()

    def _fill_products(self) -> None:
        ct = self.cable
        items = [("Yok — standart tablo kullanılır", None)]
        if ct is not None:
            items += [(p.label, p.key) for p in self.store.for_type(ct.id)]
        self._set_combo(self.product_combo, items)
        self.product_combo.setEnabled(ct is not None)

    def _on_product_changed(self) -> None:
        key = self.product_combo.currentData()
        p = self.store.products.get(key) if key else None
        if p is not None:
            self.product_combo.setToolTip(f"Kaynak: {p.source} {p.doc_date}".strip())

    @property
    def product(self):
        key = self.product_combo.currentData()
        return self.store.products.get(key) if key else None

    def on_import_manufacturer(self, path: str | None = None) -> int:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Üretici veri sayfası", "",
                                                  "Tablo (*.csv *.xlsx *.xlsm);;Tümü (*)")
            if not path:
                return 0
        try:
            prods = read_file(path, self.tables)
            self.store.add(prods)
        except (ManufacturerDataError, OSError) as exc:
            self.input_status.setText(f"<span style='color:#c62828'>Üretici verisi alınmadı: {exc}</span>")
            return 0
        except Exception as exc:  # beklenmeyen dosya biçimi pencereyi düşürmesin
            log.exception("Üretici verisi içe aktarma hatası")
            self.input_status.setText(f"<span style='color:#c62828'>Üretici verisi okunamadı: {exc}</span>")
            return 0
        self._fill_products()
        ct = self.cable
        names = ", ".join(p.label for p in prods)
        self.input_status.setText(f"{len(prods)} ürün içe aktarıldı: {names}"
                                  + ("" if ct and any(p.cable_type == ct.id for p in prods)
                                     else ". Ürünü görmek için ilgili kablo tipini seçin."))
        return len(prods)

    def on_save_template(self, path: str | None = None):
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Üretici verisi şablonu", "uretici_verisi_sablon.csv", "CSV (*.csv)")
            if not path:
                return None
        from pathlib import Path

        Path(path).write_text(template_csv(), encoding="utf-8-sig")
        return path

    def _on_system_changed(self) -> None:
        sysd = self.system_combo.currentData()
        three = sysd == SYSTEM_3P
        dc = sysd == SYSTEM_DC
        self.voltage_spin.setValue(800 if dc else 400 if three else 230)
        self.voltage_hint.setText("DC gerilim (ör. dizi gerilimi)" if dc else
                                  "Fazlar arası gerilim (Un)" if three else "Faz-nötr gerilimi (Vn)")
        self.neutral_check.setEnabled(three)
        self.cos_spin.setEnabled(not dc)
        self.harm_spin.setEnabled(not dc)
        self.device_combo.setEnabled(not dc)
        if dc:
            self.device_combo.setCurrentIndex(self.device_combo.findData("YOK"))

    def _on_material_changed(self) -> None:
        if self.cable is not None:
            return
        al = self.material_combo.currentData() == "AL"
        if al:
            self.class_combo.setCurrentIndex(0)
        self.class_combo.setEnabled(not al)

    def _on_method_changed(self) -> None:
        m = self.method_combo.currentData()
        ground = m == METHOD_D
        for wdg in self._env_rows["air"]:
            wdg.setEnabled(not ground)
        for wdg in self._env_rows["ground"]:
            wdg.setEnabled(ground)
        prev = self.arr_combo.currentData()
        self.arr_combo.clear()
        if not ground:
            ct = self.cable
            gm = m
            if ct is not None and ct.ampacity_model not in (None, "IEC"):
                gm = self.tables.tab_group_method(ct.ampacity_model, m)
            arrs = self.tables.air_arrangements(gm).items() if gm else []
            for k, lab in arrs:
                self.arr_combo.addItem(lab, k)
            if not arrs:
                self.arr_combo.addItem("Kaynakta gruplama katsayısı yok (yalnız tek devre)", "BUNCHED")
            i = self.arr_combo.findData(prev)
            if i >= 0:
                self.arr_combo.setCurrentIndex(i)

    def _on_device_changed(self) -> None:
        d = self.device_combo.currentData()
        self.in_edit.setEnabled(d in (DEVICE_MCB, DEVICE_CB, DEVICE_FUSE))
        self.curve_combo.setEnabled(d == DEVICE_MCB)
        self.im_edit.setEnabled(d == DEVICE_CB)
        self.ia_edit.setEnabled(d == DEVICE_FUSE)

    def _on_limit_preset(self) -> None:
        data = self.limit_combo.currentData()
        if not data:
            return
        key, val = data
        custom = key == CUSTOM_LIMIT
        self.limit_spin.setEnabled(custom)
        if not custom:
            self.limit_spin.setValue(val)
        if key in ("TR_LIGHTING_SOCKET", "TR_MOTOR"):
            self.limit_hint.setText("Yönetmelik sınırı yapı bağlantı kutusundan tüketiciye kadardır: 'önceki düşüm' "
                                    "alanına bağlantı kutusundan bu panoya kadar olan düşümü girin.")
        elif key == "TR_TRAFO_TO_BUILDING":
            self.limit_hint.setText("Transformatör çıkışından yapı bağlantı kutusuna kadar olan hat için.")
        else:
            self.limit_hint.setText("")

    # ------------------------------------------------------------ hesap
    def read_input(self) -> LineInput:
        dev = self.device_combo.currentData()
        return LineInput(
            label=self.label_edit.text().strip(),
            length_m=self.length_spin.value(), current_a=self.current_spin.value(),
            system=self.system_combo.currentData(), voltage_v=self.voltage_spin.value(),
            cos_phi=self.cos_spin.value(), material=self.material_combo.currentData(),
            insulation=self.insulation_combo.currentData(), conductor_class=self.class_combo.currentData(),
            cable_type=self.type_combo.currentData(), cores=self.cores_spin.value() or None,
            layout=self.layout_combo.currentData(), product=self.product,
            method=self.method_combo.currentData(), ambient_c=self.ambient_spin.value(),
            ground_c=self.ground_spin.value(), soil_resistivity=self.soil_spin.value(),
            buried_in_duct=self.duct_check.isChecked(), arrangement=self.arr_combo.currentData() or "BUNCHED",
            circuits=self.circuits_spin.value(), ground_clearance=self.clear_combo.currentData(),
            harmonic3_pct=0.0 if self.system_combo.currentData() == SYSTEM_DC else self.harm_spin.value(), vdrop_limit_pct=self.limit_spin.value(),
            upstream_vdrop_pct=self.upstream_spin.value(), reactance_ohm_km=_opt_float(self.reactance_edit),
            temperature_mode=self.temp_combo.currentData(), device=dev,
            device_in_a=_opt_float(self.in_edit) if dev != "YOK" else None, mcb_curve=self.curve_combo.currentText(),
            cb_im_a=_opt_float(self.im_edit) if dev == DEVICE_CB else None,
            fuse_ia_a=_opt_float(self.ia_edit) if dev == DEVICE_FUSE else None,
            has_neutral=self.neutral_check.isChecked(), ik_ka=_opt_float(self.ik_edit),
            clearing_time_s=_opt_float(self.t_edit), let_through_i2t_a2s=_opt_float(self.i2t_edit))

    def calculate(self) -> SizingResult | None:
        try:
            inp = self.read_input()
            res = size_line(inp, self.tables)
        except LineInputError as exc:
            self.input_status.setText(f"<span style='color:#c62828'>Girdi hatası: {exc}</span>")
            return None
        self.result = res
        self.input_status.setText(res.summary_tr)
        self._fill_selection(res)
        self.pdf_button.setEnabled(True)
        self.copy_button.setEnabled(True)
        self.tabs.setCurrentIndex(1)
        self.calculated.emit(res)
        return res

    def _fill_selection(self, res: SizingResult) -> None:
        self.summary_label.setText(res.summary_tr)
        col = CONF_COLOR.get(res.confidence, "#333")
        conf = [f"<b>Veri güveni: <span style='color:{col}'>{res.confidence}</span></b>"]
        if res.inp.product is not None:
            conf.append(f"Üretici verisi: {res.inp.product.label} — kaynak: {res.inp.product.source}")
        conf += [f"Varsayım: {a}" for a in res.assumptions]
        conf += [f"<span style='color:#c62828'>Uygun değil: {e}</span>" for e in res.suitability]
        self.conf_label.setText("<br>".join(conf))
        if res.sensitivity:
            head = ("<b style='color:#8a6d00'>SINIRDA</b> — koşullar biraz kötüleşirse önerilen kesit yetmiyor"
                    + (f"; dayanıklı seçim <b>{res.robust_section:g} mm²</b>" if res.robust_section else
                       "; tablodaki kesitlerle dayanıklı seçim bulunamadı")
                    if res.marginal else "<b style='color:#2e7d32'>Duyarlılık: dayanıklı</b> — aşağıdaki kötüleşmelerde de geçiyor")
            rows = [f"• {sc.name}: {sc.status.value}" + ("" if sc.status is CheckStatus.PASS else f" ({sc.detail})")
                    for sc in res.sensitivity]
            self.sens_label.setText(head + "<br>" + "<br>".join(rows))
        else:
            self.sens_label.setText("")
        self.warn_label.setText("\n".join("• " + w for w in res.warnings))
        t = self.sel_table
        t.blockSignals(True)
        t.setRowCount(len(res.evaluations))
        bold = QFont()
        bold.setBold(True)

        def fmt(x, nd=2):
            return "—" if x is None else f"{x:.{nd}f}"

        rec_row = None
        for r, e in enumerate(res.evaluations):
            vals = [f"{e.section_mm2:g}", e.status.value, fmt(e.iz_corrected_a, 1), fmt(e.vdrop_pct),
                    fmt(e.vdrop_total_pct), fmt(e.power_loss_w, 0)]
            for name in CHECK_COLUMNS:
                c = e.check(name)
                vals.append(c.status.value if c else "—")
            for col, val in enumerate(vals):
                it = QTableWidgetItem(val)
                if col == 1 or col >= 6:
                    st = CheckStatus(val) if val in {s.value for s in CheckStatus} else None
                    if st is not None:
                        it.setForeground(QBrush(QColor(STATUS_COLOR[st])))
                if col >= 6:
                    c = e.check(CHECK_COLUMNS[col - 6])
                    if c is not None:
                        it.setToolTip(c.detail)
                if res.recommended is e:
                    it.setFont(bold)
                t.setItem(r, col, it)
            if res.recommended is e:
                rec_row = r
        t.blockSignals(False)
        t.resizeColumnsToContents()
        row = rec_row if rec_row is not None else max(0, len(res.evaluations) - 1)
        if res.evaluations:
            t.selectRow(row)
            self._show_detail(res.evaluations[row])

    def _on_row_selected(self) -> None:
        if self.result is None:
            return
        rows = self.sel_table.selectionModel().selectedRows()
        if rows:
            self._show_detail(self.result.evaluations[rows[0].row()])

    def _show_detail(self, e) -> None:
        self.selected = e
        inp = self.result.inp
        # gerilim düşümü
        b = "2" if inp.system in (SYSTEM_1P, SYSTEM_DC) else "√3"
        ref = {SYSTEM_1P: "Vn (faz-nötr)", SYSTEM_3P: "Un (fazlar arası)", SYSTEM_DC: "U (DC)"}[inp.system]
        c = e.check("Gerilim düşümü")
        formula = ("ΔU = 2 · IB · L · R (DC)" if inp.system == SYSTEM_DC else
                   f"ΔU = {b} · IB · L · (R·cosφ + X·sinφ)")
        lines = [f"<b>{e.section_mm2:g} mm² — gerilim düşümü: {c.status.value if c else '—'}</b>",
                 f"{formula}; yüzde {ref} = {inp.nominal_voltage():g} V'a göre "
                 "(IEC 60364-5-52 Ek G, EIG Fig. G29).",
                 f"Direnç kaynağı: {e.r_source}", f"Reaktans kaynağı: {e.x_source}",
                 f"İletken sıcaklığı: {e.conductor_temp_c:.1f} °C; R20 = {e.r20_ohm_km if e.r20_ohm_km is not None else '—'} Ω/km "
                 f"→ R = {e.r_ohm_km:.4g} Ω/km; X = {e.x_ohm_km:g} Ω/km" if e.r_ohm_km is not None else
                 "Direnç verisi yok (VERİ YOK).",
                 c.detail if c else ""]
        if e.max_length_vdrop_m is not None:
            lines.append(f"Bu kesitle sınırı aşmadan en uzun hat ≈ {e.max_length_vdrop_m:.0f} m.")
        if e.power_loss_w is not None:
            lines.append(f"Hat kaybı ≈ {e.power_loss_w:.0f} W.")
        self.vd_text.setHtml("<br>".join(lines))
        if self.vd_plot is not None:
            import pyqtgraph as pg

            self.vd_plot.clear()
            prof = vdrop_profile(inp, e.section_mm2, tables=self.tables)
            if prof:
                xs, ys = zip(*prof)
                self.vd_plot.plot(xs, ys, pen=pg.mkPen("#1f77b4", width=2), name=f"{e.section_mm2:g} mm²")
                self.vd_plot.addLine(y=inp.vdrop_limit_pct, pen=pg.mkPen("#c62828", width=1, style=Qt.DashLine))
        # akım kapasitesi
        ac = e.check("Akım kapasitesi")
        self.amp_label.setText(
            f"{e.section_mm2:g} mm², {inp.method} yöntemi, {inp.loaded_conductors} yüklü iletken "
            f"[{e.data_source or '—'}]: tablo Iz = "
            f"{e.iz_table_a if e.iz_table_a is not None else 'VERİ YOK'} A, düzeltilmiş I'z = "
            f"{'%.1f' % e.iz_corrected_a if e.iz_corrected_a is not None else 'VERİ YOK'} A. "
            f"{ac.status.value + ': ' + ac.detail if ac else ''}")
        self.amp_table.setRowCount(len(e.factors))
        for r, (k, lk) in enumerate(e.factors.items()):
            for col, val in enumerate([k, "VERİ YOK" if lk.value is None else f"{lk.value:g}", lk.note]):
                self.amp_table.setItem(r, col, QTableWidgetItem(val))
        self.amp_table.resizeColumnsToContents()
        # koruma
        checks = [ch for ch in e.checks if ch.name in CHECK_COLUMNS[2:]]
        self.prot_table.setRowCount(len(checks))
        for r, ch in enumerate(checks):
            for col, val in enumerate([ch.name, ch.status.value, ch.detail]):
                it = QTableWidgetItem(val)
                if col == 1:
                    it.setForeground(QBrush(QColor(STATUS_COLOR[ch.status])))
                self.prot_table.setItem(r, col, it)
        self.prot_table.resizeColumnsToContents()

    def _copy_summary(self) -> None:
        from PyQt5.QtWidgets import QApplication

        if self.result is not None:
            QApplication.clipboard().setText(self.result.summary_tr)

    def on_export_pdf(self, path: str | None = None):
        if self.result is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Hat hesabı PDF", "hat_hesabi.pdf", "PDF (*.pdf)")
            if not path:
                return None
        from line_sizing.report import build_line_report

        try:
            out = build_line_report(self.result, path, self.tables)
        except Exception as exc:  # rapor hatası pencereyi düşürmesin
            log.exception("Hat hesabı PDF hatası")
            QMessageBox.warning(self, "PDF", f"PDF yazılamadı: {exc}")
            return None
        return out


def evaluate_selected(window: LineSizingWindow, section: float):
    """Testler için: verilen kesiti pencerenin son girdisiyle değerlendirir."""
    return evaluate_section(window.result.inp, section, window.tables)
