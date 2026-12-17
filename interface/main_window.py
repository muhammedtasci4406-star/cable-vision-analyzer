"""Ana pencere: mühendislik çalışma tezgâhı.

Yerleşim (v0.29, kullanıcının önceki KabloSeç arayüzü gibi): üst başlık + turkuaz çizgi + adım göstergesi
(1 Kamera → 2 Ölçek → 3 Ölçüm → 4 Kayıt) ve tam sayfa sekmeler:

* **Ana Sayfa:** durum kartları, "ne yapmak istiyorsunuz?" kutucukları, 4 adımlık kılavuz.
* **Ölçüm:** canlı görüntü (çap + tahmini kablo) | Kamera / Ölçüm / Yapay Zekâ sekmeleri.
* **Analiz:** sargı / uç kesit / baskı analizi | yakalanan kare.
* **Katalog**, **Hat Hesabı**, **Geçmiş ve Raporlar** (çalışma alanı + geçmiş + grafik + bildirim + günlük),
  **Üretim** (gelişmiş), **Ayarlar**.
* Araç çubuğu, menü ve durum çubuğu (durum, etkin numune, ölçek, AI, kare boyutu, FPS).

Pencere yalnızca ``CameraController`` ile konuşur; algoritma içermez.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QAction,
    QActionGroup,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from camera.camera_manager import SUPPORT_TEXT_TR, CameraInfo, CameraProperties, PropertySupport
from camera.camera_worker import CameraController
from camera.profiles import CameraProfile, ProfileError, ProfileStore, properties_from_readings
from interface.camera_settings import CameraSettingsBox
from config import SOFTWARE_NAME, SOFTWARE_VERSION, AppConfig
from core.errors import ImageSaveError
from core.image_io import save_png
from catalog.cable_catalog import Catalog
from catalog.catalog_db import CatalogDB, open_default_db
from calibration.record import CalibrationRecord, camera_dict, check_match
from image_processing.live_diameter import LiveDiameterResult, ScaleCalibration
from interface.ai_panel import AIPanel
from interface.analysis_panel import AnalysisPanel
from interface.camera_widget import ImageView, diameter_text, format_number
from interface.catalog_panel import CatalogPanel
from interface.conformity_panel import ConformityPanel
from interface.history_panel import HistoryPanel
from interface.notification_panel import DesktopNotifier, NotificationPanel
from interface.project_panel import ProjectPanel
from interface.theme import THEME_LABELS, THEMES, apply_theme, load_theme, load_ui_value, save_theme, save_ui_value
from notifications.center import NotificationCenter
from notifications.rules import notifications_for
from measurement.catalog_check import CatalogCheckResult, check_against_catalog
from workspace.project_db import ProjectDB

log = logging.getLogger(__name__)

UI_MODE_SIMPLE = "basit"
UI_MODE_ADVANCED = "gelismis"

# (etiket, genişlik, yükseklik); -1 = kameraya çözünürlük ayarı gönderme
RESOLUTION_CHOICES: tuple[tuple[str, int, int], ...] = (
    ("1920 × 1080 (tercih edilen)", 1920, 1080),
    ("1280 × 720", 1280, 720),
    ("640 × 480", 640, 480),
    ("Kamera varsayılanı (ayar gönderme)", -1, -1),
)


class UiState:
    IDLE = "IDLE"            # kamera kapalı
    BUSY = "BUSY"            # tarama/açma sürüyor
    OPEN = "OPEN"            # canlı görüntü
    DISCONNECTED = "DISCONNECTED"


def _muted(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("role", "muted")
    return lab


def _scroll(w: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # v0.16: yatay kaydırma yerine satır kaydırma
    s.setFrameShape(QScrollArea.NoFrame)
    s.setWidget(w)
    return s


CALIBRATION_MAX_AGE_DAYS = 180   # v0.17: eski kalibrasyon uyarısı


class MainWindow(QMainWindow):
    def __init__(self, controller: CameraController, config: AppConfig) -> None:
        super().__init__()
        self.controller = controller
        self.config = config
        self.captures_dir: Path = Path(config.paths.captures_dir)
        self.dataset_dir: Path = config.paths.dataset_dir_path()
        self.ui_settings_path = Path(config.paths.results_dir) / "arayuz.json"
        self.theme = load_theme(self.ui_settings_path)
        self.captured_frame: np.ndarray | None = None
        self.captured_metadata: dict | None = None
        self.captured_catalog_check: dict | None = None
        self.last_saved_path: Path | None = None
        self.last_measurement_id: int | None = None
        self._pending_record = False
        self._pending_analysis: str | None = None
        self.last_quality = None
        self.state = UiState.IDLE
        self._cameras: list[CameraInfo] = []
        self.last_result: LiveDiameterResult | None = None
        self.last_catalog_check: CatalogCheckResult | None = None
        self.scale: ScaleCalibration | None = None
        # v0.14: kalibrasyon sihirbazı
        self.calibration_record: CalibrationRecord | None = None
        self.calibration_validity = None            # v0.19: calibration.validity.CalibrationValidity
        self.calibration_dialog = None
        self._props: CameraProperties | None = None
        self._last_frame: np.ndarray | None = None
        self._undistort_preview: tuple | None = None          # (IntrinsicCalibration, kaynak adı)
        self._undistort_source: str | None = None
        self._candidate_ids: tuple[str, ...] = ()
        self.catalog_db: CatalogDB | None = None
        self.catalog: Catalog | None = None
        try:
            self.catalog_db = open_default_db(config.paths.catalog_db_path())
            self.catalog = self.catalog_db.match_catalog()
        except Exception as exc:  # katalog olmadan da kamera çalışmalı
            log.error("Katalog veritabanı açılamadı: %s", exc)
        self.notifications = NotificationCenter(config.paths.notifications_db_path())
        # CVA 1.0 Faz 1: kamera profilleri, dondurma, profil uygulama bekleyen ayarlar
        self.camera_profiles = ProfileStore(Path(config.paths.results_dir) / "kamera_profilleri.json")
        self._pending_profile: CameraProfile | None = None
        self._pending_calibration_id: str | None = None   # v0.19: profille gelen kalibrasyon (ayarlar oturunca)
        self.frozen = False
        self.workspace = ProjectDB(config.paths.workspace_db_path())
        # CVA 1.0 Faz 3: profil başına model ataması (uç kesit / dış yüzey) ve çalıştırma cihazı
        self.model_assignment_path = Path(config.paths.results_dir) / "model_atama.json"
        self._load_model_assignment()

        self.setWindowTitle(f"{SOFTWARE_NAME} {SOFTWARE_VERSION} — Mühendislik Çalışma Alanı")
        self._build_ui()
        self._build_actions()
        self._connect_controller()
        self.apply_theme(self.theme, save=False)
        self._set_state(UiState.IDLE)
        self.ai_panel.reload_model()            # doğrulayıcıyı çalışana gönder

    # ------------------------------------------------------------------ UI

    def _icon(self, sp):
        return self.style().standardIcon(sp)

    def _build_camera_tab(self) -> QWidget:
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(200)
        self.scan_button = QPushButton("Kameraları Tara")
        self.resolution_combo = QComboBox()
        for label, w, h in RESOLUTION_CHOICES:
            self.resolution_combo.addItem(label, (w, h))
        self.open_button = QPushButton("Kamerayı Aç")
        self.close_button = QPushButton("Kamerayı Kapat")
        self.capture_button = QPushButton("Görüntü Yakala")
        self.save_button = QPushButton("PNG Kaydet")
        self.freeze_button = QPushButton("Görüntüyü Dondur")
        self.freeze_button.setCheckable(True)
        self.freeze_button.setToolTip("Canlı önizlemeyi dondurur ve o anki kareyi tam çözünürlükte yakalar "
                                      "(kamera okumaya devam eder). Dondurulan kare 'PNG Kaydet' ile kaydedilebilir.")
        self.folder_button = QPushButton("Kayıt Klasörü…")
        self.refresh_props_button = QPushButton("Özellikleri Yenile")
        self.probe_res_button = QPushButton("Çözünürlükleri Tespit Et")
        self.folder_label = _muted("")
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        cam_box = QGroupBox("Kamera")
        g = QGridLayout(cam_box)
        # v0.16: kamera seçimi araç çubuğunda (iki modda da görünür)
        g.addWidget(self.scan_button, 1, 0, 1, 2)
        g.addWidget(QLabel("Çözünürlük:"), 2, 0)
        g.addWidget(self.resolution_combo, 2, 1)
        g.addWidget(self.open_button, 3, 0)
        g.addWidget(self.close_button, 3, 1)

        cap_box = QGroupBox("Yakalama")
        v = QGridLayout(cap_box)
        v.addWidget(self.capture_button, 0, 0)
        v.addWidget(self.save_button, 0, 1)
        v.addWidget(self.freeze_button, 1, 0, 1, 2)
        v.addWidget(self.folder_button, 2, 0, 1, 2)
        v.addWidget(self.folder_label, 3, 0, 1, 2)

        self.camera_settings = CameraSettingsBox()

        props_box = QGroupBox("Kamera Özellikleri")
        pv = QVBoxLayout(props_box)
        self.props_table = QTableWidget(0, 3)
        self.props_table.setHorizontalHeaderLabels(["Özellik", "Değer", "Durum"])
        self.props_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.props_table.horizontalHeader().setStretchLastSection(True)
        self.props_table.verticalHeader().setVisible(False)
        self.props_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.props_table.setMinimumHeight(220)
        hb = QHBoxLayout()
        hb.addWidget(self.refresh_props_button)
        hb.addWidget(self.probe_res_button)
        pv.addLayout(hb)
        pv.addWidget(self.props_table)

        tab = QWidget()
        lv = QVBoxLayout(tab)
        lv.addWidget(cam_box)
        lv.addWidget(cap_box)
        lv.addWidget(self.camera_settings)
        lv.addWidget(props_box, 1)
        return tab

    def _build_ui(self) -> None:
        # --- sağ: kontrol sekmeleri (0 Kamera, 1 Ölçüm, 2 Yapay zekâ — sıra sabit)
        self.ai_panel = AIPanel(self.config.paths.user_model_path(), self.dataset_dir)
        self.ai_check = self.ai_panel.yolo_check        # isteğe bağlı YOLO (eski ad korunur)
        self.ai_label = self.ai_panel.yolo_label
        self.dataset_button = self.ai_panel.label_button
        self.ai_panel.frame_provider = self._frame_for_labeling
        self.tabs = QTabWidget()
        self.tabs.addTab(_scroll(self._build_camera_tab()), "Kamera")
        self.tabs.addTab(self._build_measure_tab(), "Ölçüm")
        self.tabs.addTab(_scroll(self.ai_panel), "Yapay Zekâ")
        self.analysis_panel = AnalysisPanel()
        self.analysis_panel.frame_provider = lambda: self.captured_frame
        self.analysis_panel.scale_provider = self._scale_for
        self.analysis_panel.catalog_provider = lambda: self.catalog
        self.analysis_panel.expected_cores_provider = self._expected_cores
        self.analysis_panel.analysis_finished.connect(self._on_analysis_finished)
        # v0.29: Analiz ve Üretim kendi tam sayfalarında (sağ panelde yalnızca Kamera / Ölçüm / Yapay Zekâ)
        # v0.17: üretim modu (GEÇ / KAL)
        from interface.production_panel import ProductionPanel
        self.production_panel = ProductionPanel()
        self.production_panel.expected_spec_provider = self._expected_spec
        self.production_panel.gate_provider = self.calibration_gate
        self.production_panel.record_requested.connect(self._auto_record)
        self.production_panel.log.connect(lambda t: self.log_event(t))
        self.tabs.setMinimumWidth(430)

        # --- orta: canlı görüntü
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        self.live_view = ImageView("Canlı görüntü yok — kamerayı açın", smooth=False)
        self.readout_label = QLabel("—")
        self.readout_label.setProperty("role", "value")
        self.readout_label.setWordWrap(True)
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(4, 4, 4, 4)
        cv.addWidget(self.live_view, 1)
        cv.addWidget(self.readout_label)
        self.live_center = center

        # --- alt: veri sekmeleri
        self.capture_view = ImageView("Henüz görüntü yakalanmadı", smooth=True)
        self.capture_info = QLabel("—")
        self.capture_info.setWordWrap(True)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        cap_page = QWidget()
        cap_col = QVBoxLayout(cap_page)
        cap_col.addWidget(QLabel("Son yakalanan kare (tam çözünürlük kaydedilir):"))
        cap_col.addWidget(self.capture_view, 1)
        cap_col.addWidget(self.capture_info)
        self.catalog_panel = CatalogPanel(self.catalog_db, self.catalog)
        self.catalog_panel.expected_selected.connect(self.select_expected)
        self.catalog_panel.catalog_changed.connect(self.on_catalog_changed)
        self.desktop_notifier = DesktopNotifier(self)
        self.notification_panel = NotificationPanel(self.notifications, self.desktop_notifier)
        self.notifications.subscribe(self._on_notification)
        self._unread = 0
        self.history_panel = HistoryPanel(self.workspace)
        self.history_panel.open_image.connect(self._show_saved_image)
        self.history_panel.branding_provider = self.report_header        # v0.17 kurumsal şablon
        self.history_panel.operator_provider = self.current_operator
        self.history_panel.lang_provider = lambda: getattr(self, "lang", "tr")
        self.bottom_tabs = QTabWidget()            # v0.29: "Geçmiş ve Raporlar" sayfasının iç sekmeleri
        self.bottom_tabs.addTab(self.history_panel, "Ölçüm Geçmişi")
        # v0.23 (Faz 6): geçmiş grafiği + Excel (yalnız dosya veritabanında; sorgular arka planda)
        self.trend_panel = None
        if self.workspace.path != ":memory:":
            from interface.trend_panel import TrendPanel

            self.trend_panel = TrendPanel(self.workspace.path)
            self.trend_panel.spec_provider = self._spec_for_sample
            self.trend_panel.operator_provider = self.current_operator
            self.trend_panel.version = SOFTWARE_VERSION
            self.trend_panel.excel_written.connect(lambda p: self.log_event(f"Excel raporu yazıldı: {p}"))
            self.trend_panel.excel_written.connect(lambda p: self.workspace.log("EXCEL_RAPORU", Path(p).name))
        if self.trend_panel is not None:
            self.bottom_tabs.addTab(self.trend_panel, "Geçmiş Grafiği")
        self.bottom_tabs.addTab(self.notification_panel, "Bildirimler")
        self.bottom_tabs.addTab(self.log_view, "Olay Günlüğü")
        self.capture_page = cap_page
        self.bottom_tabs.currentChanged.connect(self._on_bottom_tab)

        # --- sol: çalışma alanı
        self.project_panel = ProjectPanel(self.workspace, self._catalog_items())
        self.project_panel.active_changed.connect(self.on_active_changed)
        self.project_panel.expected_catalog.connect(self.select_expected)
        self.project_panel.data_changed.connect(self.history_panel.reload)
        if self.trend_panel is not None:
            self.project_panel.data_changed.connect(self.trend_panel.reload_samples)

        self._build_pages()

        # --- durum çubuğu
        self.state_label = QLabel()
        self.sample_status = QLabel()
        self.scale_status = QLabel("Ölçek: yok")
        self.undistort_status = QLabel("Mercek düzeltmesi: yok")
        self.ai_status_label = QLabel("AI: —")
        self.fps_label = QLabel("FPS: —")
        self.analysis_rate_label = QLabel("Analiz: —")
        self.analysis_rate_label.setToolTip("Canlı analiz (klasik + AI aday önerisi) hızı; kamera okuma hızından ayrıdır.")
        self.ai_time_label = QLabel("AI süresi: —")
        self.ai_time_label.setToolTip("Yapay zekâ aday önerisinin son süresi (YOLO + dedektör). Analiz hızına dahildir "
                                      "ama ayrı gösterilir; AI kapalıyken güncellenmez.")
        self.size_label = QLabel("Kare: —")
        self.quality_status = QLabel("Kalite: —")
        self.user_status = QLabel("Kullanıcı: —")
        self.statusBar().addWidget(self.state_label, 1)
        for w in (self.user_status, self.sample_status, self.scale_status, self.undistort_status, self.ai_status_label, self.quality_status, self.size_label,
                  self.fps_label, self.analysis_rate_label, self.ai_time_label):
            self.statusBar().addPermanentWidget(w)

        self._update_folder_label()
        self._update_sample_status()
        self.resize(1560, 940)

        self.ai_panel.verifier_changed.connect(self.on_verifier_changed)
        self.analysis_panel.overlay_ready.connect(self._show_overlay)
        self.analysis_panel.log.connect(self.log_event)
        self.analysis_panel.correction_requested.connect(self.on_correction)
        self.analysis_panel.capture_requested.connect(self._capture_for_analysis)
        self.ai_panel.log.connect(self.log_event)
        self.ai_panel.detector_changed.connect(self.controller.reload_detector)

        # --- buton bağlantıları
        self.scan_button.clicked.connect(self.on_scan)
        self.open_button.clicked.connect(self.on_open)
        self.close_button.clicked.connect(self.on_close)
        self.capture_button.clicked.connect(self.on_capture)
        self.save_button.clicked.connect(self.on_save)
        self.folder_button.clicked.connect(self.on_choose_folder)
        self.refresh_props_button.clicked.connect(lambda: self.controller.request_properties(False))
        self.probe_res_button.clicked.connect(self.on_probe_resolutions)
        self.freeze_button.toggled.connect(self.on_freeze_toggled)
        self.camera_settings.set_requested.connect(self.controller.set_property)
        self.camera_settings.profile_save_requested.connect(self.on_save_profile)
        self.camera_settings.profile_apply_requested.connect(self.apply_camera_profile)
        self.camera_settings.profile_delete_requested.connect(self.delete_camera_profile)
        self._reload_profiles()

    # ------------------------------------------------ v0.29: KabloSeç tarzı tam sayfa sekmeler

    PAGE_TITLES = (("home", "🏠 Ana Sayfa"), ("measure", "📷 Ölçüm"), ("analysis", "🔬 Analiz"),
                   ("catalog", "📚 Katalog"), ("line_sizing", "⚡ Hat Hesabı"), ("history", "📈 Geçmiş ve Raporlar"),
                   ("production", "🏭 Üretim"), ("settings", "⚙ Ayarlar"))

    def _build_pages(self) -> None:
        """Başlık + turkuaz çizgi + adım göstergesi + tam sayfa sekmeler (önceki KabloSeç arayüzü gibi)."""
        from interface.line_sizing_window import LineSizingWindow
        from interface.shell import DashboardPage, SettingsPage, StepIndicator, make_accent_line

        root = QWidget()
        rl = QVBoxLayout(root)
        rl.setContentsMargins(10, 6, 10, 6)
        rl.setSpacing(6)
        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(4, 0, 4, 0)
        tcol = QVBoxLayout()
        tcol.setSpacing(0)
        title = QLabel(SOFTWARE_NAME)
        title.setObjectName("title")
        subtitle = QLabel(f"v{SOFTWARE_VERSION} · Kamera ile kablo çapı, tahmini kablo, katalog ve hat hesabı")
        subtitle.setObjectName("subtitle")
        tcol.addWidget(title)
        tcol.addWidget(subtitle)
        hl.addLayout(tcol)
        hl.addStretch(1)
        self.header_user = QLabel("👤 —")
        self.header_settings = QPushButton("⚙ Ayarlar")
        self.header_settings.setObjectName("ghost")
        self.header_settings.clicked.connect(lambda: self.show_page("settings"))
        hl.addWidget(self.header_user)
        hl.addWidget(self.header_settings)
        rl.addWidget(header)
        rl.addWidget(make_accent_line())
        self.step_indicator = StepIndicator(["1 Kamera", "2 Ölçek", "3 Ölçüm", "4 Kayıt / Rapor"])
        rl.addWidget(self.step_indicator)
        rl.addWidget(self.banner)

        self.pages = QTabWidget()
        self.pages.setObjectName("mainPages")
        self.pages.setDocumentMode(False)
        tab_font = self.pages.tabBar().font()
        tab_font.setPointSizeF(tab_font.pointSizeF() + 1.5)
        self.pages.tabBar().setFont(tab_font)          # QSS font-size sekme genişliğini bozuyor (Qt)
        self.pages.tabBar().setElideMode(Qt.ElideNone)
        self.page_widgets: dict[str, QWidget] = {}

        self.dashboard = DashboardPage(self)
        measure = QSplitter(Qt.Horizontal)
        measure.addWidget(self.tabs)                     # sol: kamera, ölçek, ölçüm ayarları
        measure.addWidget(self.live_center)              # orta: canlı görüntü
        result_scroll = _scroll(self.result_column)       # sağ: sonuçlar (v0.32)
        result_scroll.setMinimumWidth(min(470, self.result_column.minimumSizeHint().width() + 24))
        measure.addWidget(result_scroll)
        measure.setStretchFactor(0, 2)
        measure.setStretchFactor(1, 4)
        measure.setStretchFactor(2, 2)
        measure.setSizes([360, 660, 470])
        self.measure_split = measure
        analysis = QSplitter(Qt.Horizontal)
        analysis.addWidget(_scroll(self.analysis_panel))
        analysis.addWidget(self.capture_page)
        analysis.setSizes([460, 900])
        self.line_sizing_window = LineSizingWindow(self, Path(self.config.paths.results_dir))
        self.line_sizing_window.setWindowFlags(Qt.Widget)
        self.line_sizing_window.calculated.connect(lambda r: self.log_event("Hat hesabı: " + r.summary_tr))
        history = QSplitter(Qt.Horizontal)
        history.addWidget(self.project_panel)
        history.addWidget(self.bottom_tabs)
        history.setSizes([300, 1100])
        self.history_split = history
        self.settings_page = SettingsPage(self)
        widgets = {"home": _scroll(self.dashboard), "measure": measure, "analysis": analysis,
                   "catalog": self.catalog_panel, "line_sizing": self.line_sizing_window, "history": history,
                   "production": _scroll(self.production_panel), "settings": _scroll(self.settings_page)}
        for key, text in self.PAGE_TITLES:
            self.page_widgets[key] = widgets[key]
            self.pages.addTab(widgets[key], text)
        self.pages.currentChanged.connect(self._on_page_changed)
        rl.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.pages.setCurrentWidget(self.page_widgets["measure"])

    def show_page(self, key: str, control_tab: int | None = None) -> None:
        w = self.page_widgets[key]
        if not self.pages.isTabVisible(self.pages.indexOf(w)):
            self.set_ui_mode(UI_MODE_ADVANCED)
        self.pages.setCurrentWidget(w)
        if control_tab is not None:
            if not self.tabs.isTabVisible(control_tab):
                self.set_ui_mode(UI_MODE_ADVANCED)
            self.tabs.setCurrentIndex(control_tab)

    def current_page(self) -> str:
        w = self.pages.currentWidget()
        return next((k for k, v in self.page_widgets.items() if v is w), "")

    def _on_page_changed(self, _i: int) -> None:
        key = self.current_page()
        if key == "home":
            self.dashboard.refresh()
        elif key == "settings":
            self.settings_page.refresh()

    def start_measuring(self) -> None:
        """Ana Sayfa → "Kablo çapını ölç": Ölçüm sayfası, kamera açık değilse açar, canlı analizi başlatır."""
        self.show_page("measure", control_tab=1)
        if self.state == UiState.OPEN:
            self.live_check.setChecked(True)
            return
        if self.camera_combo.count() == 0:
            self.on_scan()
        else:
            self.on_open()
        self._live_after_open = True

    def update_steps(self) -> None:
        """Adım göstergesi: kamera açık / ölçek var / mm ölçüm var / bu oturumda kayıt yapıldı."""
        if not hasattr(self, "step_indicator"):
            return
        done = set()
        if self.state == UiState.OPEN:
            done.add(0)
        if self.scale is not None or self.calibration_record is not None:
            done.add(1)
        r = self.last_result
        if r is not None and r.diameter_mm.value is not None and self.live_check.isChecked():
            done.add(2)
        if self.last_measurement_id is not None:
            done.add(3)
        hints = {0: "Kamerayı seçip Aç'a basın.",
                 1: "mm için ölçek alın: çapı bilinen pim + 'Ölçeği bu referansla al' ya da Kalibrasyon.",
                 2: "Canlı analizi açın (F5) ve kabloyu sarı çerçeveye koyun.",
                 3: "Ölçümü kaydedin (Ctrl+M); rapor Geçmiş ve Raporlar sayfasında."}
        nxt = next((i for i in range(4) if i not in done), None)
        self.step_indicator.set_state(done, "Sıradaki: " + hints[nxt] if nxt is not None else
                                      "Hazır. PDF/Excel rapor için Geçmiş ve Raporlar sayfasına geçin.")

    def reset_layout(self) -> None:
        """Bölme oranlarını varsayılana döndürür (eski 'Yerleşim' komutu)."""
        self.measure_split.setSizes([360, 660, 470])
        self.history_split.setSizes([300, 1100])

    def _build_actions(self) -> None:
        S = QStyle
        tb = QToolBar("Ana araç çubuğu")
        tb.setObjectName("toolbar_main")
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.toolbar = tb

        def act(text, icon, slot, tip="", shortcut=None, checkable=False):
            a = QAction(self._icon(icon), text, self)
            a.setToolTip(tip or text)
            if shortcut:
                a.setShortcut(shortcut)
            a.setCheckable(checkable)
            (a.toggled if checkable else a.triggered).connect(slot)
            return a

        self.act_scan = act("Tara", S.SP_BrowserReload, lambda: self.on_scan(), "Kameraları tara")
        self.act_open = act("Aç", S.SP_MediaPlay, lambda: self.on_open(), "Seçili kamerayı aç", "Ctrl+O")
        self.act_close = act("Kapat", S.SP_MediaStop, lambda: self.on_close(), "Kamerayı kapat")
        self.act_live = act("Canlı analiz", S.SP_FileDialogContentsView, self.live_check.setChecked,
                            "Canlı çap analizi (F5)", "F5", checkable=True)
        self.act_rescan = act("Yeniden tara", S.SP_BrowserReload, lambda: self.on_rescan(),
                              "Yeni yuvarlak nesne taraması")
        self.act_capture = act("Yakala", S.SP_DialogApplyButton, lambda: self.on_capture(),
                               "Tam çözünürlüklü kare yakala (Boşluk)", "Space")
        self.act_save = act("PNG", S.SP_DialogSaveButton, lambda: self.on_save(), "Yakalanan kareyi kaydet",
                            "Ctrl+S")
        self.act_record = act("Ölçümü kaydet", S.SP_DriveHDIcon, lambda: self.on_record_measurement(),
                              "Canlı sonucu etkin numune/oturuma kaydet (Ctrl+M)", "Ctrl+M")
        self.act_label = act("Etiketle", S.SP_FileDialogDetailedView, lambda: self.ai_panel.on_label(),
                             "Yakalanan kareyi AI veri setine etiketle")
        self.act_batch = act("Toplu analiz", S.SP_DirOpenIcon, lambda: self.open_batch(),
                             "Kayıtlı fotoğraf/videoları kamera olmadan analiz et, Excel'e yaz")
        self.act_sample = act("Numune", S.SP_FileDialogNewFolder, lambda: self.project_panel.on_new_sample(),
                              "Yeni numune (Ctrl+N)", "Ctrl+N")
        self.act_theme = act("Tema", S.SP_DesktopIcon, lambda: self.toggle_theme(), "Koyu / açık tema")
        self.act_layout = act("Yerleşim", S.SP_TitleBarNormalButton, lambda: self.reset_layout(),
                              "Panelleri varsayılan yerleşime döndür")
        self.act_pdf = act("PDF rapor", S.SP_FileIcon, lambda: self.history_panel.on_export_pdf(),
                           "Etkin numunenin ölçümlerinden PDF rapor oluştur (Ctrl+P)", "Ctrl+P")
        self.act_advanced = act("Gelişmiş mod", S.SP_FileDialogDetailedView, lambda on: self.set_ui_mode(
            UI_MODE_ADVANCED if on else UI_MODE_SIMPLE), "Basit mod: yalnızca ölçüm için gerekenler. "
            "Gelişmiş mod: çalışma alanı, katalog, yapay zekâ, simülasyon ve tüm ayarlar (Ctrl+G)", "Ctrl+G",
            checkable=True)
        # v0.16: kamera seçimi araç çubuğunda; basit modda ayrıntılı eylemler gizlenir (set_ui_mode)
        self.camera_combo.setToolTip("Kamera")
        self.camera_combo.setMinimumWidth(300)
        tb.addWidget(self.camera_combo)
        self._tb_actions: dict[str, QAction] = {}
        self._advanced_only_actions = (self.act_scan, self.act_close, self.act_rescan, self.act_save,
                                       self.act_label, self.act_batch, self.act_sample, self.act_layout)
        for a in (self.act_scan, self.act_open, self.act_close, None, self.act_live, self.act_rescan, None,
                  self.act_capture, self.act_save, self.act_record, self.act_pdf, self.act_label, None,
                  self.act_batch, self.act_sample, self.act_theme, self.act_layout):
            tb.addSeparator() if a is None else tb.addAction(a)
        # mod düğmesi menü çubuğunun sağ köşesinde: araç çubuğu dar ekranda taşsa da hep görünür
        self.mode_button = QToolButton()
        self.mode_button.setDefaultAction(self.act_advanced)
        self.mode_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.mode_button.setAutoRaise(True)
        self.live_check.toggled.connect(self._sync_live_action)

        mb = self.menuBar()
        m_file = mb.addMenu("&Dosya")
        m_file.addAction(self.act_sample)
        m_file.addAction(self.act_save)
        m_file.addAction(self.act_batch)
        m_file.addAction("PDF rapor…", self.history_panel.on_export_pdf)
        if self.trend_panel is not None:
            m_file.addAction("Excel raporu…", self.trend_panel.on_excel)
        m_file.addAction("Rapor şablonu (firma, logo, imza)…", self.open_branding)
        m_file.addAction("Ölçümleri CSV dışa aktar…", self.history_panel.on_export_csv)
        m_file.addAction("Doğrulama klasörüne aktar…", self.history_panel.on_export_validation)
        m_file.addSeparator()
        m_file.addAction("Kullanıcı değiştir…", self.open_user_dialog)
        m_file.addAction("Denetim izi…", self.open_audit)
        m_file.addSeparator()
        m_file.addAction("Çıkış", self.close)
        # CVA 1.0 Faz 1: 13 sayfalık harita (mevcut panellere götürür; olmayanı açıkça söyler)
        from interface.navigation import PAGES
        m_pages = mb.addMenu("Sa&yfalar")
        self.page_actions = {}
        for page in PAGES:
            a = m_pages.addAction(page.menu_text, lambda _=False, k=page.key: self.go_to_page(k))
            self.page_actions[page.key] = a
        self.menu_pages = m_pages
        m_cam = mb.addMenu("&Kamera")
        for a in (self.act_scan, self.act_open, self.act_close, self.act_capture):
            m_cam.addAction(a)
        m_meas = mb.addMenu("Ö&lçüm")
        for a in (self.act_live, self.act_rescan, self.act_record):
            m_meas.addAction(a)
        m_meas.addSeparator()
        m_meas.addAction("Kalibrasyon…", self.open_calibration)
        m_meas.addAction("Manuel ölçüm (iki nokta, çok nokta, çember, çizgi profili)…", self.open_manual_measure)
        m_meas.addAction("Kalite kuralları (yalıtım / kılıf en ince kalınlık, kaynaklı)…", self.open_qc_rules)
        m_meas.addAction("Doğrulama sihirbazı (%90 hedefi, Gage R&R)…", self.open_validation)
        m_meas.addAction("SPC kontrol kartı (X̄–R, Cp/Cpk)…", self.open_spc)
        m_meas.addSeparator()
        m_meas.addAction("Hat hesabı (kablo kesiti, gerilim düşümü, kısa devre)…", self.open_line_sizing)
        self.menu_meas = m_meas
        m_ai = mb.addMenu("&Yapay Zekâ")
        m_ai.addAction(self.act_label)
        m_ai.addAction("Modeli eğit ve değerlendir", self.ai_panel.start_training)
        m_ai.addAction("Yerleşik modele dön", self.ai_panel.on_revert)
        m_ai.addSeparator()
        m_ai.addAction("Dedektörü kendi karelerimle eğit", lambda: self.ai_panel.start_detector_training())
        m_ai.addAction("Yerleşik dedektöre dön", self.ai_panel.on_detector_revert)
        m_ai.addSeparator()
        m_ai.addAction("Model kartları ve profil ataması (CPU/GPU)…", self.open_model_cards)
        m_ai.addAction("Model atölyesi (veri seti, eğitim, model kaydı, anomali)…", self.open_workshop)
        m_ai.addAction("Aktif öğrenme durumu…", self.show_learning_status)
        self.menu_ai = m_ai
        m_sim = mb.addMenu("&Simülasyon")
        self.menu_sim = m_sim
        m_sim.addAction("Simülasyon penceresi (sanal kablo + sanal kamera)…", self.open_simulation)
        mb.setCornerWidget(self.mode_button, Qt.TopRightCorner)
        m_view = mb.addMenu("&Görünüm")
        m_view.addAction(self.act_advanced)
        m_view.addSeparator()
        grp = QActionGroup(self)
        self.theme_actions = {}
        for t in THEMES:
            a = QAction(THEME_LABELS[t], self, checkable=True)
            a.triggered.connect(lambda _=False, t=t: self.apply_theme(t))
            grp.addAction(a)
            m_view.addAction(a)
            self.theme_actions[t] = a
        m_view.addSeparator()
        m_view.addAction(self.act_layout)
        m_lang = m_view.addMenu("Dil / Language")
        lgrp = QActionGroup(self)
        self.lang_actions = {}
        from core.i18n import LANGS
        for code, name in LANGS.items():
            a = QAction(name, self, checkable=True)
            a.triggered.connect(lambda _=False, c=code: self.set_language(c))
            lgrp.addAction(a)
            m_lang.addAction(a)
            self.lang_actions[code] = a
        m_help = mb.addMenu("&Yardım")
        m_help.addAction("Hızlı başlangıç", self._quick_help)
        m_help.addAction("Hakkında", self._about)
        self.operator_name = ""
        self.user_role = ""
        self.set_ui_mode(load_ui_value(self.ui_settings_path, "ui_mode", UI_MODE_SIMPLE), save=False)
        self.lang = "tr"
        lang = load_ui_value(self.ui_settings_path, "lang", "tr")
        self.lang_actions.get(lang, self.lang_actions["tr"]).setChecked(True)
        if lang == "en":
            self.set_language("en", save=False)
        last = load_ui_value(self.ui_settings_path, "last_user", "")
        if last and self.workspace.user(last):
            self.set_user(last, self.workspace.user(last)["role"], save=False)

    # ------------------------------------------------------------ v0.16: basit / gelişmiş mod

    def set_ui_mode(self, mode: str, save: bool = True) -> None:
        """Basit mod yalnızca ölçüm akışını gösterir: kamera → canlı ölç → kaydet → PDF.

        Hiçbir özellik silinmez; gelişmiş moda geçince her şey (çalışma alanı, katalog, yapay zekâ,
        simülasyon, kamera özellikleri, görüntü kalitesi, uygunluk paneli) geri gelir.
        """
        mode = UI_MODE_ADVANCED if mode == UI_MODE_ADVANCED else UI_MODE_SIMPLE
        if getattr(self, "user_role", "") == "operator":
            mode = UI_MODE_SIMPLE                     # v0.17: operatör yalnızca basit modu kullanır
        adv = mode == UI_MODE_ADVANCED
        self.ui_mode = mode
        if self.act_advanced.isChecked() != adv:
            self.act_advanced.blockSignals(True)
            self.act_advanced.setChecked(adv)
            self.act_advanced.blockSignals(False)
        for a in self._advanced_only_actions:
            a.setVisible(adv)
        self.menu_ai.menuAction().setVisible(adv)
        self.menu_sim.menuAction().setVisible(adv)
        # sağ panel: Kamera ayrıntıları ve Yapay Zekâ sekmeleri yalnızca gelişmiş modda
        self.tabs.setTabVisible(0, adv)
        self.tabs.setTabVisible(2, adv)
        if not adv and self.tabs.currentIndex() in (0, 2):
            self.tabs.setCurrentIndex(1)
        # ölçüm sekmesi: ayrıntılı ayarlar gizlenir
        for w in (self._roi_label, self.roi_combo, self._rescan_label, self.rescan_spin, self.rescan_button,
                  self.scan_info, self._objects_label, self.objects_list, self.detail_label,
                  self.learn_bg_button, self.clear_bg_button, self.clear_seed_button, self.quality_box,
                  self._scale_note, self._tol_label, self.tol_spin, self._cat_hint, self._cat_note,
                  self.conformity_panel, self.diameter_label, self.vblock_box):
            w.setVisible(adv)
        # Geçmiş ve Raporlar: basit modda yalnızca geçmiş ve geçmiş grafiği; çalışma alanı ağacı gizli
        simple_ok = (self.history_panel, self.trend_panel)
        for i in range(self.bottom_tabs.count()):
            self.bottom_tabs.setTabVisible(i, adv or self.bottom_tabs.widget(i) in simple_ok)
        if not adv and self.bottom_tabs.currentWidget() not in simple_ok:
            self.bottom_tabs.setCurrentWidget(self.history_panel)
        self.project_panel.setVisible(adv)
        if hasattr(self, "settings_page"):
            self.settings_page.refresh()
        for w in (self.undistort_status, self.ai_status_label, self.ai_time_label, self.size_label, self.sample_status):
            w.setVisible(adv)
        self._update_record_enabled()
        if save:
            save_ui_value(self.ui_settings_path, "ui_mode", mode)
            self.log_event("Arayüz: " + ("gelişmiş mod" if adv else "basit mod"))
            self.workspace.log("ARAYUZ_MODU", "gelişmiş" if adv else "basit")

    def _quick_help(self) -> None:
        QMessageBox.information(self, "Hızlı başlangıç", (
            "Üstteki sekmeler programın sayfalarıdır; adım göstergesi sıradaki işi söyler.\n\n"
            "1. 📷 Ölçüm: kamerayı seçip Aç'a basın (Ana Sayfa'daki 'Kablo çapını ölç' bunu tek tıkla yapar).\n"
            "2. Canlı analizi açın (F5); kabloyu sarı çerçeveye koyun. Gerekirse görüntüde kabloya tıklayın.\n"
            "3. mm için: Ölçüm sekmesinde çapı bilinen bir pimle ölçek alın veya Kalibrasyon sihirbazını "
            "kullanın. Ölçek yoksa değerler piksel olarak gösterilir.\n"
            "4. Ölçümü kaydedin (Ctrl+M). Tahmini kablo ölçümün altında yazar.\n"
            "5. 📈 Geçmiş ve Raporlar: kayıtlar, grafik, PDF/Excel rapor.\n\n"
            "🔬 Analiz: sargı ve uç kesit · 📚 Katalog: ara, süz, ekle/düzenle/sil · ⚡ Hat Hesabı: kablo kesiti · "
            "⚙ Ayarlar: tema, dil, mod, kalibrasyon, kullanıcı. Yapay zekâ ve üretim için Gelişmiş mod (Ctrl+G)."))

    def _sync_live_action(self, on: bool) -> None:
        if self.act_live.isChecked() != on:
            self.act_live.blockSignals(True)
            self.act_live.setChecked(on)
            self.act_live.blockSignals(False)

    def apply_theme(self, theme: str, save: bool = True) -> None:
        app = QApplication.instance()
        if app is not None:
            self.theme = apply_theme(app, theme)
        else:
            self.theme = theme
        if hasattr(self, "theme_actions") and self.theme in self.theme_actions:
            self.theme_actions[self.theme].setChecked(True)
        if save:
            try:
                save_theme(self.ui_settings_path, self.theme)
            except OSError as exc:
                log.warning("Tema kaydedilemedi: %s", exc)

    def toggle_theme(self) -> None:
        self.apply_theme("light" if self.theme == "dark" else "dark")

    def _about(self) -> None:
        QMessageBox.about(
            self, "Hakkında",
            f"<b>{SOFTWARE_NAME} {SOFTWARE_VERSION}</b><br>Kablo dış çapı ve yuvarlak nesne ölçümü, kaynaklı "
            "kablo kataloğu ile karşılaştırma, AI nesne doğrulayıcı ve numune tabanlı doğrulama.<br><br>"
            "Ölçek doğrulanmış kalibrasyon olmadan mm değerleri TAHMİNİDİR. Katalog skoru olasılık değildir.")

    def _catalog_items(self) -> list[tuple[str, str]]:
        if self.catalog is None:
            return []
        return [(e.id, e.designation) for e in sorted(self.catalog.entries, key=lambda e: e.designation)]

    def _build_measure_tab(self) -> QWidget:
        # --- canlı analiz
        self.live_check = QCheckBox("Canlı çap analizi (sarı çerçeve içinde)")
        self.roi_combo = QComboBox()
        for label, frac in (("%30", 0.3), ("%50", 0.5), ("%70", 0.7), ("%90", 0.9), ("%100 (tüm kare)", 1.0)):
            self.roi_combo.addItem(label, frac)
        self.roi_combo.setCurrentIndex(3)   # %90
        self.diameter_label = QLabel("—")
        self.diameter_label.setProperty("role", "value")
        self.diameter_label.setWordWrap(True)
        self.detail_label = QLabel("")
        self.detail_label.setWordWrap(True)
        live_box = QGroupBox("Canlı Çap Analizi")
        g = QGridLayout(live_box)
        g.addWidget(self.live_check, 0, 0, 1, 2)
        self._roi_label = QLabel("Çerçeve boyutu:")
        g.addWidget(self._roi_label, 1, 0)
        g.addWidget(self.roi_combo, 1, 1)
        self.rescan_spin = QDoubleSpinBox()
        self.rescan_spin.setRange(0.5, 30.0)
        self.rescan_spin.setDecimals(1)
        self.rescan_spin.setValue(2.0)
        self.rescan_spin.setSuffix(" sn")
        self.rescan_button = QPushButton("Şimdi yeniden tara")
        self.scan_info = QLabel("")
        self.objects_list = QListWidget()
        self.objects_list.setMaximumHeight(110)
        self.record_button = QPushButton("Ölçümü kaydet")
        self.record_button.setToolTip("Canlı sonucu ve tam çözünürlüklü kareyi etkin numuneye kaydeder "
                                      "(basit modda numune otomatik açılır)")
        self.record_button.setEnabled(False)
        self._rescan_label = QLabel("Yeni nesne taraması her:")
        self._objects_label = QLabel("Bulunan yuvarlak nesneler:")
        g.addWidget(self._rescan_label, 2, 0)
        g.addWidget(self.rescan_spin, 2, 1)
        g.addWidget(self.rescan_button, 3, 0)
        g.addWidget(self.scan_info, 3, 1)
        g.addWidget(self.diameter_label, 4, 0, 1, 2)
        g.addWidget(self._objects_label, 5, 0, 1, 2)
        g.addWidget(self.objects_list, 6, 0, 1, 2)
        g.addWidget(self.detail_label, 7, 0, 1, 2)
        g.addWidget(self.record_button, 8, 0, 1, 2)
        # v0.17: iki yönlü ölçüm (0° / 90°)
        from measurement.two_direction import TwoDirectionMeasurement
        self.two_dir = TwoDirectionMeasurement()
        self.two_dir_button = QPushButton("İki yönlü ölç: 0° al")
        self.two_dir_button.setToolTip("Kabloyu ölçün (0°), sonra kendi ekseni etrafında 90° döndürüp yeniden "
                                       "basın. Ortalama çap ve ovalite bir sonraki kayda eklenir.")
        self.two_dir_reset = QPushButton("Sıfırla")
        self.two_dir_label = QLabel("")
        self.two_dir_label.setWordWrap(True)
        g.addWidget(self.two_dir_button, 12, 0)
        g.addWidget(self.two_dir_reset, 12, 1)
        g.addWidget(self.two_dir_label, 13, 0, 1, 2)
        # v0.17: numune etiketini (QR / barkod) okuyup numuneyi aç
        self.read_label_button = QPushButton("Numune etiketini oku (QR / barkod)")
        self.read_label_button.setToolTip("Makara/numune etiketini kameraya gösterin: okunan kodla numune açılır "
                                          "(yoksa oluşturulur), sonraki kayıtlar bu numuneye gider.")
        self.read_label_button.clicked.connect(self.on_read_label)
        g.addWidget(self.read_label_button, 14, 0, 1, 2)
        self.two_dir_button.clicked.connect(self.on_two_direction)
        self.two_dir_reset.clicked.connect(self.reset_two_direction)
        # v0.8: kabloyu bulmayı sağlamlaştırma
        self.learn_bg_button = QPushButton("Zemini öğren (kablo yokken)")
        self.learn_bg_button.setToolTip("Kabloyu görüntüden çıkarın ve basın: 8 karenin ortalaması zemin olarak "
                                        "saklanır, sonra yalnızca zeminden farklı bölge aranır.")
        self.clear_bg_button = QPushButton("Zemini sil")
        self.clear_seed_button = QPushButton("Seçimi kaldır")
        self.locator_label = QLabel("Görüntüde kabloya tıklayın (sağ tık: seçimi kaldır). Zemin: yok")
        self.locator_label.setWordWrap(True)
        g.addWidget(self.learn_bg_button, 9, 0)
        g.addWidget(self.clear_bg_button, 9, 1)
        g.addWidget(self.clear_seed_button, 10, 0)
        g.addWidget(self.locator_label, 11, 0, 1, 2)
        self.seed_point = None
        self.background_text = "yok"

        # --- görüntü kalitesi ve kare ortalama
        self.quality_label = QLabel("Kamera açılınca odak ve ışık burada değerlendirilir.")
        self.quality_label.setWordWrap(True)
        self.avg_spin = QSpinBox()
        self.avg_spin.setRange(1, 16)
        try:
            self.avg_spin.setValue(int(load_ui_value(self.ui_settings_path, "capture_average", 1)))
        except (TypeError, ValueError):
            self.avg_spin.setValue(1)
        self.avg_spin.setSuffix(" kare")
        self.avg_spin.setToolTip("Yakalamada son N kare ortalanır (sabit sahnede gürültü ≈ √N azalır). "
                                 "Hareket eden kareler ortalamaya alınmaz.")
        q_note = QLabel("Kenar genişliği bir göstergedir (odak/hareket), ölçüm belirsizliğine katılmaz.")
        q_note.setWordWrap(True)
        q_note.setProperty("role", "muted")
        quality_box = QGroupBox("Görüntü Kalitesi")
        qg = QGridLayout(quality_box)
        qg.addWidget(self.quality_label, 0, 0, 1, 2)
        qg.addWidget(QLabel("Yakalamada ortalama:"), 1, 0)
        qg.addWidget(self.avg_spin, 1, 1)
        qg.addWidget(q_note, 2, 0, 1, 2)

        # --- hızlı ölçek
        self.ref_spin = QDoubleSpinBox()
        self.ref_spin.setRange(0.10, 200.0)
        self.ref_spin.setDecimals(3)
        self.ref_spin.setValue(8.0)
        self.ref_spin.setSuffix(" mm")
        self.scale_button = QPushButton("Ölçeği bu referansla al")
        self.clear_scale_button = QPushButton("Ölçeği sil")
        self.scale_label = QLabel("Ölçek yok — çap yalnızca piksel olarak gösterilir.")
        self.scale_label.setWordWrap(True)
        scale_box = QGroupBox("Hızlı Ölçek (tahmini mm)")
        sg = QGridLayout(scale_box)
        sg.addWidget(QLabel("Referans gerçek çapı:"), 0, 0)
        sg.addWidget(self.ref_spin, 0, 1)
        sg.addWidget(self.scale_button, 1, 0)
        sg.addWidget(self.clear_scale_button, 1, 1)
        sg.addWidget(self.scale_label, 2, 0, 1, 2)
        self._scale_note = _muted(
            "Çapı bilinen bir pim veya kabloyu (kumpasla ölçülmüş) çerçeveye, ölçülecek kabloyla aynı yere ve "
            "aynı yüksekliğe koyun, gerçek çapını girin ve ölçeği alın. Bu tek noktalı ölçek doğrulanmış "
            "kalibrasyon değildir; mm sonuçlar TAHMİNİ olarak işaretlenir. Kamera, mesafe veya odak değişirse "
            "ölçeği yeniden alın.")
        sg.addWidget(self._scale_note, 3, 0, 1, 2)
        self.calib_button = QPushButton("Kalibrasyon sihirbazı…")
        self.calib_button.setToolTip("Mercek düzeltmesi (satranç tahtası) + pim regresyonu D = a·px + b")
        self.calib_button.clicked.connect(lambda: self.open_calibration())
        sg.addWidget(self.calib_button, 4, 0, 1, 2)
        # v0.30: V-blok eksen kayması düzeltmesi (calibration/vblock.py)
        self.vblock_box = QGroupBox("V-blok eksen kayması düzeltmesi")
        self.vblock_box.setCheckable(True)
        self.vblock_box.setChecked(False)
        vf = QFormLayout(self.vblock_box)
        self.vb_angle = QDoubleSpinBox()
        self.vb_angle.setRange(30, 150)
        self.vb_angle.setValue(90)
        self.vb_angle.setSuffix("°")
        self.vb_view = QComboBox()
        self.vb_view.addItem("Kamera V'nin ağzına üstten bakıyor", "TOP")
        self.vb_view.addItem("Kamera yandan bakıyor (düzeltme gerekmez)", "SIDE")
        self.vb_z0 = QDoubleSpinBox()
        self.vb_z0.setRange(0, 5000)
        self.vb_z0.setSpecialValueText("girilmedi")
        self.vb_z0.setSuffix(" mm")
        self.vb_zu = QDoubleSpinBox()
        self.vb_zu.setRange(0, 100)
        self.vb_zu.setDecimals(1)
        self.vb_zu.setSpecialValueText("bilinmiyor")
        self.vb_zu.setSuffix(" mm")
        self.vb_ref = QDoubleSpinBox()
        self.vb_ref.setRange(0, 100)
        self.vb_ref.setDecimals(3)
        self.vb_ref.setSpecialValueText("ölçekten")
        self.vb_ref.setSuffix(" mm")
        vf.addRow("V açısı:", self.vb_angle)
        vf.addRow("Kamera yönü:", self.vb_view)
        vf.addRow("Kamera → pim ekseni Z0:", self.vb_z0)
        vf.addRow("Z0 belirsizliği (k=1):", self.vb_zu)
        vf.addRow("Referans pim çapı:", self.vb_ref)
        vf.addRow(_muted("Δz = (D − D_pim)/2 · 1/sin(θ/2); 90° V-blokta Δr·√2. Farklı çaplı pimlerle aynı V-blokta "
                         "alınmış pim regresyonunda etki zaten dahildir, iki kez uygulanmaz."))
        self.vblock_box.toggled.connect(lambda _: self._send_scale())
        for w in (self.vb_angle, self.vb_z0, self.vb_zu, self.vb_ref):
            w.valueChanged.connect(lambda _: self._send_scale())
        self.vb_view.currentIndexChanged.connect(lambda _: self._send_scale())
        sg.addWidget(self.vblock_box, 5, 0, 1, 2)

        # --- katalog
        self.expected_combo = QComboBox()
        self.expected_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.expected_combo.setMinimumContentsLength(18)
        self._fill_expected_combo()
        self.tol_spin = QDoubleSpinBox()
        self.tol_spin.setRange(0.0, 5.0)
        self.tol_spin.setDecimals(2)
        self.tol_spin.setSingleStep(0.05)
        self.tol_spin.setValue(0.10)
        self.tol_spin.setSuffix(" mm")
        self.catalog_label = QLabel("Katalogda uygun kabloyu bulmak için mm ölçek gerekir: çapı bilinen bir "
                                    "pimle 'Ölçeği bu referansla al' veya Kalibrasyon sihirbazı.")
        self.catalog_label.setWordWrap(True)
        self.catalog_label.setStyleSheet("font-weight: bold;")
        cat_box = QGroupBox("Kablo Kataloğu ile Doğrulama")
        cg = QGridLayout(cat_box)
        cg.addWidget(QLabel("Beklenen kablo:"), 0, 0)
        cg.addWidget(self.expected_combo, 0, 1)
        self._tol_label = QLabel("Ek tolerans:")
        cg.addWidget(self._tol_label, 1, 0)
        cg.addWidget(self.tol_spin, 1, 1)
        cg.addWidget(self.catalog_label, 2, 0, 1, 2)
        # v0.16.1: ölçülen çapa (ve uç kesitte sayılan damar sayısına) uyan kablolar burada listelenir
        self.match_title = QLabel("Uygun kablolar (katalog):")
        self.match_list = QListWidget()
        self.match_list.setMaximumHeight(170)
        self.match_list.setWordWrap(True)
        self.match_list.setResizeMode(QListWidget.Adjust)
        self.match_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.match_list.setToolTip("Çift tık: bu kabloyu beklenen kablo olarak seç. Skor yalnızca dış çap "
                                   "tutarlılığıdır; olasılık değildir.")
        self.match_list.itemDoubleClicked.connect(
            lambda it: self.select_expected(it.data(Qt.UserRole)) if it.data(Qt.UserRole) else None)
        self._match_ids: tuple = ()
        cg.addWidget(self.match_title, 5, 0, 1, 2)
        cg.addWidget(self.match_list, 6, 0, 1, 2)
        self._cat_hint = QLabel("Uyan tiplerin tamamı alttaki Kablo Kataloğu tablosunda yeşil/sarı "
                                "işaretlenir.")
        cg.addWidget(self._cat_hint, 3, 0, 1, 2)
        self._cat_note = _muted(
            ("Katalog: " + self.catalog.name + f" ({len(self.catalog.entries)} kaynaklı kayıt). "
             "Yalnızca üretici belgesinden aktarılan veriler; katalog eksiktir. "
             "Dış çap eşleşmesi kablo tipini kanıtlamaz.")
            if self.catalog is not None else "Katalog yüklenemedi.")
        cg.addWidget(self._cat_note, 4, 0, 1, 2)

        # v0.28: ölçülen çapa göre tahmini kablo (basit modda da görünür)
        from measurement.cable_estimate import EstimateTracker
        self.estimate_tracker = EstimateTracker(stable_after=3)
        self.last_estimate = None
        self.est_title = QLabel("Tahmini kablo: —")
        self.est_title.setWordWrap(True)
        self.est_title.setStyleSheet("font-size: 15pt; font-weight: bold;")
        self.est_detail = QLabel("Canlı çap ölçümünü açın; mm ölçek varsa ölçülen dış çapa uyan kablo burada "
                                 "gösterilir.")
        self.est_detail.setWordWrap(True)
        self.family_filter_combo = QComboBox()
        self.family_filter_combo.setToolTip("Tahmini yalnızca seçilen kablo ailesinde ara (ör. yalnızca NYM).")
        self._fill_family_filter()
        self.family_filter_combo.currentIndexChanged.connect(lambda _: self._update_catalog_check())
        est_box = QGroupBox("Tahmini Kablo (ölçülen dış çapa göre)")
        eg = QGridLayout(est_box)
        eg.addWidget(self.est_title, 0, 0, 1, 2)
        eg.addWidget(self.est_detail, 1, 0, 1, 2)
        eg.addWidget(QLabel("Aile süzgeci:"), 2, 0)
        eg.addWidget(self.family_filter_combo, 2, 1)
        # v0.30: tesisat özeti (rakor + bükülme yarıçapı) ve hat hesabına aktarım
        self.install_label = QLabel("")
        self.install_label.setWordWrap(True)
        self.install_label.setProperty("role", "muted")
        self.send_line_button = QPushButton("⚡ Hat hesabına gönder")
        self.send_line_button.setToolTip("Tahmini kablonun ailesi, damar sayısı, iletkeni ve ölçülen çap Hat Hesabı "
                                         "sayfasına aktarılır (kesit katalog tahminidir).")
        self.send_line_button.setEnabled(False)
        self.send_line_button.clicked.connect(self.send_to_line_sizing)
        eg.addWidget(self.install_label, 3, 0, 1, 2)
        eg.addWidget(self.send_line_button, 4, 0, 1, 2)
        self.est_box = est_box
        self.live_box, self.quality_box, self.scale_box, self.cat_box = live_box, quality_box, scale_box, cat_box
        tab = QWidget()
        v = QVBoxLayout(tab)
        v.addWidget(live_box)
        v.addWidget(scale_box)
        v.addWidget(quality_box)
        v.addStretch(1)
        self.conformity_panel = ConformityPanel()
        self.conformity_panel.on_log = self.log_event
        self.conformity_panel.gate_provider = self.calibration_gate
        self.conformity_panel.rules_provider = self.qc_rules
        # v0.32: Ölçüm sayfası üç sütun (sol: kamera/ölçek, orta: canlı görüntü, sağ: sonuçlar)
        self.result_column = QWidget()
        self.result_column.setObjectName("resultColumn")
        rc = QVBoxLayout(self.result_column)
        rc.setContentsMargins(4, 4, 4, 4)
        rc_title = QLabel("Sonuçlar")
        rc_title.setProperty("role", "section")
        rc.addWidget(rc_title)
        rc.addWidget(self.conformity_panel)     # GEÇ / KAL en üstte
        rc.addWidget(est_box)                   # v0.28: tahmini kablo + v0.30 rakor/bükme
        rc.addWidget(cat_box)                   # uygun katalog kayıtları
        rc.addStretch(1)

        self.live_check.toggled.connect(self.on_live_toggled)
        self.roi_combo.currentIndexChanged.connect(self.on_roi_changed)
        self.scale_button.clicked.connect(self.on_take_scale)
        self.clear_scale_button.clicked.connect(self.on_clear_scale)
        self.expected_combo.currentIndexChanged.connect(lambda _: self._update_catalog_check())
        self.expected_combo.currentIndexChanged.connect(lambda _: self._update_conformity_product())
        self.expected_combo.currentIndexChanged.connect(
            lambda _: hasattr(self, "production_panel") and self.production_panel.refresh_spec())
        self.tol_spin.valueChanged.connect(lambda _: self._update_catalog_check())
        self.rescan_spin.valueChanged.connect(self.controller.set_rescan_interval)
        self.avg_spin.valueChanged.connect(self.on_average_changed)
        self.controller.set_frame_average(self.avg_spin.value())
        self.rescan_button.clicked.connect(self.on_rescan)
        self.record_button.clicked.connect(self.on_record_measurement)
        self.scale_button.setEnabled(False)
        self.clear_scale_button.setEnabled(False)
        return _scroll(tab)

    # ------------------------------------------------------ çalışma alanı

    def on_active_changed(self, sample_id, session_id) -> None:
        self.history_panel.set_sample(sample_id)
        if self.trend_panel is not None:
            self.trend_panel.set_sample(sample_id)
        self._update_sample_status()
        self._update_record_enabled()

    def _update_sample_status(self) -> None:
        self.sample_status.setText("Numune: " + self.project_panel.active_text())

    def _update_record_enabled(self) -> None:
        has_sample = self.project_panel.active_sample is not None or getattr(self, "ui_mode", "") == UI_MODE_SIMPLE
        ok = (has_sample and self.live_check.isChecked()
              and self.last_result is not None and self.state == UiState.OPEN)
        self.record_button.setEnabled(ok)
        if hasattr(self, "act_record"):
            self.act_record.setEnabled(ok)

    def on_record_measurement(self) -> None:
        """Canlı sonucu kaydeder: tam çözünürlüklü kare yakalanır, PNG + veritabanı kaydı yazılır."""
        if self.project_panel.active_sample is None and getattr(self, "ui_mode", "") == UI_MODE_SIMPLE:
            self._ensure_quick_sample()
        if self.project_panel.active_sample is None:
            self.on_error("NO_SAMPLE", "Ölçümü kaydetmek için önce bir numune seçin veya oluşturun.")
            return
        if self.last_result is None or not self.live_check.isChecked():
            self.on_error("NO_MEASUREMENT", "Kaydedilecek canlı ölçüm yok; canlı çap analizini açın.")
            return
        ws = getattr(self, "workshop", None)
        has_anomaly = ws is not None and ws.anomaly_record_for(self.captured_frame) is not None
        if (self.analysis_panel.results or has_anomaly) and self.captured_frame is not None:
            # yakalanan karede analiz / anomali yapılmış: o kare ve sonuçlar birlikte kaydedilir
            self._finish_record()
            return
        self._pending_record = True
        self.controller.capture()

    def _expected_spec(self):
        from measurement.production import Spec
        eid = self.expected_combo.currentData() if hasattr(self, "expected_combo") else None
        e = self.catalog.get(eid) if (eid and self.catalog is not None) else None
        if e is None:
            return None
        return Spec(e.outer_diameter_min_mm, e.outer_diameter_max_mm, e.designation)

    def _auto_record(self) -> None:
        if self.state != UiState.OPEN or self._pending_record:
            return
        self._auto_recording = True
        self.on_record_measurement()

    def on_two_direction(self) -> None:
        r = self.last_result
        if r is None or not self.live_check.isChecked():
            self.on_error("NO_MEASUREMENT", "İki yönlü ölçüm için canlı çap analizini açın.")
            return
        mm = r.diameter_mm
        try:
            if self.two_dir.complete:
                self.two_dir.reset()
            if mm.value is not None:
                self.two_dir.add(mm.value, "mm", mm.expanded_uncertainty, mm.calibration_id)
            else:
                self.two_dir.add(r.diameter_px.value, "px", r.diameter_px.expanded_uncertainty, None)
        except ValueError as exc:
            self.on_error("TWO_DIRECTION", str(exc))
            return
        self._update_two_direction_ui()

    def reset_two_direction(self) -> None:
        self.two_dir.reset()
        self._update_two_direction_ui()

    def _update_two_direction_ui(self) -> None:
        nxt = self.two_dir.next_angle
        self.two_dir_button.setText("İki yönlü ölç: " + (f"{nxt}° al" if nxt is not None else "yeniden başlat"))
        if not self.two_dir.readings:
            self.two_dir_label.setText("")
        elif self.two_dir.complete:
            self.two_dir_label.setText(self.two_dir.summary_tr() + " — bir sonraki kayda eklenecek.")
        else:
            self.two_dir_label.setText(self.two_dir.summary_tr() + ". Kabloyu 90° döndürüp yeniden basın.")

    def on_read_label(self) -> str | None:
        """Son kareden QR / barkod okur ve numuneyi etkinleştirir. Dönen: numune kodu (okunamadıysa None)."""
        from core.code_reader import read_codes, sample_code_from
        frame = self._last_frame if self._last_frame is not None else self.captured_frame
        if frame is None:
            self.on_error("NO_FRAME", "Etiket okumak için kamerayı açın.")
            return None
        codes = read_codes(frame)
        if not codes:
            self.on_error("NO_CODE", "Görüntüde QR kod veya barkod bulunamadı. Etiketi kameraya yaklaştırın, "
                                     "düz ve iyi aydınlatılmış tutun.")
            return None
        code = sample_code_from(codes[0].text)
        for smp in self.workspace.samples():
            if smp.get("code") == code:
                self.project_panel.set_active(int(smp["id"]), None)
                break
        else:
            self.project_panel.add_sample(code, catalog_id=self.expected_combo.currentData() or None,
                                          notes=f"Etiketten okundu ({codes[0].kind}): {codes[0].text[:200]}")
        self.log_event(f"Etiket okundu ({codes[0].kind}): {code} — etkin numune")
        self._hide_banner()
        self.statusBar().showMessage(f"Numune: {code}", 5000)
        self._update_sample_status()
        return code

    def _ensure_quick_sample(self) -> None:
        """Basit mod: numune seçilmemişse günün "Hızlı ölçüm" numunesi açılır (yoksa oluşturulur)."""
        import datetime as _dt
        code = "Hızlı ölçüm " + _dt.date.today().strftime("%d.%m.%Y")
        for smp in self.workspace.samples():
            if smp.get("code") == code:
                self.project_panel.set_active(int(smp["id"]), None)
                return
        cat = self.expected_combo.currentData() if hasattr(self, "expected_combo") else None
        self.project_panel.add_sample(code, catalog_id=cat or None)
        self.log_event(f"Numune oluşturuldu: {code}")

    def _finish_record(self) -> int | None:
        self._pending_record = False
        cam = str((self.captured_metadata or {}).get("camera", {}).get("camera_id", ""))
        session_id = self.project_panel.ensure_session(camera=cam)
        if session_id is None:
            return None
        live = dict((self.captured_metadata or {}).get("live_analysis") or (
            self.last_result.as_dict() if self.last_result is not None else {}))
        meta = self.captured_metadata or {}
        if meta.get("quality"):
            live["capture_quality"] = meta["quality"]
        if meta.get("frame_average"):
            live["frame_average"] = meta["frame_average"]
        conf = self.conformity_panel.as_dict()
        if conf:
            live["conformity"] = conf
        ws = getattr(self, "workshop", None)
        anomaly = ws.anomaly_record_for(self.captured_frame) if ws is not None else None
        if anomaly:
            live["anomaly"] = anomaly
        if self.analysis_panel.results:
            live["analyses"] = {k: dict(v) for k, v in self.analysis_panel.results.items()}
        # v0.17: iki yönlü ölçüm, üretim kararı, kullanıcı
        if self.two_dir.complete:
            live["two_direction"] = self.two_dir.result()
            self.reset_two_direction()
        prod = self.production_panel.as_dict()
        if prod:
            live["production"] = prod
            if not getattr(self, "_auto_recording", False) and prod.get("qc_status"):
                from quality_control.qc import QcStatus
                self.production_panel.count_manual(QcStatus(prod["qc_status"]))
        self._auto_recording = False
        if self.current_operator():
            live["operator"] = self.current_operator()
        sample = self.workspace.sample(self.project_panel.active_sample) or {}
        code = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sample.get("code", "numune"))
        path = None
        try:
            path = self.captures_dir / code / f"{code}_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3]
            path = save_png(path.with_suffix(".png"), self.captured_frame,
                            metadata={"live_analysis": live, "catalog_check": self.captured_catalog_check,
                                      "sample": sample.get("code"), "session_id": session_id})
        except ImageSaveError as exc:
            self.log_event(f"Ölçüm görüntüsü kaydedilemedi: {exc.message_tr}")
            path = None
        if path is not None:
            for kind, ov in self.analysis_panel.overlays.items():   # analiz çizimleri (rapor için)
                if kind in live.get("analyses", {}):
                    try:
                        p = save_png(path.with_name(f"{path.stem}_{kind}.png"), ov)
                        live["analyses"][kind]["overlay_path"] = str(p)
                    except ImageSaveError as exc:
                        self.log_event(f"Analiz çizimi kaydedilemedi: {exc.message_tr}")
            if anomaly and ws.anomaly_overlay is not None:
                try:
                    live["anomaly"]["overlay_path"] = str(save_png(path.with_name(f"{path.stem}_anomali.png"),
                                                                   ws.anomaly_overlay))
                except ImageSaveError as exc:
                    self.log_event(f"Anomali çizimi kaydedilemedi: {exc.message_tr}")
        from measurement.multi_cue import Cues, apply_to_check_dict
        cc = apply_to_check_dict(self.captured_catalog_check, self.catalog, Cues.from_analyses(live.get("analyses")))
        mid = self.workspace.add_measurement(session_id, live, cc,
                                             str(path) if path else None)
        self.last_measurement_id = mid
        self.update_steps()
        self.project_panel.reload()
        self.history_panel.reload()
        mm = (live.get("diameter_mm") or {}).get("value")
        px = (live.get("diameter_px") or {}).get("value")
        self.log_event(f"Ölçüm {mid} kaydedildi ({self.project_panel.active_text()}): "
                       + (f"{format_number(mm, 3)} mm" if mm is not None else
                          f"{format_number(px, 1)} px (mm ölçek yok)" if px is not None else "değer yok"))
        self.statusBar().showMessage(f"Ölçüm {mid} kaydedildi", 4000)
        return mid

    def _frame_for_labeling(self):
        sid = self.project_panel.active_sample
        s = self.workspace.sample(sid) if sid else None
        return (self.captured_frame, self.project_panel.active_text(), s["code"] if s else None,
                f"S{self.project_panel.active_session}" if self.project_panel.active_session else None)

    def _show_saved_image(self, path: str) -> None:
        from core.image_io import load_image

        try:
            img = load_image(path)
        except Exception as exc:
            self.log_event(f"Görüntü açılamadı: {exc}")
            return
        self.capture_view.show_frame(img)
        self.capture_info.setText(f"Kayıtlı ölçüm görüntüsü: {path}")
        self.show_page("analysis")           # v0.29: yakalanan/kayıtlı kare Analiz sayfasında

    QUALITY_COLORS = {"İYİ": "#2e7d32", "UYARI": "#b26a00", "KÖTÜ": "#c62828"}

    def on_quality(self, q) -> None:
        self.last_quality = q
        text = f"Kalite: {q.level}" + (f" · kenar {q.edge_width_px:.1f} px" if q.edge_width_px is not None else "")
        if self.quality_status.text() != text:
            self.quality_status.setText(text)
            self.quality_status.setStyleSheet(f"color: {self.QUALITY_COLORS.get(q.level, '')}; font-weight: bold;")
            self.quality_status.setToolTip("\n".join(q.warnings) or "Odak ve ışık uygun görünüyor")
        detail = q.summary_tr() + "".join(f"\n• {w}" for w in q.warnings)
        if self.quality_label.text() != detail:
            self.quality_label.setText(detail)

    def on_average_changed(self, n: int) -> None:
        self.controller.set_frame_average(n)
        save_ui_value(self.ui_settings_path, "capture_average", int(n))

    def open_batch(self):
        """Toplu analiz penceresi (modsuz; canlı kamera çalışmaya devam eder)."""
        from interface.batch_dialog import BatchDialog

        if getattr(self, "batch_dialog", None) is None:
            self.batch_dialog = BatchDialog(
                scale_provider=lambda: {self.scale.kind.value: self.scale} if self.scale is not None else {},
                catalog_provider=lambda: self.catalog, out_dir=self.captures_dir.parent, parent=self)
            self.batch_dialog.log.connect(self.log_event)
        self.batch_dialog.use_scale.setEnabled(self.scale is not None)
        self.batch_dialog.show()
        self.batch_dialog.raise_()
        return self.batch_dialog

    def open_simulation(self):
        """Simülasyon penceresi (modsuz). Sonuçları SİMÜLASYON olarak etiketlenir, ölçüm kaydına yazılmaz."""
        from interface.simulation_dialog import SimulationDialog

        if getattr(self, "simulation_dialog", None) is None:
            self.simulation_dialog = SimulationDialog(out_dir=self.captures_dir.parent, parent=self)
            self.simulation_dialog.log.connect(self.log_event)
        self.simulation_dialog.show()
        self.simulation_dialog.raise_()
        return self.simulation_dialog

    # ------------------------------------------------- model atölyesi (v0.14)

    def open_workshop(self):
        """Veri seti / eğitim / model kaydı / anomali penceresi (modsuz; işler arka planda)."""
        from ai.yolo_runtime import CLS_NAME, model_paths
        from interface.model_workshop import ModelWorkshop

        if getattr(self, "workshop", None) is None:
            res = Path(self.config.paths.results_dir)
            models = Path(self.config.paths.models_dir) if self.config.paths.models_dir else res.parent / "models"
            w = ModelWorkshop(dataset_root=res.parent / "dataset", registry_root=models / "kayit",
                              runs_dir=res / "egitim", anomaly_dir=models / "anomali",
                              runtime_cls_path=model_paths(CLS_NAME)[0], parent=self)
            w.frame_provider = lambda: self.captured_frame
            w.overlay_ready.connect(self._show_overlay)
            w.log.connect(self.log_event)
            self.workshop = w
        self.workshop.show()
        self.workshop.raise_()
        return self.workshop

    # ------------------------------------------------- kalibrasyon (v0.14)

    # ------------------------------------------------- v0.17 kullanıcı, denetim izi, SPC

    def set_user(self, name: str, role: str, save: bool = True) -> None:
        self.operator_name = name
        self.user_role = role
        self.workspace.current_user = name
        from workspace.project_db import ROLES
        self.user_status.setText(f"Kullanıcı: {name} ({ROLES.get(role, role)})" if name else "Kullanıcı: —")
        if hasattr(self, "header_user"):
            self.header_user.setText(f"👤 {name} ({ROLES.get(role, role)})" if name else "👤 —")
        op = role == "operator"
        self.act_advanced.setEnabled(not op)
        self.mode_button.setEnabled(not op)
        if op and self.ui_mode != UI_MODE_SIMPLE:
            self.set_ui_mode(UI_MODE_SIMPLE)
        if save:
            save_ui_value(self.ui_settings_path, "last_user", name)
        self.workspace.log("OTURUM", f"{name} ({ROLES.get(role, role)})")
        self.log_event(f"Kullanıcı: {name}")

    def open_user_dialog(self, exec_: bool = True):
        from interface.user_dialog import UserDialog
        dlg = UserDialog(self.workspace, self, current=self.operator_name)
        self.user_dialog = dlg
        if exec_ and dlg.exec_() and dlg.selected:
            self.set_user(*dlg.selected)
        return dlg

    def open_audit(self):
        from interface.user_dialog import AuditDialog
        dlg = AuditDialog(self.workspace, self)
        self.audit_dialog = dlg
        dlg.show()
        return dlg

    def open_line_sizing(self):
        """v0.26: hat hesabı (ayrı sekmeler). v0.29: ana pencerede kendi sayfasında."""
        self.show_page("line_sizing")
        return self.line_sizing_window

    def open_spc(self):
        from interface.spc_dialog import SpcDialog
        dlg = SpcDialog(self.workspace, self.catalog, self)
        self.spc_dialog = dlg
        dlg.show()
        return dlg

    def set_language(self, lang: str, save: bool = True) -> int:
        """v0.17: arayüz dili (tr/en). Sabit metinler hemen değişir; PDF rapor da bu dilde üretilir."""
        from core.i18n import apply_language
        lang = "en" if lang == "en" else "tr"
        if lang == getattr(self, "lang", "tr") and save:
            return 0
        n = apply_language(self, lang)
        self.lang = lang
        self.production_panel.lang = lang
        if lang in self.lang_actions:
            self.lang_actions[lang].setChecked(True)
        if save:
            save_ui_value(self.ui_settings_path, "lang", lang)
            self.log_event(f"Dil: {lang} ({n} metin)")
        return n

    def _learning_roots(self) -> tuple[Path, Path]:
        """(veri seti kökü, model kayıt kökü) — model atölyesiyle aynı klasörler."""
        res = Path(self.config.paths.results_dir)
        models = Path(self.config.paths.models_dir) if self.config.paths.models_dir else res.parent / "models"
        return res.parent / "dataset", models / "kayit"

    def on_correction(self, task: str, predicted: str, corrected: str, score, frame) -> None:
        """v0.17 aktif öğrenme: operatör düzeltmesini etiketli kare olarak veri setine yazar."""
        from dataset_tools import active_learning as al
        root, reg = self._learning_roots()
        sid = self.project_panel.active_sample
        code = str((self.workspace.sample(sid) or {}).get("code", "")) if sid else ""
        ses = self.project_panel.active_session
        try:
            c = al.record_correction(root, frame, task, predicted or None, corrected, score=score,
                                     sample_id=code, session=str(ses or ""), user=self.current_operator(),
                                     camera=self.camera_combo.currentText())
        except (OSError, ValueError) as e:
            self.on_error("CORRECTION_FAILED", f"Düzeltme kaydedilemedi: {e}")
            return
        self.workspace.log("DUZELTME", f"{task}: {predicted or '—'} → {corrected} ({c.image_id})")
        from training.registry import last_training_time
        st = al.status(root, last_training=last_training_time(reg))
        self.analysis_panel.learning_label.setText(f"Kaydedildi: {c.path.name}. {st.text_tr()}")
        self.log_event(f"Aktif öğrenme: {task} {predicted or '—'} → {corrected} ({c.image_id})")
        self.last_learning_status = st

    # ------------------------------------------------- model kartları ve atama (v0.20, Faz 3)

    def _load_model_assignment(self) -> None:
        from ai.assignment import AssignmentError, ModelAssignment, set_active

        try:
            a = ModelAssignment.load(self.model_assignment_path)
        except AssignmentError as exc:
            log.error("%s", exc)
            self._model_assignment_error = str(exc)
            a = ModelAssignment()
        else:
            self._model_assignment_error = None
        set_active(a)
        if a.as_dict() != ModelAssignment().as_dict():
            self.controller.reload_detector()     # analiz iş parçacığı varsayılan atamayla başlamış olabilir

    # ------------------------------------------------------------ Faz 5: kalite kararı
    def _spec_for_sample(self, sample_id):
        """Geçmiş grafiği: numunenin katalog kaydında KAYNAKLI min/maks dış çap varsa sınır çizgisi."""
        from measurement.production import Spec

        smp = self.workspace.sample(sample_id) if sample_id is not None else None
        cid = (smp or {}).get("catalog_id")
        p = self.catalog_db.get(cid) if (cid and self.catalog_db is not None) else None
        if p is None or p["outer_diameter_min_mm"] is None or p["outer_diameter_max_mm"] is None:
            return None
        return Spec(p["outer_diameter_min_mm"], p["outer_diameter_max_mm"], p["cable_name"] or cid)

    def calibration_gate(self):
        """Kalite kararının dayandığı kalibrasyon durumu (GEÇ yalnız doğrulanmış, geçerli kalibrasyonla)."""
        from quality_control.qc import CalibrationGate

        return CalibrationGate.from_scale(getattr(self, "scale", None), getattr(self, "calibration_validity", None))

    def qc_rules(self) -> dict:
        from quality_control.rules import load_rules

        return load_rules(Path(self.config.paths.results_dir))

    def open_qc_rules(self):
        from interface.qc_rules_dialog import QcRulesDialog

        if getattr(self, "qc_rules_dialog", None) is None:
            d = QcRulesDialog(Path(self.config.paths.results_dir), parent=self)
            d.rules_changed.connect(self.conformity_panel.refresh)
            d.log.connect(self.log_event)
            d.log.connect(lambda msg: self.workspace.log("KALITE_KURALI", msg))
            self.qc_rules_dialog = d
        self.qc_rules_dialog.reload()
        self.qc_rules_dialog.show()
        self.qc_rules_dialog.raise_()
        return self.qc_rules_dialog

    def _on_analysis_finished(self, kind: str, ok: bool) -> None:
        if kind == "section":
            self.conformity_panel.set_section(self.analysis_panel.last_section if ok else None)

    def open_model_cards(self):
        from interface.model_cards_dialog import ModelCardsDialog

        if getattr(self, "model_cards_dialog", None) is None:
            d = ModelCardsDialog(self.model_assignment_path, parent=self)
            d.assignment_changed.connect(lambda _a: self.controller.reload_detector())
            d.log.connect(self.log_event)
            d.log.connect(lambda msg: self.workspace.log("MODEL_ATAMA", msg))
            self.model_cards_dialog = d
        if self._model_assignment_error:
            self.model_cards_dialog.status.setText(f"{self._model_assignment_error} — varsayılan atama kullanılıyor.")
        self.model_cards_dialog.refresh()
        self.model_cards_dialog.show()
        self.model_cards_dialog.raise_()
        return self.model_cards_dialog

    def show_learning_status(self, show: bool = True):
        from dataset_tools import active_learning as al
        from training.registry import last_training_time
        root, reg = self._learning_roots()
        st = al.status(root, last_training=last_training_time(reg))
        per = ", ".join(f"{k}: {v}" for k, v in sorted((st.per_label or {}).items())) or "—"
        text = (st.text_tr() + f"\nEtiket dağılımı: {per}\nSon eğitim: {st.last_training or 'yok'}\n\n"
                "Düzeltmeler dataset/raw altında etiketli kayıtlıdır. Yeniden eğitim: Yapay Zekâ → Model atölyesi "
                "(eğitilen model kayıtta ADAY durumundadır; gerçek numunelerle doğrulanana kadar sonuçlar doğrulanmamış sayılır).")
        if show:
            QMessageBox.information(self, "Aktif öğrenme", text)
        return st

    def open_validation(self):
        from interface.validation_dialog import ValidationDialog
        dlg = ValidationDialog(self.workspace, self, operator_provider=self.current_operator,
                               header_provider=self.report_header)
        self.validation_dialog = dlg
        dlg.show()
        return dlg

    def current_operator(self) -> str:
        """Etkin kullanıcı adı (v0.17 kullanıcı girişi; yoksa boş)."""
        return getattr(self, "operator_name", "") or ""

    def branding_path(self) -> Path:
        return Path(self.config.paths.results_dir) / "rapor_sablonu.json"

    def report_header(self):
        """(Branding, dosya yolu): v0.17 kurumsal PDF şablonu (ayarlanmamışsa Branding.configured False)."""
        from reports.branding import Branding
        return Branding.load(self.branding_path()), self.branding_path()

    def open_branding(self):
        from interface.branding_dialog import BrandingDialog
        dlg = BrandingDialog(self.branding_path(), self)
        self.branding_dialog = dlg
        dlg.show()
        return dlg

    def open_calibration(self):
        """Kalibrasyon sihirbazı (modsuz). Kayıtlar ``results/kalibrasyon`` klasöründe."""
        from interface.calibration_dialog import CalibrationDialog

        if self.calibration_dialog is None:
            d = CalibrationDialog(Path(self.config.paths.results_dir) / "kalibrasyon", parent=self)
            d.frame_provider = lambda: self._last_frame
            d.result_provider = lambda: self.last_result
            d.camera_provider = lambda: camera_dict(self._props) if self._props is not None else None
            d.undistort_provider = lambda: self._undistort_source
            d.record_activated.connect(self.activate_calibration)
            d.record_cleared.connect(self.clear_calibration)
            d.undistort_preview.connect(self.on_undistort_preview)
            d.finished.connect(lambda _r: self.on_undistort_preview(None, ""))   # pencere kapanınca önizleme biter
            d.log.connect(self.log_event)
            d.set_active(self.calibration_record.calibration_id if self.calibration_record else None)
            self.calibration_dialog = d
        self.calibration_dialog.show()
        self.calibration_dialog.raise_()
        return self.calibration_dialog

    def open_manual_measure(self):
        """Manuel iki nokta ölçüm penceresi (dondurulmuş kare, kalibrasyon geçerliyse mm)."""
        from interface.manual_measure import ManualMeasureDialog

        if getattr(self, "manual_dialog", None) is None:
            d = ManualMeasureDialog(Path(self.config.paths.results_dir), parent=self)
            d.frame_provider = lambda: self._last_frame
            d.scale_provider = lambda: self.scale
            d.validity_provider = lambda: self.calibration_validity
            d.auto_provider = self._last_auto_measurement
            d.log.connect(self.log_event)
            d.log.connect(lambda msg: self.workspace.log("MANUEL_OLCUM", msg))
            self.manual_dialog = d
        self.manual_dialog.grab_frame()
        self.manual_dialog.show()
        self.manual_dialog.raise_()
        return self.manual_dialog

    def _last_auto_measurement(self):
        """Manuel ölçümün karşılaştırılacağı son otomatik çap (mm varsa mm, yoksa px)."""
        r = getattr(self, "last_result", None)
        if r is None:
            return None
        if r.diameter_mm is not None and r.diameter_mm.value is not None:
            return r.diameter_mm
        return r.diameter_px if r.diameter_px is not None and r.diameter_px.value is not None else None

    def activate_calibration(self, rec: CalibrationRecord) -> bool:
        """Kaydı etkinleştir: kamera uyumu denetlenir; uyumsuzsa mm üretilmez (CALIBRATION_MISMATCH)."""
        if self._props is None:
            self.on_error("NO_CAMERA", "Kalibrasyonu etkinleştirmek için kamerayı açın (kamera ayarları "
                                       "kayıtla karşılaştırılır).")
            return False
        status, diffs = check_match(rec, camera_dict(self._props))
        if diffs:
            self.on_error(status.value, f"{rec.calibration_id} bu kamera durumuyla uyumsuz: " + "; ".join(diffs)
                          + ". Etkinleştirilmedi; mm değeri üretilmez.")
            return False
        from calibration.validity import assess

        validity = assess(rec, camera_dict(self._props), warn_age_days=CALIBRATION_MAX_AGE_DAYS)
        if not validity.mm_allowed:
            self.on_error("CALIBRATION_INVALID", f"{rec.calibration_id} geçersiz: " + "; ".join(validity.reasons)
                          + ". Etkinleştirilmedi; mm değeri üretilmez.")
            return False
        self.calibration_validity = validity
        self.calibration_record = rec
        self.scale = rec.to_scale()
        self.update_steps()
        self._send_scale()
        self._apply_undistorter()
        self.clear_scale_button.setEnabled(True)
        self.scale_label.setText(
            f"Kalibrasyon {rec.calibration_id} ({'yan görünüş' if rec.view == 'SIDE' else 'uç kesit'}): "
            + rec.summary() + ".")
        self.scale_status.setText(f"Ölçek: {rec.calibration_id} "
                                  f"({'pim regresyonu' if rec.regression else 'düzlem kalibrasyonu'})")
        self.log_event(f"Kalibrasyon etkinleştirildi: {rec.calibration_id} ({validity.label_tr})")
        for reason in validity.reasons:
            self.log_event(f"Kalibrasyon notu: {reason}")
        self.workspace.log("KALIBRASYON_ETKIN", rec.calibration_id)
        self._hide_banner()
        age = rec.age_days()
        if age is not None and age > CALIBRATION_MAX_AGE_DAYS:
            msg = (f"{rec.calibration_id} {int(age)} gün önce yapılmış (sınır {CALIBRATION_MAX_AGE_DAYS} gün). "
                   "Pim setiyle yeniden doğrulayın.")
            self.log_event("Uyarı: " + msg)
            self._show_banner(msg, "warning")
        if self.calibration_dialog is not None:
            self.calibration_dialog.set_active(rec.calibration_id)
        return True

    def clear_calibration(self, reason: str = "") -> None:
        had = self.calibration_record is not None
        self.calibration_record = None
        self.calibration_validity = None
        if self.scale is not None and self.scale.is_validated:
            self.scale = None
            self.controller.set_scale(None)
            self.clear_scale_button.setEnabled(False)
            self.scale_label.setText("Ölçek yok — çap yalnızca piksel olarak gösterilir.")
            self.scale_status.setText("Ölçek: yok")
        self._apply_undistorter()
        self.update_steps()
        if self.calibration_dialog is not None:
            self.calibration_dialog.set_active(None)
        if had:
            self.log_event("Kalibrasyon devre dışı bırakıldı" + (f": {reason}" if reason else "."))

    def on_undistort_preview(self, calib, source: str) -> None:
        """Sihirbazda seçilen mercek kalibrasyonunu canlı görüntüye uygula (pimler düzeltilmiş görüntüde ölçülsün)."""
        new = (calib, source) if calib is not None else None
        if new is None and self._undistort_preview is None:
            return
        self._undistort_preview = new
        self._apply_undistorter()

    def _apply_undistorter(self) -> None:
        from calibration.undistort import Undistorter

        und, label = None, "Mercek düzeltmesi: yok"
        if self._undistort_preview is not None:
            calib, src = self._undistort_preview
            und, label = Undistorter(calib, src), f"Mercek düzeltmesi: ÖNİZLEME ({src})"
        elif self.calibration_record is not None and self.calibration_record.intrinsics is not None:
            rec = self.calibration_record
            und, label = Undistorter(rec.intrinsics, rec.calibration_id), f"Mercek düzeltmesi: {rec.calibration_id}"
        source = und.source_id if und is not None else None
        if source != self._undistort_source:
            self.controller.set_undistorter(und)
            self._undistort_source = source
            self.log_event(label)
        self.undistort_status.setText(label)

    def _recheck_calibration(self) -> None:
        """Kamera özellikleri değişince etkin kalibrasyonu yeniden denetle."""
        rec = self.calibration_record
        if rec is None or self._props is None:
            return
        _status, diffs = check_match(rec, camera_dict(self._props))
        if diffs:
            msg = "Kamera ayarları kalibrasyondan farklı: " + "; ".join(diffs)
            self.clear_calibration(msg)
            self._show_banner(msg + ". Kalibrasyon devre dışı bırakıldı; mm değeri üretilmez.", "warning")

    def _expected_cores(self) -> int | None:
        eid = self.expected_combo.currentData()
        e = self.catalog.get(eid) if (eid and self.catalog is not None) else None
        return getattr(e, "core_count", None) if e is not None else None

    def _scale_for(self, kind: str):
        """Analiz için ölçek (mm/px, kimlik, ScaleCalibration); yalnızca aynı görünüşte alınmışsa."""
        if self.scale is not None and self.scale.kind.value == kind:
            return self.scale.mm_per_px, self.scale.calibration_id, self.scale
        return None, None, None

    def _capture_for_analysis(self, kind: str) -> None:
        if self.state != UiState.OPEN:
            self.on_error("NO_CAPTURE", "Analiz için önce kamerayı açıp bir kare yakalayın.")
            return
        self._pending_analysis = kind
        self.controller.capture()

    def _show_overlay(self, image, text: str) -> None:
        self.capture_view.show_frame(image)
        self.capture_info.setText(text)
        self._update_catalog_check()          # v0.16.1: uç kesitteki damar sayısı katalog süzmesine girer

    def on_verifier_changed(self, model, threshold: float) -> None:
        self.controller.set_verifier(model, threshold)
        self.ai_status_label.setText(
            f"AI doğrulayıcı: açık (eşik {threshold:.2f})" if model is not None else "AI doğrulayıcı: kapalı")

    def _connect_controller(self) -> None:
        c = self.controller
        c.cameras_found.connect(self.on_cameras_found)
        c.opened.connect(self.on_opened)
        c.closed.connect(self.on_closed)
        c.frame_ready.connect(self.on_frame)
        c.capture_ready.connect(self.on_capture_ready)
        c.properties_ready.connect(self.on_properties)
        c.error.connect(self.on_error)
        c.disconnected.connect(self.on_disconnected)
        c.analysis_ready.connect(self.on_analysis)
        c.background_status.connect(self.on_background_status)
        self.live_view.image_clicked.connect(self.on_live_clicked)
        self.learn_bg_button.clicked.connect(self.on_learn_background)
        self.clear_bg_button.clicked.connect(self.on_clear_background)
        self.clear_seed_button.clicked.connect(lambda: self.on_live_clicked(0.0, 0.0, 2))
        c.quality_ready.connect(self.on_quality)
        c.fps_updated.connect(lambda fps: self.fps_label.setText(f"Okuma hızı: {fps:.1f} FPS"))
        c.analysis_rate.connect(self.on_analysis_rate)
        c.ai_time.connect(self.on_ai_time)
        c.property_set.connect(self.on_property_set)
        c.reconnecting.connect(self.on_reconnecting)
        c.reconnected.connect(self.on_reconnected)
        c.reconnect_failed.connect(self.on_reconnect_failed)
        self.ai_check.toggled.connect(c.set_ai_enabled)
        c.ai_status.connect(self.on_ai_status)
        self.on_ai_status(c.ai_available, c.ai_message)

    # ------------------------------------------------------------- durum

    def _set_state(self, state: str) -> None:
        self.state = state
        has_camera = self.camera_combo.count() > 0
        is_open = state == UiState.OPEN
        busy = state == UiState.BUSY
        self.scan_button.setEnabled(not busy and not is_open)
        self.camera_combo.setEnabled(not busy and not is_open)
        self.resolution_combo.setEnabled(not busy and not is_open)
        self.open_button.setEnabled(has_camera and not busy and not is_open)
        self.close_button.setEnabled(is_open)
        self.capture_button.setEnabled(is_open)
        self.refresh_props_button.setEnabled(is_open)
        self.probe_res_button.setEnabled(is_open)
        self.freeze_button.setEnabled(is_open)
        if not is_open and self.freeze_button.isChecked():
            self.freeze_button.setChecked(False)
        self.camera_settings.set_camera_open(is_open)
        self.save_button.setEnabled(self.captured_frame is not None and not busy)
        if hasattr(self, "act_scan"):
            self.act_scan.setEnabled(self.scan_button.isEnabled())
            self.act_open.setEnabled(self.open_button.isEnabled())
            self.act_close.setEnabled(is_open)
            self.act_capture.setEnabled(is_open)
            self.act_save.setEnabled(self.save_button.isEnabled())
            self.act_rescan.setEnabled(is_open)
            self.act_label.setEnabled(self.captured_frame is not None)
        self._update_record_enabled()
        self.update_steps()
        text = {
            UiState.IDLE: "Kamera kapalı",
            UiState.BUSY: "İşlem sürüyor…",
            UiState.OPEN: "Canlı görüntü",
            UiState.DISCONNECTED: "Kamera bağlantısı kesildi",
        }[state]
        self.state_label.setText(text)

    def _show_banner(self, text: str, kind: str = "error") -> None:
        colors = {"error": "#8b1a1a", "warning": "#7a5a00", "info": "#1f4e79"}
        self.banner.setStyleSheet(
            f"background-color: {colors[kind]}; color: white; padding: 6px; font-weight: bold;"
        )
        self.banner.setText(text)
        self.banner.setVisible(True)

    def _hide_banner(self) -> None:
        self.banner.setVisible(False)

    def log_event(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {text}")
        log.info(text)

    def _update_folder_label(self) -> None:
        self.folder_label.setText(f"Kayıt klasörü: {self.captures_dir}")

    # ------------------------------------------------------------ eylemler

    def on_scan(self) -> None:
        self._set_state(UiState.BUSY)
        self.log_event("Kameralar taranıyor… (birkaç saniye sürebilir)")
        self.controller.scan()

    def on_open(self) -> None:
        info = self.camera_combo.currentData()
        if info is None:
            return
        # (-1, -1): kameraya çözünürlük ayarı gönderilmez
        w, h = self.resolution_combo.currentData()
        self._hide_banner()
        self._set_state(UiState.BUSY)
        self.log_event(f"{info.display_name} açılıyor…")
        self.controller.open_camera(info.index, info.backend, w, h)

    def on_close(self) -> None:
        self.controller.close_camera()
        if self.state == UiState.DISCONNECTED:       # yeniden bağlanma denemeleri durduruldu
            self._hide_banner()
            self._set_state(UiState.IDLE)
            self.log_event("Yeniden bağlanma durduruldu.")

    def on_capture(self) -> None:
        self.controller.capture()

    def on_save(self) -> Path | None:
        if self.captured_frame is None:
            self.on_error("NO_CAPTURE", "Kaydedilecek yakalanmış görüntü yok.")
            return None
        meta = dict(self.captured_metadata or {})
        if self.captured_catalog_check is not None:
            meta["catalog_check"] = self.captured_catalog_check
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        cam = str(meta.get("camera", {}).get("camera_id", "kamera")).replace(":", "-")
        path = self.captures_dir / f"yakalama_{stamp}_{cam}.png"
        meta["file"] = path.name
        meta["note"] = (
            "Ham kamera karesi. Kalibrasyon uygulanmamıştır; bu görüntüden mm cinsinden "
            "ölçüm yapılamaz."
        )
        try:
            save_png(path, self.captured_frame, metadata=meta)
        except ImageSaveError as exc:
            self.on_error(exc.code, exc.message_tr + (f" ({exc.detail})" if exc.detail else ""))
            return None
        self.last_saved_path = path
        h, w = self.captured_frame.shape[:2]
        self.capture_info.setText(f"{w}×{h} px — kaydedildi: {path.name}")
        self.log_event(f"PNG kaydedildi ve doğrulandı: {path}")
        self.statusBar().showMessage(f"Kaydedildi: {path.name}", 5000)
        return path

    def on_choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Kayıt klasörünü seçin", str(self.captures_dir))
        if folder:
            self.captures_dir = Path(folder)
            self._update_folder_label()

    def on_probe_resolutions(self) -> None:
        self.log_event("Desteklenen çözünürlükler deneniyor; canlı görüntü kısa süre duracak…")
        self.controller.request_properties(True)

    # ---------------------------------------------------- controller olayları

    def on_cameras_found(self, cameras: list[CameraInfo]) -> None:
        self._cameras = list(cameras)
        self.camera_combo.clear()
        for info in cameras:
            size = (
                f" — {info.frame_width}×{info.frame_height}"
                if info.frame_width and info.frame_height
                else ""
            )
            self.camera_combo.addItem(info.display_name + size, info)
        if cameras:
            self.log_event(f"{len(cameras)} kamera bulundu.")
            self._hide_banner()
        else:
            self.log_event("Kamera bulunamadı.")
            self._show_banner(
                "Kamera bulunamadı. Kameranın bağlı olduğunu ve başka bir programın "
                "kullanmadığını kontrol edip yeniden tarayın.",
                "warning",
            )
        self._set_state(UiState.IDLE)
        if cameras and getattr(self, "_live_after_open", False) and self.state != UiState.OPEN:
            self.on_open()

    def on_opened(self, info: CameraInfo, props: CameraProperties) -> None:
        self._set_state(UiState.OPEN)
        self.size_label.setText(f"Kare: {info.frame_width}×{info.frame_height}")
        self.log_event(f"{info.display_name} açıldı ({info.frame_width}×{info.frame_height}).")
        for w in props.warnings:
            self.log_event(f"Uyarı: {w}")
        self.on_properties(props)
        if getattr(self, "_live_after_open", False):
            self._live_after_open = False
            self.live_check.setChecked(True)
        prof, self._pending_profile = self._pending_profile, None
        if prof is not None:
            if (info.index, info.backend) != (prof.camera_index, prof.backend):
                self.log_event(f"Profil '{prof.name}' başka kamera için; ayarları uygulanmadı.")
            else:
                for key, value in prof.properties.items():
                    self.controller.set_property(key, value)
                self.log_event(f"Profil '{prof.name}': {len(prof.properties)} ayar kameraya gönderildi "
                               "(her birinin sonucu ayrıca yazılır).")

    def _try_pending_calibration(self) -> bool:
        """Profille gelen kalibrasyonu, kamera ayarları kayıttakilerle eşleştiğinde etkinleştir."""
        cid = self._pending_calibration_id
        if not cid or self._props is None or self._pending_profile is not None:
            return False
        from calibration.record import list_records

        rec = next((r for r in list_records(Path(self.config.paths.results_dir) / "kalibrasyon")
                    if r.calibration_id == cid), None)
        if rec is None:
            self._pending_calibration_id = None
            self.on_error("CALIBRATION_NOT_FOUND", f"Profildeki kalibrasyon kaydı bulunamadı: {cid}. mm üretilmez.")
            return False
        _st, diffs = check_match(rec, camera_dict(self._props))
        if diffs:
            return False                      # ayarlar henüz oturmadı; sonraki özellik güncellemesinde yeniden denenir
        self._pending_calibration_id = None
        return self.activate_calibration(rec)

    def on_closed(self) -> None:
        self._pending_calibration_id = None
        self._props = None
        self._last_frame = None
        self.live_view.clear_image()
        self.fps_label.setText("FPS: —")
        self.quality_status.setText("Kalite: —")
        self.quality_status.setToolTip("")
        if self.state != UiState.DISCONNECTED:
            self._set_state(UiState.IDLE)
            self.log_event("Kamera kapatıldı.")

    # ------------------------------------------------------- canlı analiz

    def on_live_toggled(self, enabled: bool) -> None:
        self.live_view.roi_fraction = self.roi_combo.currentData() if enabled else None
        self.live_view.overlay = None
        self.last_result = None
        self.controller.set_roi_fraction(self.roi_combo.currentData())
        self.controller.set_live_analysis(enabled)
        if not enabled:
            self.conformity_panel.update_result(None)
            self.diameter_label.setText("—")
            self.readout_label.setText("—")
            self.detail_label.setText("")
            self.live_view.estimate_text = None
            self.estimate_tracker.reset()
            self.last_estimate = None
            self.est_title.setText("Tahmini kablo: —")
        self._update_record_enabled()
        self.log_event("Canlı çap analizi " + ("açıldı." if enabled else "kapatıldı."))

    def on_roi_changed(self, _index: int) -> None:
        frac = self.roi_combo.currentData()
        if self.live_view.roi_fraction is not None:
            self.live_view.roi_fraction = frac
        self.controller.set_roi_fraction(frac)

    def on_analysis(self, result: LiveDiameterResult) -> None:
        if not self.live_check.isChecked():
            return
        self.last_result = result
        self.update_steps()
        self.live_view.overlay = result
        self.diameter_label.setText(diameter_text(result))
        self.readout_label.setText(diameter_text(result))
        lines = [f"Durum: {result.status.message_tr}"]
        if result.kind is not None:
            lines.append(f"Görünüş: {result.kind.label_tr}")
        st = result.stats_px
        if st and "min" in st:
            lines.append(
                f"{int(st['n'])} ölçüm noktası; min {format_number(st['min'], 1)} / maks "
                f"{format_number(st['max'], 1)} / std {format_number(st['std'], 2)} px"
            )
        elif st and "major" in st:
            lines.append(
                f"{int(st['n'])} kenar noktası, kenar desteği %{st['support'] * 100:.0f}; elips "
                f"{format_number(st['major'], 1)} × {format_number(st['minor'], 1)} px, eğiklik ≈ "
                f"{st['tilt_deg']:.0f}°"
            )
        if result.diameter_px.expanded_uncertainty is not None:
            lines.append(
                f"Görüntü içi belirsizlik U (k=2): ± {format_number(result.diameter_px.expanded_uncertainty, 2)} px "
                "(kenar yanlılığı ve ölçek dahil değil)"
            )
        if result.diameter_mm.value is None:
            lines.append(result.diameter_mm.notes[0] if result.diameter_mm.notes else "")
        if getattr(result, "method", None):
            from image_processing.robust_locator import METHOD_LABELS
            lines.append("Bulan yöntem: " + METHOD_LABELS.get(result.method, result.method)
                         + f"; uyuşan: {len(result.votes)}/{len(result.candidates)} ("
                         + ", ".join(METHOD_LABELS.get(v, v) for v in result.votes) + ")")
        tr = getattr(result, "track", None) or {}
        if tr.get("n", 0) >= 2:
            lines.append(f"Takip: son {int(tr['n'])} karede medyan {format_number(tr['median_px'], 1)} px, std "
                         f"{format_number(tr['std_px'], 2)} px" + (" — KARARLI" if tr.get("stable") else ""))
        lines.extend(f"Uyarı: {w}" for w in result.warnings)
        lines.append(f"Analiz süresi: {format_number(result.processing_ms, 1)} ms"
                     + ((" (tam tarama)" if result.full_scan else " (takip)") if result.objects else ""))
        self.detail_label.setText("\n".join(l for l in lines if l))
        if result.next_scan_s is not None:
            self.scan_info.setText(f"Sonraki tarama: {format_number(result.next_scan_s, 1)} sn")
        self._update_objects_list(result)
        self.scale_button.setEnabled(result.diameter_px.value is not None)
        self._update_record_enabled()
        self._update_catalog_check()
        self.conformity_panel.update_result(result)
        self.production_panel.update_result(result)

    def _update_objects_list(self, result: LiveDiameterResult) -> None:
        k = self.scale.mm_per_px if (self.scale is not None and self.scale.kind.value == "ROUND") else None
        texts = []
        for o in result.objects:
            t = f"{o.object_id}: Dış Ø {format_number(o.outer.major, 1)} px"
            if k:
                t += f" ≈ {format_number(o.outer.major * k, 2)} mm"
            if o.inner is not None:
                t += f" | İç Ø {format_number(o.inner.major, 1)} px"
                if k:
                    t += f" ≈ {format_number(o.inner.major * k, 2)} mm"
            t += f" | {o.status.message_tr} | kaynak: {', '.join(o.sources)}"
            texts.append(t)
        if [self.objects_list.item(i).text() for i in range(self.objects_list.count())] != texts:
            self.objects_list.clear()
            self.objects_list.addItems(texts)

    # --- v0.8: tıklayarak seçme ve zemin öğrenme ---------------------------
    def _update_locator_label(self) -> None:
        seed = ("seçili nokta " + f"({self.seed_point[0]:.0f}, {self.seed_point[1]:.0f})"
                if self.seed_point else "seçim yok — kabloya tıklayın")
        self.locator_label.setText(f"Arama: {seed} (sağ tık: kaldır). Zemin: {self.background_text}")

    def on_live_clicked(self, x: float, y: float, button: int) -> None:
        if button == 2:
            if self.seed_point is not None:
                self.seed_point = None
                self.controller.set_seed(None)
                self.log_event("Kablo seçimi kaldırıldı; arama çerçeve merkezinde.")
        else:
            if not self.live_check.isChecked():
                self.live_check.setChecked(True)
            self.seed_point = (x, y)
            self.controller.set_seed(self.seed_point)
            self.log_event(f"Kablo seçildi: ({x:.0f}, {y:.0f}) px; çerçeve bu noktaya taşındı.")
        self._update_locator_label()

    def on_learn_background(self) -> None:
        self.controller.learn_background(8)
        self.log_event("Zemin öğreniliyor: kabloyu görüntüden çıkarın.")

    def on_clear_background(self) -> None:
        self.controller.clear_background()

    def on_background_status(self, ok: bool, message: str) -> None:
        self.background_text = "öğrenildi" if ok else ("öğreniliyor…" if "öğreniliyor" in message else "yok")
        self._update_locator_label()
        self.log_event(message)

    def on_rescan(self) -> None:
        self.controller.rescan_now()
        self.log_event("Yeni nesne taraması istendi.")

    def on_ai_status(self, available: bool, message: str) -> None:
        self.ai_panel.set_yolo_status(available, message)

    def _fill_expected_combo(self) -> None:
        cur = self.expected_combo.currentData()
        self.expected_combo.blockSignals(True)
        self.expected_combo.clear()
        self.expected_combo.addItem("— Beklenen kablo seçilmedi —", None)
        if self.catalog is not None:
            for e in sorted(self.catalog.entries, key=lambda e: e.designation):
                self.expected_combo.addItem(
                    f"{e.designation}  ({format_number(e.outer_diameter_min_mm, 1)}–"
                    f"{format_number(e.outer_diameter_max_mm, 1)} mm)", e.id)
        self.expected_combo.setCurrentIndex(max(self.expected_combo.findData(cur), 0))
        self.expected_combo.blockSignals(False)

    def on_catalog_changed(self) -> None:
        if self.catalog_db is None:
            return
        self.catalog = self.catalog_db.match_catalog()
        self._fill_expected_combo()
        self.catalog_panel.reload(self.catalog)
        self._fill_family_filter()
        self.project_panel.set_catalog_items(self._catalog_items())
        self.log_event(f"Katalog güncellendi: {len(self.catalog.entries)} kaynaklı kayıt")
        self._update_catalog_check()
        self._update_conformity_product(force=True)

    def _on_notification(self, n) -> None:
        self.log_event(n.text)
        idx = self.bottom_tabs.indexOf(self.notification_panel)
        if self.bottom_tabs.currentIndex() != idx:
            self._unread += 1
            self.bottom_tabs.setTabText(idx, f"Bildirimler ({self._unread})")

    def _on_bottom_tab(self, i: int) -> None:
        if i == self.bottom_tabs.indexOf(self.notification_panel):
            self._unread = 0
            self.bottom_tabs.setTabText(i, "Bildirimler")

    def select_expected(self, entry_id: str) -> None:
        i = self.expected_combo.findData(entry_id)
        if i >= 0:
            self.expected_combo.setCurrentIndex(i)
            self.show_page("measure", control_tab=1)

    def on_add_to_dataset(self):
        """Yakalanan kareyi AI önerileriyle (onaysız) veri setine ekler; arayüzde etiketleme penceresi kullanılır."""
        if self.captured_frame is None:
            self.on_error("NO_CAPTURE", "Önce bir görüntü yakalayın.")
            return None
        _, text, code, session = self._frame_for_labeling()
        return self.ai_panel.label_frame(self.captured_frame, sample_code=code, session=session,
                                         sample_text=text, interactive=False)

    def on_take_scale(self) -> None:
        if self.calibration_record is not None:
            self.on_error("CALIBRATION_ACTIVE", "Pim regresyonlu kalibrasyon etkin. Hızlı ölçek almak için önce "
                                                "\"Ölçeği sil\" ile kalibrasyonu devre dışı bırakın.")
            return
        r = self.last_result
        if r is None or r.diameter_px.value is None or r.kind is None:
            self.on_error("NO_MEASUREMENT", "Ölçek almak için çerçevede ölçülmüş bir referans olmalı.")
            return
        ref = self.ref_spin.value()
        self.scale = ScaleCalibration.from_reference(ref, r.diameter_px.value, r.kind)
        self.update_steps()
        self._send_scale()
        self.clear_scale_button.setEnabled(True)
        self.scale_label.setText(
            f"Ölçek: {format_number(self.scale.mm_per_px * 1000, 2)} µm/px "
            f"({r.kind.label_tr}, referans {format_number(ref, 3)} mm = "
            f"{format_number(r.diameter_px.value, 2)} px). Kimlik: {self.scale.calibration_id}. "
            "TAHMİNİ — doğrulanmamış tek nokta ölçek."
        )
        self.scale_status.setText(f"Ölçek: {format_number(self.scale.mm_per_px * 1000, 2)} µm/px (TAHMİNİ)")
        self.log_event(f"Hızlı ölçek alındı: {self.scale.calibration_id}, {self.scale.mm_per_px:.6f} mm/px")

    def vblock_geometry(self):
        """Arayüzdeki V-blok ayarları (kapalıysa None)."""
        if not hasattr(self, "vblock_box") or not self.vblock_box.isChecked():
            return None
        from calibration.vblock import VBlockGeometry
        ref = self.vb_ref.value() or (self.scale.reference_mm if self.scale is not None else None)
        return VBlockGeometry(self.vb_angle.value(), self.vb_view.currentData(), self.vb_z0.value() or None,
                              ref, self.vb_zu.value() or None)

    def effective_scale(self):
        """Denetleyiciye gönderilen ölçek: V-blok ayarı açıksa ``extras['vblock']`` eklenir."""
        if self.scale is None:
            return None
        geom = self.vblock_geometry()
        extras = dict(self.scale.extras or {})
        if geom is None:
            if "vblock" not in extras:
                return self.scale
            extras.pop("vblock")
        else:
            extras["vblock"] = geom.as_dict()
        from dataclasses import replace as _replace
        return _replace(self.scale, extras=extras)

    def _send_scale(self) -> None:
        try:
            eff = self.effective_scale()
        except ValueError as exc:
            self.on_error("VBLOCK", str(exc))
            eff = self.scale
        self.controller.set_scale(eff)

    def measured_cable(self):
        """v0.30: son tahminden hat hesabına aktarılacak kablo (line_sizing.transfer.MeasuredCable) ya da None."""
        from line_sizing.transfer import MATERIAL_FROM_TR, MeasuredCable
        est = self.last_estimate
        if est is None or est.best is None:
            return None
        b = est.best
        mat = None
        if self.catalog_db is not None and b.entry_ids:
            rec = self.catalog_db.get(b.entry_ids[0])
            mat = MATERIAL_FROM_TR.get(rec["conductor_material"]) if rec is not None else None
        return MeasuredCable(b.family, b.core_count, mat, b.cross_section_mm2, est.measured_mm, b.title,
                             est.status.value, est.n_types)

    def send_to_line_sizing(self):
        mc = self.measured_cable()
        if mc is None:
            self.on_error("NO_ESTIMATE", "Hat hesabına göndermek için önce mm ölçekle ölçüp tahmini kablo alın.")
            return None
        self.line_sizing_window.apply_measured(mc)
        self.show_page("line_sizing")
        self.log_event(f"Hat hesabına aktarıldı: {mc.title} (ölçülen {mc.outer_d_mm})")
        return mc

    def on_clear_scale(self) -> None:
        if self.calibration_record is not None:
            self.clear_calibration("kullanıcı ölçeği sildi")
            return
        self.scale = None
        self.update_steps()
        self.controller.set_scale(None)
        self.clear_scale_button.setEnabled(False)
        self.scale_label.setText("Ölçek yok — çap yalnızca piksel olarak gösterilir.")
        self.scale_status.setText("Ölçek: yok")
        self.log_event("Hızlı ölçek silindi.")

    def _update_conformity_product(self, force: bool = False) -> None:
        eid = self.expected_combo.currentData()
        prod = None
        if eid and self.catalog_db is not None:
            try:
                prod = self.catalog_db.get(eid)
            except Exception as exc:          # katalog hatası ölçümü durdurmamalı
                log.error("Ürün okunamadı %s: %s", eid, exc)
        self.conformity_panel.set_product(prod, force=force)

    def _update_catalog_check(self) -> None:
        if self.catalog is None or self.last_result is None:
            return
        res = check_against_catalog(
            self.last_result.diameter_mm, self.catalog,
            expected_id=self.expected_combo.currentData(),
            extra_tolerance_mm=self.tol_spin.value(),
            max_candidates=10_000,
            core_count=self._section_core_count(),
        )
        self.last_catalog_check = res
        self._show_matches(res)
        text = res.summary_tr
        if res.interval_mm:
            text += (f"\nKarşılaştırılan aralık: {format_number(res.interval_mm[0], 2)}–"
                     f"{format_number(res.interval_mm[1], 2)} mm")
        if res.expected is not None and res.expected_in_candidates is not None:
            text += ("\nSeçilen tip aday listesinde: " + ("evet" if res.expected_in_candidates else "hayır"))
        self.catalog_label.setText(text)
        color = {"CONSISTENT": "#2e9e2e", "BORDERLINE": "#c07a00", "INCONSISTENT": "#c03030"}.get(
            res.expected_status.value)
        # v0.16.1: nötr durumda renk verilmez (önceki #222 koyu temada görünmüyordu)
        style = "font-weight: bold;" + (f" color: {color};" if color else "")
        if self.catalog_label.styleSheet() != style:      # stil değişimi pahalıdır
            self.catalog_label.setStyleSheet(style)
        self.catalog_panel.set_check_result(res)
        for n in notifications_for(self.last_result, res):
            self.notifications.publish(n)

    def _fill_family_filter(self) -> None:
        """Aile süzgeci: Tümü + katalogda kaydı olan aileler (kayıt sayısıyla)."""
        combo = self.family_filter_combo
        cur = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Tümü (bütün katalog)", "")
        if self.catalog is not None:
            from collections import Counter
            cnt = Counter(e.family for e in self.catalog.entries)
            for fam in sorted(cnt):
                combo.addItem(f"{fam} ({cnt[fam]} kayıt)", fam)
        i = combo.findData(cur) if cur else 0
        combo.setCurrentIndex(max(i, 0))
        combo.blockSignals(False)

    def _show_estimate(self, res: CatalogCheckResult, ranked) -> None:
        """v0.28: tahmini kablo kutusu ve canlı görüntü üstündeki satır."""
        from measurement.cable_estimate import EstimateStatus, estimate_cable
        fam = self.family_filter_combo.currentData() if hasattr(self, "family_filter_combo") else ""
        est = estimate_cable(res, ranked, family_filter=(fam,) if fam else ())
        self.last_estimate = est
        stable = self.estimate_tracker.update(est)
        title = est.short_text()
        if est.best is not None and not stable:
            title += "  (değişiyor…)"
        self.est_title.setText(title)
        self.est_detail.setText("\n".join(est.detail_lines()))
        color = {EstimateStatus.AYIRT_EDICI: "#2e9e2e", EstimateStatus.BELIRSIZ: "#c07a00",
                 EstimateStatus.KATALOGDA_YOK: "#c03030"}.get(est.status)
        style = "font-size: 15pt; font-weight: bold;" + (f" color: {color};" if color else "")
        if self.est_title.styleSheet() != style:
            self.est_title.setStyleSheet(style)
        self.live_view.estimate_text = title
        self._update_install_summary(est)

    def _update_install_summary(self, est) -> None:
        """v0.30: ölçülen çapa göre rakor ve bükülme yarıçapı özeti (installation.calc)."""
        self.send_line_button.setEnabled(est.best is not None)
        d = est.measured_mm
        if d is None:
            self.install_label.setText("")
            return
        from installation.calc import bending_radius, select_gland
        try:
            g = select_gland(d)
            b = bending_radius(d, est.best.family if est.best else None, est.best.core_count if est.best else None)
        except ValueError:
            self.install_label.setText("")
            return
        gl = f"Rakor: {g.best.text_tr()}" if g.best else "Rakor: tabloda uygun metrik rakor yok"
        bl = (f"En küçük bükülme yarıçapı: {b.radius_mm:.0f} mm ({b.note})" if b.radius_mm is not None
              else f"Bükülme yarıçapı: {b.note}")
        text = gl + "\n" + bl
        if est.best is not None:
            from catalog.conductor_class import conductor_class
            ccl = conductor_class(est.best.title, None)
            if ccl.classes:
                text += "\n" + ccl.text_tr()
        if self.install_label.text() != text:
            self.install_label.setText(text)

    def _section_core_count(self) -> int | None:
        """Yakalanan karede yapılan uç kesit analizinin damar sayısı (yoksa None)."""
        sec = (getattr(self, "analysis_panel", None) and self.analysis_panel.results.get("section")) or {}
        n = sec.get("n_cores")
        return int(n) if isinstance(n, int) and n > 0 else None

    def _show_matches(self, res: CatalogCheckResult) -> None:
        """Uygun kablo listesini ve canlı görüntü altındaki özet satırı günceller."""
        from measurement.catalog_check import CatalogMatchStatus as _MS
        from measurement.multi_cue import Cues, rank
        cues = Cues.from_analyses(self.analysis_panel.results) if hasattr(self, "analysis_panel") else Cues()
        ranked = rank(res.candidates, cues) if cues.any else None
        self.last_ranked = ranked
        top = [r for r in (ranked or [])[:8]] if ranked is not None else res.candidates[:8]
        ids = (res.match_status.value, res.core_count, tuple(c.entry.id for c in top),
               tuple(round(c.combined if hasattr(c, "combined") else c.score, 3) for c in top))
        base = diameter_text(self.last_result) if self.last_result is not None else "—"
        if res.match_status in (_MS.NOT_CALIBRATED, _MS.NOT_MEASURED):
            short = "Katalog: mm ölçek gerekli" if res.match_status is _MS.NOT_CALIBRATED else "Katalog: —"
        elif not top:
            short = "Katalog: uyan kablo yok"
        else:
            b = top[0]
            short = f"Katalog: {b.entry.designation}" + (f" (+{len(res.candidates) - 1} aday)"
                                                         if len(res.candidates) > 1 else "")
            if res.estimated:
                short += " · TAHMİNİ"
        self._show_estimate(res, ranked)
        est = self.last_estimate
        if est is not None:
            short = est.short_text() + ("" if est.best is None or self.estimate_tracker.stable else "  (değişiyor)")
        self.readout_label.setText(f"{base}  |  {short}")
        if ids == self._match_ids:
            return
        self._match_ids = ids
        self.match_list.clear()
        if res.match_status is _MS.NOT_CALIBRATED:
            self.match_list.addItem("mm ölçek yok: önce çapı bilinen bir pimle ölçek alın (yukarıda) "
                                    "veya kalibrasyon sihirbazını kullanın.")
            return
        if res.match_status is _MS.NOT_MEASURED:
            self.match_list.addItem("Geçerli çap ölçümü yok.")
            return
        if not top:
            self.match_list.addItem("Katalogda bu çapa uyan kablo yok (katalog yalnızca kaynaklı kayıtları içerir).")
            return
        for c in top:
            e = c.entry
            if ranked is not None:
                extra = f" · birleşik {format_number(c.combined, 2)}" + (" · " + ", ".join(c.reasons)
                                                                          if c.reasons else "")
                dscore = c.diameter_score
            else:
                extra = "" if res.core_count is None else (" ✓damar" if e.core_count == res.core_count else
                                                           " damar: VERİ YOK")
                dscore = c.score
            txt = (f"{e.designation} · {format_number(e.outer_diameter_min_mm, 2)}–"
                   f"{format_number(e.outer_diameter_max_mm, 2)} mm · skor {format_number(dscore, 2)}{extra}")
            from PyQt5.QtWidgets import QListWidgetItem
            it = QListWidgetItem(txt)
            it.setData(Qt.UserRole, e.id)
            it.setToolTip(f"{e.description or e.construction}\nÜretici: {e.manufacturer or '—'} · "
                          f"Kaynak: {e.source or e.range_source}")
            self.match_list.addItem(it)
        if len(res.candidates) > len(top):
            self.match_list.addItem(f"… ve {len(res.candidates) - len(top)} kayıt daha (Gelişmiş mod → Kablo Kataloğu)")

    def on_frame(self, frame: np.ndarray) -> None:
        if self.frozen:
            return                  # önizleme dondurulmuş: ekrandaki kare (ve _last_frame) değişmez
        self._last_frame = frame
        self.live_view.show_frame(frame)

    def on_capture_ready(self, frame: np.ndarray, metadata: dict) -> None:
        self.captured_frame = frame
        self.captured_metadata = metadata
        self.ai_panel.set_frame_available(True)
        self.analysis_panel.reset()
        self.captured_catalog_check = (
            self.last_catalog_check.as_dict()
            if self.live_check.isChecked() and self.last_catalog_check is not None
            else None
        )
        if self.captured_catalog_check is not None and self.last_estimate is not None:
            self.captured_catalog_check["cable_estimate"] = self.last_estimate.as_dict()   # v0.28
        self.capture_view.show_frame(frame)
        if self.frozen:
            self._last_frame = frame
            self.live_view.show_frame(frame)
        h, w = frame.shape[:2]
        avg = metadata.get("frame_average") or {}
        q = metadata.get("quality") or {}
        extra = (f", {avg['n_used']}/{avg['n_requested']} kare ortalaması" if avg.get("n_requested", 1) > 1 else "")
        extra += f", kalite {q['level']}" if q.get("level") else ""
        self.capture_info.setText(
            f"{w}×{h} px, {metadata.get('timestamp', '')}{extra} — kaydedilmedi"
        )
        self.log_event(f"Görüntü yakalandı ({w}×{h}{extra}).")
        for note in avg.get("notes") or []:
            self.log_event("Kare ortalama: " + note)
        for warn in q.get("warnings") or []:
            self.log_event("Kalite uyarısı: " + warn)
        if self._pending_record:
            self._finish_record()
        if self._pending_analysis:
            kind, self._pending_analysis = self._pending_analysis, None
            self.analysis_panel.run(kind)
        self._set_state(self.state)

    def on_properties(self, props: CameraProperties) -> None:
        self._props = props
        self.camera_settings.update_properties(props)
        self._recheck_calibration()
        self._try_pending_calibration()
        rows: list[tuple[str, str, str]] = [
            ("Kamera kimliği", props.camera_id, "Geçici (indeks tabanlı)"),
            ("Arka uç", props.backend_name, "Okundu"),
            (
                "Gerçek kare boyutu (px)",
                f"{props.frame_width}×{props.frame_height}" if props.frame_width else "—",
                "Kareden ölçüldü",
            ),
        ]
        for r in props.readings:
            rows.append((r.label_tr, r.display_value, SUPPORT_TEXT_TR[r.support]))
        if props.supported_resolutions is not None:
            res = ", ".join(f"{w}×{h}" for w, h in props.supported_resolutions) or "—"
            rows.append(("Desteklenen çözünürlükler", res, "Deneme ile tespit edildi"))
        else:
            rows.append(("Desteklenen çözünürlükler", "—", "Henüz tespit edilmedi"))

        self.props_table.setRowCount(len(rows))
        for i, (name, value, status) in enumerate(rows):
            for j, text in enumerate((name, value, status)):
                item = QTableWidgetItem(text)
                if j == 2 and text == SUPPORT_TEXT_TR[PropertySupport.NOT_REPORTED]:
                    item.setForeground(Qt.darkGray)
                self.props_table.setItem(i, j, item)
        if props.supported_resolutions is not None:
            self.log_event(
                "Desteklenen çözünürlükler: "
                + (", ".join(f"{w}×{h}" for w, h in props.supported_resolutions) or "bulunamadı")
            )

    def on_error(self, code: str, message: str) -> None:
        self.log_event(f"Hata: {message}")
        self._show_banner(message, "error")
        if self.state == UiState.BUSY:
            self._set_state(UiState.IDLE)

    # ------------------------------------------- CVA 1.0 Faz 1: kamera

    def on_freeze_toggled(self, frozen: bool) -> None:
        self.frozen = bool(frozen)
        self.freeze_button.setText("Dondurmayı Kaldır" if frozen else "Görüntüyü Dondur")
        if frozen:
            self.controller.capture()          # ekranda kalan kare = yakalanan tam çözünürlüklü kare
        self.log_event("Önizleme donduruldu." if frozen else "Önizleme yeniden canlı.")

    def on_ai_time(self, ms: float) -> None:
        self.ai_time_label.setText(f"AI süresi: {ms:.0f} ms")

    def on_analysis_rate(self, rate: float, last_ms: float) -> None:
        self.analysis_rate_label.setText("Analiz: —" if rate <= 0 else f"Analiz: {rate:.1f}/s ({last_ms:.0f} ms)")

    def on_property_set(self, result) -> None:
        self.camera_settings.show_result(result)
        self.log_event(f"Kamera ayarı {result.key} = {result.requested:g}: {result.message_tr}")
        if result.applied:
            self.controller.request_properties(False)

    def on_reconnecting(self, attempt: int, max_attempts: int, delay_s: float) -> None:
        self._show_banner(f"Kamera bağlantısı kesildi — {delay_s:g} s sonra yeniden bağlanılacak "
                          f"(deneme {attempt}/{max_attempts}). Durdurmak için 'Kamerayı Kapat'.", "warning")
        self.close_button.setEnabled(True)

    def on_reconnected(self, info) -> None:
        self._hide_banner()
        self.log_event(f"Kamera yeniden bağlandı: {info.display_name}.")

    def on_reconnect_failed(self, message: str) -> None:
        self.log_event(message)
        self._show_banner(message, "error")

    # ------------------------------------------- CVA 1.0 Faz 1: sayfa gezinme

    def go_to_page(self, key: str, show_message: bool = True) -> str:
        """Sayfaya git. Dönüş: sayfanın durumu (VAR / KISMI / PLANLI). Planlı sayfa açılmış gibi gösterilmez."""
        from interface.navigation import PAGE_BY_KEY, STATUS_PARTIAL, STATUS_PLANNED
        page = PAGE_BY_KEY[key]
        if page.status == STATUS_PLANNED:
            msg = f"'{page.title_tr}' sayfası henüz yok ({page.phase}). {page.missing_tr}"
            self.log_event(msg)
            if show_message:
                QMessageBox.information(self, page.title_tr, msg)
            return page.status
        if page.advanced and getattr(self, "ui_mode", UI_MODE_ADVANCED) != UI_MODE_ADVANCED:
            if getattr(self, "user_role", "") == "operator":
                msg = f"'{page.title_tr}' sayfası operatör rolünde kapalı (yalnız basit mod)."
                self.log_event(msg)
                if show_message:
                    QMessageBox.information(self, page.title_tr, msg)
                return page.status
            self.set_ui_mode(UI_MODE_ADVANCED)
        kind, _, arg = page.target.partition(":")
        if kind == "tab":
            self.show_page("measure", control_tab=int(arg))
        elif kind == "page":
            pkey, _, sub = arg.partition("/")
            self.show_page(pkey)
            if sub:
                self.bottom_tabs.setCurrentWidget(getattr(self, sub))
        elif kind == "call":
            getattr(self, arg)()
        if page.status == STATUS_PARTIAL:
            self.log_event(f"{page.title_tr}: kısmi sayfa. Eksik ({page.phase}): {page.missing_tr}")
        return page.status

    def show_settings_help(self) -> None:
        """Eski menü komutu: artık Ayarlar sayfasını açar."""
        self.show_page("settings")

    def _reload_profiles(self) -> None:
        try:
            names = self.camera_profiles.names()
        except ProfileError as exc:
            self.log_event(f"Hata: {exc}")
            names = []
        self.camera_settings.set_profiles(names)

    def on_save_profile(self) -> None:
        from PyQt5.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "Kamera profili", "Profil adı:")
        if ok and name.strip():
            self.save_camera_profile(name.strip())

    def save_camera_profile(self, name: str, notes: str = "") -> CameraProfile | None:
        info = self.camera_combo.currentData()
        if info is None or self._props is None or self.state != UiState.OPEN:
            self.on_error("NO_CAMERA", "Profil kaydetmek için önce kamerayı açın.")
            return None
        w, h = self.resolution_combo.currentData()
        try:
            prof = CameraProfile(name=name, camera_index=info.index, backend=info.backend, width=w, height=h,
                                 properties=properties_from_readings(self._props), notes=notes,
                                 calibration_id=(self.calibration_record.calibration_id
                                                 if self.calibration_record is not None else ""))
            self.camera_profiles.save(prof)
        except (ProfileError, OSError) as exc:
            self.on_error("PROFILE_SAVE_FAILED", f"Kamera profili kaydedilemedi: {exc}")
            return None
        self._reload_profiles()
        self.camera_settings.profile_combo.setCurrentText(name)
        self.log_event(f"Kamera profili kaydedildi: {name} ({len(prof.properties)} ayar"
                       + (f", kalibrasyon {prof.calibration_id}" if prof.calibration_id else ", kalibrasyonsuz") + ").")
        return prof

    def apply_camera_profile(self, name: str) -> bool:
        try:
            prof = self.camera_profiles.get(name)
        except ProfileError as exc:
            self.on_error("PROFILE_LOAD_FAILED", str(exc))
            return False
        if prof is None:
            self.on_error("PROFILE_NOT_FOUND", f"Kamera profili bulunamadı: {name}")
            return False
        self._pending_profile = prof
        self._pending_calibration_id = prof.calibration_id or None
        if prof.calibration_id and self.calibration_record is not None \
                and self.calibration_record.calibration_id != prof.calibration_id:
            self.clear_calibration(f"profil '{name}' başka kalibrasyon kullanıyor")
        self._hide_banner()
        self._set_state(UiState.BUSY)
        self.log_event(f"Profil '{name}' uygulanıyor: kamera {prof.backend}:{prof.camera_index} açılıyor…")
        self.controller.open_camera(prof.camera_index, prof.backend, prof.width, prof.height)
        return True

    def delete_camera_profile(self, name: str) -> None:
        try:
            if self.camera_profiles.delete(name):
                self.log_event(f"Kamera profili silindi: {name}")
        except (ProfileError, OSError) as exc:
            self.on_error("PROFILE_DELETE_FAILED", f"Profil silinemedi: {exc}")
        self._reload_profiles()

    def on_disconnected(self, message: str) -> None:
        self.live_view.clear_image("Kamera bağlantısı kesildi")
        self.fps_label.setText("FPS: —")
        self.log_event(message)
        self._show_banner(message, "error")
        self._set_state(UiState.DISCONNECTED)

    # ----------------------------------------------------------- kapanış

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        if not getattr(self, "_first_shown", False):
            self._first_shown = True
            self.update_steps()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.log_event("Uygulama kapanıyor, kamera bırakılıyor…")
        self.controller.shutdown()
        self.ai_panel.shutdown()
        self.analysis_panel.wait_idle(15000)     # arka plandaki analiz bitmeden pencere yok edilmesin
        if getattr(self, "batch_dialog", None) is not None:
            self.batch_dialog.close()            # çalışan toplu işi durdurur
        if self.calibration_dialog is not None:
            self.calibration_dialog.shutdown()   # mercek hesabı bitmeden pencere yok edilmesin
        if getattr(self, "workshop", None) is not None:
            self.workshop.shutdown()             # eğitim durdurulur (kayda eklenmez), iş bitince kapanır
        if getattr(self, "trend_panel", None) is not None:
            self.trend_panel.shutdown()          # bekleyen veritabanı işi bitsin
        self.workspace.close()
        super().closeEvent(event)


def ensure_dirs(config: AppConfig) -> None:
    for p in (config.paths.results_dir, config.paths.captures_dir, config.paths.logs_dir):
        os.makedirs(p, exist_ok=True)
