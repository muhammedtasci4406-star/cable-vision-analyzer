"""Faz 1 ana pencere: kamera prototipi.

Bu pencere yalnızca ``CameraController`` ile konuşur; kameraya doğrudan
erişmez ve hiçbir algoritma içermez. Ölçüm, kalibrasyon ve analiz panelleri
sonraki fazlarda eklenecektir.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from camera.camera_manager import SUPPORT_TEXT_TR, CameraInfo, CameraProperties, PropertySupport
from camera.camera_worker import CameraController
from config import SOFTWARE_NAME, SOFTWARE_VERSION, AppConfig
from core.errors import ImageSaveError
from core.image_io import save_png
from interface.camera_widget import ImageView

log = logging.getLogger(__name__)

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


class MainWindow(QMainWindow):
    def __init__(self, controller: CameraController, config: AppConfig) -> None:
        super().__init__()
        self.controller = controller
        self.config = config
        self.captures_dir: Path = Path(config.paths.captures_dir)
        self.captured_frame: np.ndarray | None = None
        self.captured_metadata: dict | None = None
        self.last_saved_path: Path | None = None
        self.state = UiState.IDLE
        self._cameras: list[CameraInfo] = []

        self.setWindowTitle(f"{SOFTWARE_NAME} {SOFTWARE_VERSION} — Kamera Prototipi (Faz 1)")
        self._build_ui()
        self._connect_controller()
        self._set_state(UiState.IDLE)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        # --- sol kontrol paneli
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(220)
        self.scan_button = QPushButton("Kameraları Tara")
        self.resolution_combo = QComboBox()
        for label, w, h in RESOLUTION_CHOICES:
            self.resolution_combo.addItem(label, (w, h))
        self.open_button = QPushButton("Kamerayı Aç")
        self.close_button = QPushButton("Kamerayı Kapat")
        self.capture_button = QPushButton("Görüntü Yakala")
        self.save_button = QPushButton("PNG Kaydet")
        self.folder_button = QPushButton("Kayıt Klasörü…")
        self.refresh_props_button = QPushButton("Özellikleri Yenile")
        self.probe_res_button = QPushButton("Çözünürlükleri Tespit Et")
        self.folder_label = QLabel()
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        cam_box = QGroupBox("Kamera")
        g = QGridLayout(cam_box)
        g.addWidget(QLabel("Kamera:"), 0, 0)
        g.addWidget(self.camera_combo, 0, 1)
        g.addWidget(self.scan_button, 1, 0, 1, 2)
        g.addWidget(QLabel("Çözünürlük:"), 2, 0)
        g.addWidget(self.resolution_combo, 2, 1)
        g.addWidget(self.open_button, 3, 0)
        g.addWidget(self.close_button, 3, 1)

        cap_box = QGroupBox("Yakalama")
        v = QVBoxLayout(cap_box)
        v.addWidget(self.capture_button)
        v.addWidget(self.save_button)
        v.addWidget(self.folder_button)
        v.addWidget(self.folder_label)

        props_box = QGroupBox("Kamera Özellikleri")
        pv = QVBoxLayout(props_box)
        self.props_table = QTableWidget(0, 3)
        self.props_table.setHorizontalHeaderLabels(["Özellik", "Değer", "Durum"])
        self.props_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.props_table.horizontalHeader().setStretchLastSection(True)
        self.props_table.verticalHeader().setVisible(False)
        self.props_table.setEditTriggers(QTableWidget.NoEditTriggers)
        hb = QHBoxLayout()
        hb.addWidget(self.refresh_props_button)
        hb.addWidget(self.probe_res_button)
        pv.addLayout(hb)
        pv.addWidget(self.props_table)

        left = QWidget()
        left.setMinimumWidth(440)
        lv = QVBoxLayout(left)
        lv.addWidget(cam_box)
        lv.addWidget(cap_box)
        lv.addWidget(props_box, 1)

        # --- orta: canlı görüntü + yakalanan kare
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        self.live_view = ImageView("Canlı görüntü yok — kamerayı açın", smooth=False)
        self.capture_view = ImageView("Henüz görüntü yakalanmadı", smooth=True)
        self.capture_info = QLabel("—")
        self.capture_info.setWordWrap(True)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)

        right_bottom = QWidget()
        rb = QHBoxLayout(right_bottom)
        cap_col = QVBoxLayout()
        cap_col.addWidget(QLabel("Son yakalanan kare (tam çözünürlük kaydedilir):"))
        cap_col.addWidget(self.capture_view, 1)
        cap_col.addWidget(self.capture_info)
        rb.addLayout(cap_col, 1)
        log_col = QVBoxLayout()
        log_col.addWidget(QLabel("Olay günlüğü:"))
        log_col.addWidget(self.log_view, 1)
        rb.addLayout(log_col, 1)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.live_view)
        splitter.addWidget(right_bottom)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        center = QWidget()
        cv = QVBoxLayout(center)
        cv.addWidget(self.banner)
        cv.addWidget(splitter, 1)

        root = QSplitter(Qt.Horizontal)
        root.addWidget(left)
        root.addWidget(center)
        root.setStretchFactor(1, 1)
        self.setCentralWidget(root)

        # --- durum çubuğu
        self.state_label = QLabel()
        self.fps_label = QLabel("FPS: —")
        self.size_label = QLabel("Kare: —")
        self.statusBar().addWidget(self.state_label, 1)
        self.statusBar().addPermanentWidget(self.size_label)
        self.statusBar().addPermanentWidget(self.fps_label)

        self._update_folder_label()
        self.resize(1400, 860)

        # --- buton bağlantıları
        self.scan_button.clicked.connect(self.on_scan)
        self.open_button.clicked.connect(self.on_open)
        self.close_button.clicked.connect(self.on_close)
        self.capture_button.clicked.connect(self.on_capture)
        self.save_button.clicked.connect(self.on_save)
        self.folder_button.clicked.connect(self.on_choose_folder)
        self.refresh_props_button.clicked.connect(lambda: self.controller.request_properties(False))
        self.probe_res_button.clicked.connect(self.on_probe_resolutions)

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
        c.fps_updated.connect(lambda fps: self.fps_label.setText(f"Okuma hızı: {fps:.1f} FPS"))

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
        self.save_button.setEnabled(self.captured_frame is not None and not busy)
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

    def on_capture(self) -> None:
        self.controller.capture()

    def on_save(self) -> Path | None:
        if self.captured_frame is None:
            self.on_error("NO_CAPTURE", "Kaydedilecek yakalanmış görüntü yok.")
            return None
        meta = dict(self.captured_metadata or {})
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

    def on_opened(self, info: CameraInfo, props: CameraProperties) -> None:
        self._set_state(UiState.OPEN)
        self.size_label.setText(f"Kare: {info.frame_width}×{info.frame_height}")
        self.log_event(f"{info.display_name} açıldı ({info.frame_width}×{info.frame_height}).")
        for w in props.warnings:
            self.log_event(f"Uyarı: {w}")
        self.on_properties(props)

    def on_closed(self) -> None:
        self.live_view.clear_image()
        self.fps_label.setText("FPS: —")
        if self.state != UiState.DISCONNECTED:
            self._set_state(UiState.IDLE)
            self.log_event("Kamera kapatıldı.")

    def on_frame(self, frame: np.ndarray) -> None:
        self.live_view.show_frame(frame)

    def on_capture_ready(self, frame: np.ndarray, metadata: dict) -> None:
        self.captured_frame = frame
        self.captured_metadata = metadata
        self.capture_view.show_frame(frame)
        h, w = frame.shape[:2]
        self.capture_info.setText(
            f"{w}×{h} px, {metadata.get('timestamp', '')} — kaydedilmedi"
        )
        self.log_event(f"Görüntü yakalandı ({w}×{h}).")
        self._set_state(self.state)

    def on_properties(self, props: CameraProperties) -> None:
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

    def on_disconnected(self, message: str) -> None:
        self.live_view.clear_image("Kamera bağlantısı kesildi")
        self.fps_label.setText("FPS: —")
        self.log_event(message)
        self._show_banner(message, "error")
        self._set_state(UiState.DISCONNECTED)

    # ----------------------------------------------------------- kapanış

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self.log_event("Uygulama kapanıyor, kamera bırakılıyor…")
        self.controller.shutdown()
        super().closeEvent(event)


def ensure_dirs(config: AppConfig) -> None:
    for p in (config.paths.results_dir, config.paths.captures_dir, config.paths.logs_dir):
        os.makedirs(p, exist_ok=True)
