"""Kamera ayarları (pozlama, parlaklık, kontrast, odak …) ve kamera profilleri kutusu (CVA 1.0 Faz 1).

Ayar isteği kamera iş parçacığına gider; sonuç (``PropertySetResult``) geri okunarak gösterilir. Kamera ayarı
kabul edip uygulamazsa bu açıkça "uygulanmadı" olarak yazılır — başarılı gibi davranılmaz.
"""

from __future__ import annotations

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
)

from camera.camera_manager import PROPERTY_BY_KEY, PropertySupport
from camera.profiles import ADJUSTABLE_KEYS


class CameraSettingsBox(QGroupBox):
    set_requested = pyqtSignal(str, float)          # özellik anahtarı, değer
    profile_save_requested = pyqtSignal()
    profile_apply_requested = pyqtSignal(str)       # profil adı
    profile_delete_requested = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__("Kamera Ayarları ve Profiller", parent)
        self._props = None
        self.prop_combo = QComboBox()
        for key in ADJUSTABLE_KEYS:
            self.prop_combo.addItem(PROPERTY_BY_KEY[key].label_tr, key)
        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(-100000.0, 100000.0)
        self.value_spin.setDecimals(2)
        self.value_spin.setKeyboardTracking(False)
        self.apply_button = QPushButton("Ayarı Uygula")
        self.result_label = QLabel("Kamera açık değil.")
        self.result_label.setWordWrap(True)

        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(160)
        self.profile_save_button = QPushButton("Profil Kaydet…")
        self.profile_apply_button = QPushButton("Profili Uygula")
        self.profile_delete_button = QPushButton("Sil")

        g = QGridLayout(self)
        g.addWidget(QLabel("Ayar:"), 0, 0)
        g.addWidget(self.prop_combo, 0, 1, 1, 2)
        g.addWidget(self.value_spin, 1, 1)
        g.addWidget(self.apply_button, 1, 2)
        g.addWidget(self.result_label, 2, 0, 1, 3)
        g.addWidget(QLabel("Profil:"), 3, 0)
        g.addWidget(self.profile_combo, 3, 1, 1, 2)
        g.addWidget(self.profile_save_button, 4, 0)
        g.addWidget(self.profile_apply_button, 4, 1)
        g.addWidget(self.profile_delete_button, 4, 2)

        self.prop_combo.currentIndexChanged.connect(self._sync_value)
        self.apply_button.clicked.connect(
            lambda: self.set_requested.emit(self.prop_combo.currentData(), float(self.value_spin.value())))
        self.profile_save_button.clicked.connect(self.profile_save_requested)
        self.profile_apply_button.clicked.connect(self._emit_apply)
        self.profile_delete_button.clicked.connect(self._emit_delete)
        self.set_camera_open(False)
        self.set_profiles([])

    # ----------------------------------------------------------------

    def set_camera_open(self, is_open: bool) -> None:
        for w in (self.prop_combo, self.value_spin, self.apply_button, self.profile_save_button):
            w.setEnabled(is_open)
        if not is_open:
            self._props = None
            self.result_label.setText("Kamera açık değil.")

    def set_profiles(self, names: list[str]) -> None:
        current = self.profile_combo.currentText()
        self.profile_combo.clear()
        self.profile_combo.addItems(names)
        if current in names:
            self.profile_combo.setCurrentText(current)
        has = bool(names)
        self.profile_apply_button.setEnabled(has)
        self.profile_delete_button.setEnabled(has)

    def update_properties(self, props) -> None:
        self._props = props
        self._sync_value()

    def show_result(self, result) -> None:
        label = PROPERTY_BY_KEY[result.key].label_tr if result.key in PROPERTY_BY_KEY else result.key
        mark = "✔" if result.applied else "✖"
        self.result_label.setText(f"{mark} {label}: {result.message_tr}")

    # ----------------------------------------------------------------

    def _sync_value(self, *_args) -> None:
        key = self.prop_combo.currentData()
        r = self._props.get(key) if self._props is not None else None
        if r is None:
            return
        if r.support is PropertySupport.REPORTED and r.value is not None:
            self.value_spin.setValue(float(r.value))
            self.result_label.setText(f"Kameranın bildirdiği değer: {r.value:g}")
        else:
            self.result_label.setText("Kamera bu ayar için değer bildirmiyor; ayar desteklenmiyor olabilir.")

    def _emit_apply(self) -> None:
        if self.profile_combo.currentText():
            self.profile_apply_requested.emit(self.profile_combo.currentText())

    def _emit_delete(self) -> None:
        if self.profile_combo.currentText():
            self.profile_delete_requested.emit(self.profile_combo.currentText())
