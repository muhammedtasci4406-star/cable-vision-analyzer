"""Bildirim paneli (sonuç ekranından ayrı) ve masaüstü bildirimi."""

from __future__ import annotations

import datetime as _dt
import logging

from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from notifications.center import Level, Notification, NotificationCenter

log = logging.getLogger(__name__)

COLORS = {Level.BILGI: "#e8f0fb", Level.YUKSEK_ESLESME: "#d6f5d6", Level.UYARI: "#fff0c8", Level.HATA: "#f8d0d0"}


class DesktopNotifier:
    """İşletim sistemi bildirimi (Windows'ta bildirim alanı balonu / eylem merkezi)."""

    def __init__(self, parent=None, min_level: Level = Level.YUKSEK_ESLESME) -> None:
        self.min_level = min_level
        self.enabled = True
        self.sent: list[Notification] = []          # test/teşhis için
        self.tray: QSystemTrayIcon | None = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            icon = QApplication.style().standardIcon(QStyle.SP_MessageBoxInformation)
            self.tray = QSystemTrayIcon(icon, parent)
            self.tray.setToolTip("Cable Vision Analyzer")
            self.tray.show()

    @property
    def available(self) -> bool:
        return self.tray is not None and QSystemTrayIcon.supportsMessages()

    def __call__(self, n: Notification) -> None:
        if not self.enabled or n.level < self.min_level:
            return
        self.sent.append(n)
        if self.available:
            icon = QSystemTrayIcon.Warning if n.level >= Level.UYARI else QSystemTrayIcon.Information
            self.tray.showMessage(f"{n.level.label_tr}: {n.title}", n.message, icon, 8000)


class NotificationPanel(QWidget):
    def __init__(self, center: NotificationCenter, desktop: DesktopNotifier | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.center = center
        self.desktop = desktop
        self.live = QListWidget()
        self.live.setWordWrap(True)
        self.history = QTableWidget(0, 6)
        self.history.setHorizontalHeaderLabels(("İlk", "Son", "Düzey", "Kod", "Tekrar", "Mesaj"))
        self.history.horizontalHeader().setStretchLastSection(True)
        self.history.verticalHeader().setVisible(False)
        self.desktop_check = QCheckBox("Masaüstü bildirimi (yüksek eşleşme ve uyarılar)")
        self.desktop_check.setChecked(desktop is not None and desktop.enabled)
        self.desktop_check.setEnabled(desktop is not None)
        self.desktop_label = QLabel(
            "" if desktop is None or desktop.available else "Bu sistemde masaüstü bildirim alanı yok; yalnızca panel.")
        self.desktop_label.setStyleSheet("color: #777;")
        self.clear_button = QPushButton("Paneli temizle")
        self.refresh_button = QPushButton("Geçmişi yenile")
        info = QLabel("Aynı durum sürdükçe tekrar bildirilmez; tekrarlar geçmişte sayılır. "
                      "Yüksek eşleşme yalnızca dış çap tutarlılığıdır, ürünü kanıtlamaz.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #555; font-size: 11px;")

        tabs = QTabWidget()
        tabs.addTab(self.live, "Son bildirimler")
        tabs.addTab(self.history, "Geçmiş")
        self.tabs = tabs
        row = QHBoxLayout()
        row.addWidget(self.desktop_check)
        row.addWidget(self.desktop_label, 1)
        row.addWidget(self.clear_button)
        row.addWidget(self.refresh_button)
        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(tabs, 1)
        lay.addLayout(row)

        center.subscribe(self.on_notification)
        if desktop is not None:
            center.subscribe(desktop)
            self.desktop_check.toggled.connect(lambda on: setattr(desktop, "enabled", on))
        self.clear_button.clicked.connect(self.live.clear)
        self.refresh_button.clicked.connect(self.refresh_history)
        tabs.currentChanged.connect(lambda i: i == 1 and self.refresh_history())

    def on_notification(self, n: Notification) -> None:
        t = _dt.datetime.now().strftime("%H:%M:%S")
        item = QListWidgetItem(f"[{t}] {n.level.label_tr} — {n.title}\n{n.message}")
        item.setBackground(QColor(COLORS.get(n.level, "#ffffff")))
        self.live.insertItem(0, item)
        while self.live.count() > 200:
            self.live.takeItem(self.live.count() - 1)

    def refresh_history(self) -> None:
        rows = self.center.history(500)
        self.history.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = (r["first_time"], r["last_time"], Level(r["level"]).label_tr, r["code"],
                    str(r["repeats"]), r["message"])
            for j, v in enumerate(vals):
                self.history.setItem(i, j, QTableWidgetItem(v))
