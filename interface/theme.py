"""Koyu / açık arayüz teması (Fusion + palet + stil sayfası; v0.29: KabloSeç görünümü).

Seçim ``results_dir/arayuz.json`` dosyasında tutulur. Renkler ölçüm durumlarını
(OK / tahmini / hata) tema değişse de aynı anlamda gösterecek şekilde seçilmiştir.
"""

from __future__ import annotations

import json
from pathlib import Path

from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication, QStyleFactory

THEMES = ("dark", "light")
THEME_LABELS = {"dark": "Koyu tema", "light": "Açık tema"}

# v0.29: renkler kullanıcının önceki KabloSeç uygulamasının temasından alındı (lacivert + turkuaz vurgu).
_COLORS = {
    "dark": {"window": "#0F172A", "base": "#0F172A", "alt": "#1E293B", "text": "#E5E7EB", "mid": "#243244",
             "button": "#243244", "highlight": "#00B8A9", "muted": "#94A3B8", "border": "#334155",
             "accent": "#00B8A9", "panel": "#1E293B", "card": "#243244", "hover": "#2C3E54",
             "accent_hover": "#00D1C0", "on_accent": "#0F172A"},
    "light": {"window": "#F1F5F9", "base": "#FFFFFF", "alt": "#F8FAFC", "text": "#0F172A", "mid": "#E2E8F0",
              "button": "#E2E8F0", "highlight": "#00897B", "muted": "#475569", "border": "#CBD5E1",
              "accent": "#00897B", "panel": "#FFFFFF", "card": "#F8FAFC", "hover": "#CBD5E1",
              "accent_hover": "#00A896", "on_accent": "#FFFFFF"},
}


def colors(theme: str) -> dict[str, str]:
    return _COLORS.get(theme, _COLORS["dark"])


def stylesheet(theme: str) -> str:
    c = colors(theme)
    return f"""
QWidget {{ font-family: "Segoe UI", "Tahoma", sans-serif; font-size: 12px; }}
QMenuBar {{ background: {c['panel']}; border-bottom: 1px solid {c['border']}; }}
QMenuBar::item {{ padding: 6px 12px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['card']}; color: {c['accent']}; border-radius: 4px; }}
QMenu {{ background: {c['panel']}; border: 1px solid {c['border']}; }}
QMenu::item {{ padding: 6px 20px; }}
QMenu::item:selected {{ background: {c['card']}; color: {c['accent']}; }}
QFrame#panel {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#accentLine {{ background: {c['accent']}; min-height: 2px; max-height: 2px; }}
QLabel#title {{ color: {c['accent']}; font-size: 22px; font-weight: 700; }}
QLabel#subtitle {{ color: {c['muted']}; font-size: 11px; }}
QLabel#sectionTitle {{ font-size: 13px; font-weight: 600; }}
QLabel#cardTitle {{ color: {c['muted']}; font-size: 11px; }}
QLabel#valueBig {{ color: {c['accent']}; font-size: 24px; font-weight: 700; }}
QLabel#valueMid {{ font-size: 14px; font-weight: 600; }}
QLabel#stepActive {{ color: {c['accent']}; font-weight: 700; padding: 4px 12px; border: 1px solid {c['accent']};
                     border-radius: 12px; }}
QLabel#stepDone {{ color: #4CAF50; font-weight: 600; padding: 4px 12px; border: 1px solid #4CAF50;
                   border-radius: 12px; }}
QLabel#stepPending {{ color: {c['muted']}; padding: 4px 12px; border: 1px solid {c['border']}; border-radius: 12px; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    border: 1px solid {c['border']}; border-radius: 6px; padding: 4px 6px; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 1px solid {c['accent']}; }}
QPushButton {{ background: {c['button']}; border: 1px solid {c['border']}; border-radius: 8px; padding: 6px 12px;
               font-weight: 600; }}
QPushButton:hover {{ background: {c['hover']}; border: 1px solid {c['accent']}; }}
QPushButton:disabled {{ color: {c['muted']}; }}
QPushButton#primary {{ background: {c['accent']}; color: {c['on_accent']}; border: none; font-weight: 700; }}
QPushButton#primary:hover {{ background: {c['accent_hover']}; }}
QPushButton#danger {{ background: #7F1D1D; color: #FEE2E2; border: 1px solid #B91C1C; }}
QPushButton#ghost {{ background: transparent; border: 1px solid {c['border']}; }}
QPushButton#navTile {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px;
                       padding: 14px; text-align: left; font-size: 13px; }}
QPushButton#navTile:hover {{ border: 1px solid {c['accent']}; }}
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 8px; background: {c['panel']}; }}
QTabBar::tab {{ background: {c['panel']}; color: {c['muted']}; padding: 6px 14px; border: 1px solid {c['border']};
                border-bottom: none; border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QTabBar::tab:selected {{ background: {c['card']}; color: {c['accent']};
                         border-bottom: 2px solid {c['accent']}; }}
QTabWidget#mainPages > QTabBar::tab {{ padding: 9px 22px; }}
QTableWidget, QTableView {{ gridline-color: {c['border']}; border: 1px solid {c['border']}; border-radius: 8px; }}
QHeaderView::section {{ background: {c['card']}; padding: 5px 6px; border: none;
                        border-right: 1px solid {c['border']}; border-bottom: 1px solid {c['border']};
                        font-weight: 600; }}
QGroupBox {{ border: 1px solid {c['border']}; border-radius: 8px; margin-top: 12px; padding-top: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {c['accent']};
                    font-weight: bold; }}
QToolBar {{ border: none; spacing: 4px; padding: 3px; background: {c['window']}; }}
QToolButton {{ padding: 4px 6px; border-radius: 4px; }}
QToolButton:checked {{ background: {c['highlight']}; color: {c['on_accent']}; }}
QSplitter::handle {{ background: {c['border']}; }}
QLabel[role="muted"] {{ color: {c['muted']}; font-size: 11px; }}
QLabel[role="value"] {{ font-size: 22px; font-weight: bold; }}
QLabel[role="section"] {{ color: {c['accent']}; font-size: 14px; font-weight: bold; padding: 2px 4px;
                          border-bottom: 2px solid {c['accent']}; }}
#resultColumn {{ background: {c['panel']}; }}
QStatusBar {{ background: {c['panel']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
QStatusBar QLabel {{ padding: 0 8px; border-left: 1px solid {c['border']}; }}
"""


def apply_theme(app: QApplication, theme: str) -> str:
    theme = theme if theme in THEMES else "dark"
    c = colors(theme)
    app.setStyle(QStyleFactory.create("Fusion"))
    p = QPalette()
    p.setColor(QPalette.Window, QColor(c["window"]))
    p.setColor(QPalette.WindowText, QColor(c["text"]))
    p.setColor(QPalette.Base, QColor(c["base"]))
    p.setColor(QPalette.AlternateBase, QColor(c["alt"]))
    p.setColor(QPalette.Text, QColor(c["text"]))
    p.setColor(QPalette.Button, QColor(c["button"]))
    p.setColor(QPalette.ButtonText, QColor(c["text"]))
    p.setColor(QPalette.ToolTipBase, QColor(c["base"]))
    p.setColor(QPalette.ToolTipText, QColor(c["text"]))
    p.setColor(QPalette.Highlight, QColor(c["highlight"]))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.Link, QColor(c["accent"]))
    p.setColor(QPalette.PlaceholderText, QColor(c["muted"]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(c["muted"]))
    app.setPalette(p)
    app.setStyleSheet(stylesheet(theme))
    return theme


def load_theme(path: str | Path) -> str:
    try:
        t = json.loads(Path(path).read_text(encoding="utf-8")).get("theme", "dark")
        return t if t in THEMES else "dark"
    except (OSError, ValueError, AttributeError):
        return "dark"


def save_theme(path: str | Path, theme: str) -> None:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    data["theme"] = theme
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_ui_value(path: str | Path, key: str, default):
    """Arayüz ayar dosyasından (tema ile aynı JSON) tek değer okur."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get(key, default)
    except (OSError, ValueError, AttributeError):
        return default


def save_ui_value(path: str | Path, key: str, value) -> None:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
