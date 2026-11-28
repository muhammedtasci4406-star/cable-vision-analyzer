"""Koyu / açık arayüz teması (Fusion + palet + küçük stil sayfası).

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

_COLORS = {
    "dark": {"window": "#1e2126", "base": "#16181c", "alt": "#22262c", "text": "#e3e6ea", "mid": "#2b3038",
             "button": "#2a2f36", "highlight": "#2f7dd1", "muted": "#9aa3ad", "border": "#3a414b",
             "accent": "#4ea1ff"},
    "light": {"window": "#f3f4f6", "base": "#ffffff", "alt": "#f7f8fa", "text": "#1d232b", "mid": "#dfe3e8",
              "button": "#e9ecf0", "highlight": "#1f6fc5", "muted": "#5b6672", "border": "#c8cfd8",
              "accent": "#1f6fc5"},
}


def colors(theme: str) -> dict[str, str]:
    return _COLORS.get(theme, _COLORS["dark"])


def stylesheet(theme: str) -> str:
    c = colors(theme)
    return f"""
QMainWindow::separator {{ background: {c['border']}; width: 2px; height: 2px; }}
QDockWidget {{ font-weight: bold; }}
QDockWidget::title {{ background: {c['mid']}; padding: 4px 8px; }}
QGroupBox {{ border: 1px solid {c['border']}; border-radius: 6px; margin-top: 12px; padding-top: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {c['accent']};
                    font-weight: bold; }}
QToolBar {{ border: none; spacing: 4px; padding: 3px; background: {c['window']}; }}
QToolButton {{ padding: 4px 6px; border-radius: 4px; }}
QToolButton:checked {{ background: {c['highlight']}; color: white; }}
QTabBar::tab {{ padding: 5px 12px; }}
QTabBar::tab:selected {{ color: {c['accent']}; font-weight: bold; }}
QLabel[role="muted"] {{ color: {c['muted']}; font-size: 11px; }}
QLabel[role="value"] {{ font-size: 22px; font-weight: bold; }}
QStatusBar QLabel {{ padding: 0 8px; border-left: 1px solid {c['border']}; }}
QHeaderView::section {{ padding: 3px 6px; }}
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
