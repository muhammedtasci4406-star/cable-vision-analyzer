"""Kalite kuralları penceresi (Faz 5): yalıtım / kılıf en ince kalınlık kuralı, KAYNAĞIYLA.

Program standart sayılarını kendisi doldurmaz. Kullanıcı elindeki standart metninden kuralı (alt sınır =
a · nominal − b) ve kaynağı (standart, baskı, madde) girer. Boş bırakılan kural → karşılaştırma DOĞRULANMADI.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QDialog, QDoubleSpinBox, QGridLayout, QLabel, QLineEdit, QPushButton,
                             QVBoxLayout)

from quality_control.rules import QUANTITIES, RuleError, ThicknessRule, load_rules, save_rules


class QcRulesDialog(QDialog):
    rules_changed = pyqtSignal()
    log = pyqtSignal(str)

    def __init__(self, results_dir: str | Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kalite kuralları (kaynaklı)")
        self.results_dir = Path(results_dir)
        self.rows: dict[str, tuple[QCheckBox, QDoubleSpinBox, QDoubleSpinBox, QLineEdit]] = {}
        v = QVBoxLayout(self)
        info = QLabel("Katalog yalnız NOMİNAL kalınlık verir; nominal değer kabul sınırı değildir. En ince nokta "
                      "için ürün standardınızdaki kuralı ve kaynağını (standart, baskı, madde) girin. Kural girilmezse "
                      "bu büyüklük DOĞRULANMADI olarak kalır. Program bu sayıları kendisi doldurmaz.")
        info.setWordWrap(True)
        v.addWidget(info)
        g = QGridLayout()
        for j, h in enumerate(("Büyüklük", "a (× nominal)", "b (mm)", "Kaynak (zorunlu)")):
            g.addWidget(QLabel(f"<b>{h}</b>"), 0, j)
        for i, (key, name) in enumerate(QUANTITIES.items(), 1):
            on = QCheckBox(name)
            a = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=1.0, singleStep=0.05, value=1.0)
            b = QDoubleSpinBox(decimals=3, minimum=0.0, maximum=5.0, singleStep=0.05, value=0.0, suffix=" mm")
            src = QLineEdit()
            src.setPlaceholderText("ör. standart adı, baskı yılı, madde no")
            for j, w in enumerate((on, a, b, src)):
                g.addWidget(w, i, j)
            self.rows[key] = (on, a, b, src)
        v.addLayout(g)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        self.save_button = QPushButton("Kaydet")
        self.save_button.clicked.connect(self.save)
        v.addWidget(self.save_button)
        self.reload()

    def reload(self) -> None:
        try:
            rules = load_rules(self.results_dir)
        except RuleError as exc:
            self.status.setText(f"Kural dosyası okunamadı: {exc}")
            rules = {}
        for key, (on, a, b, src) in self.rows.items():
            r = rules.get(key)
            on.setChecked(r is not None)
            if r is not None:
                a.setValue(r.a)
                b.setValue(r.b_mm)
                src.setText(r.source)

    def collect(self) -> dict[str, ThicknessRule]:
        out = {}
        for key, (on, a, b, src) in self.rows.items():
            if on.isChecked():
                out[key] = ThicknessRule(key, float(a.value()), float(b.value()), src.text())
        return out

    def save(self) -> bool:
        try:
            rules = self.collect()
        except RuleError as exc:
            self.status.setText(f"Kaydedilmedi: {exc}")
            return False
        p = save_rules(self.results_dir, rules)
        self.status.setText(f"Kaydedildi: {p.name} ({len(rules)} kural)")
        self.log.emit("Kalite kuralları kaydedildi: " + ("; ".join(r.text_tr for r in rules.values()) or "kural yok"))
        self.rules_changed.emit()
        return True
