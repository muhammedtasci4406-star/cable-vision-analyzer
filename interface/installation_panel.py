"""Hat hesabı → "7. Tesisat" sekmesi (v0.30): rakor seçici, bükülme yarıçapı, boru/kanal doluluğu.

Hesap ``installation.calc`` içindedir; bu dosya yalnızca form kurar. Ölçülen çap ana pencereden
``set_measured`` ile gelir.
"""

from __future__ import annotations

from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from installation.calc import (
    bending_radius,
    conduit_fill,
    load,
    min_conduit_inner_d,
    select_gland,
)


def _num(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def _parse_list(text: str) -> list[float]:
    out = []
    for tok in text.replace(";", " ").split():
        out.append(float(tok.replace(",", ".")))
    return out


class InstallationPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.measured_d: float | None = None
        self.measured_u: float | None = None

        self.d_spin = QDoubleSpinBox()
        self.d_spin.setRange(0.5, 120.0)
        self.d_spin.setDecimals(2)
        self.d_spin.setValue(10.0)
        self.d_spin.setSuffix(" mm")
        self.measured_button = QPushButton("Ölçülen çapı al")
        self.measured_button.setEnabled(False)
        self.measured_button.clicked.connect(self._use_measured)
        self.family_edit = QLineEdit()
        self.family_edit.setPlaceholderText("ör. NYY, N2XH, NYM")
        self.cores_spin = QSpinBox()
        self.cores_spin.setRange(0, 61)
        self.cores_spin.setSpecialValueText("bilinmiyor")
        self.factor_spin = QDoubleSpinBox()
        self.factor_spin.setRange(0.0, 50.0)
        self.factor_spin.setDecimals(1)
        self.factor_spin.setSpecialValueText("föyden girilmedi")
        top = QGroupBox("Kablo")
        f = QFormLayout(top)
        f.addRow("Dış çap D:", self.d_spin)
        f.addRow("", self.measured_button)
        f.addRow("Aile:", self.family_edit)
        f.addRow("Damar sayısı:", self.cores_spin)
        f.addRow("Bükülme katsayısı n (föyden):", self.factor_spin)

        self.gland_label = QLabel()
        self.gland_label.setWordWrap(True)
        g_box = QGroupBox("Rakor seçici (metrik, EN 62444)")
        QVBoxLayout(g_box).addWidget(self.gland_label)

        self.bend_label = QLabel()
        self.bend_label.setWordWrap(True)
        b_box = QGroupBox("En küçük bükülme yarıçapı")
        QVBoxLayout(b_box).addWidget(self.bend_label)

        self.rule_combo = QComboBox()
        for r in load("fill_rules.json")["rules"]:
            self.rule_combo.addItem(r["name_tr"], r["id"])
        self.cables_edit = QLineEdit()
        self.cables_edit.setPlaceholderText("Kablo çapları (mm), ör. 10,5; 10,5; 8")
        self.conduit_spin = QDoubleSpinBox()
        self.conduit_spin.setRange(0.0, 300.0)
        self.conduit_spin.setDecimals(1)
        self.conduit_spin.setValue(25.0)
        self.conduit_spin.setSuffix(" mm")
        self.tw_spin = QDoubleSpinBox()
        self.tw_spin.setRange(0.0, 1000.0)
        self.tw_spin.setValue(40.0)
        self.tw_spin.setSuffix(" mm")
        self.th_spin = QDoubleSpinBox()
        self.th_spin.setRange(0.0, 1000.0)
        self.th_spin.setValue(25.0)
        self.th_spin.setSuffix(" mm")
        self.bends_spin = QSpinBox()
        self.bends_spin.setRange(0, 1440)
        self.bends_spin.setSuffix("°")
        self.fill_label = QLabel()
        self.fill_label.setWordWrap(True)
        fill_box = QGroupBox("Boru / kanal doluluğu")
        ff = QFormLayout(fill_box)
        ff.addRow("Kural:", self.rule_combo)
        ff.addRow("Kablolar:", self.cables_edit)
        ff.addRow("Boru iç çapı:", self.conduit_spin)
        ff.addRow("Kanal iç eni:", self.tw_spin)
        ff.addRow("Kanal iç yüksekliği:", self.th_spin)
        ff.addRow("Çekme noktaları arası dirsek toplamı:", self.bends_spin)
        ff.addRow(self.fill_label)

        note = QLabel(load("fill_rules.json")["note_tr"] + " " + load("bending_radius.json")["note_tr"])
        note.setWordWrap(True)
        note.setProperty("role", "muted")

        lay = QVBoxLayout(self)
        for w in (top, g_box, b_box, fill_box, note):
            lay.addWidget(w)
        lay.addStretch(1)
        for w in (self.d_spin, self.factor_spin, self.cores_spin, self.conduit_spin, self.tw_spin, self.th_spin,
                  self.bends_spin):
            w.valueChanged.connect(self.recompute)
        for w in (self.family_edit, self.cables_edit):
            w.textChanged.connect(self.recompute)
        self.rule_combo.currentIndexChanged.connect(self.recompute)
        self.recompute()

    # ------------------------------------------------------------------
    def set_measured(self, d_mm: float | None, u_mm: float | None = None, family: str | None = None,
                     cores: int | None = None, apply: bool = False) -> None:
        self.measured_d, self.measured_u = d_mm, u_mm
        self.measured_button.setEnabled(d_mm is not None)
        self.measured_button.setText("Ölçülen çapı al" + (f" ({_num(d_mm, 2)} mm)" if d_mm else ""))
        if apply:
            self._use_measured()
            if family:
                self.family_edit.setText(family)
            if cores:
                self.cores_spin.setValue(cores)

    def _use_measured(self) -> None:
        if self.measured_d is not None:
            self.d_spin.setValue(self.measured_d)
            if not self.cables_edit.text().strip():
                self.cables_edit.setText(_num(self.measured_d, 1))

    def recompute(self) -> None:
        d = self.d_spin.value()
        u = self.measured_u if self.measured_d is not None and abs(self.measured_d - d) < 1e-6 else None
        g = select_gland(d, u)
        lines = [f"<b>Önerilen: {g.best.text_tr()}</b>" if g.best else "<b>Uygun metrik rakor yok</b>"]
        others = [c.size for c in g.choices if g.best is None or c.size != g.best.size]
        if others:
            lines.append("Aralığı uyan diğerleri: " + ", ".join(others))
        lines += [f"⚠ {w}" for w in g.warnings]
        lines.append(f"<i>Kaynak: {g.source}</i>")
        self.gland_label.setText("<br>".join(lines))

        fac = self.factor_spin.value() or None
        cores = self.cores_spin.value() or None
        b = bending_radius(d, self.family_edit.text().strip() or None, cores, fac)
        if b.radius_mm is None:
            self.bend_label.setText(b.note + " — föydeki katsayıyı 'Bükülme katsayısı n' alanına girin.")
        else:
            self.bend_label.setText(f"<b>R ≥ {_num(b.radius_mm, 0)} mm</b> ({b.note})<br><i>Kaynak: {b.source}</i>")

        try:
            cables = _parse_list(self.cables_edit.text()) or [d]
            rid = self.rule_combo.currentData()
            res = conduit_fill(cables, rid, conduit_inner_d_mm=self.conduit_spin.value() or None,
                               trunking_w_mm=self.tw_spin.value() or None, trunking_h_mm=self.th_spin.value() or None,
                               bends_deg=self.bends_spin.value() or None)
            txt = (f"<b>Doluluk %{_num(res.fill_pct)} {'≤' if res.ok else '>'} sınır %{res.limit_pct:g} — "
                   f"{'UYGUN' if res.ok else 'UYGUN DEĞİL'}</b> ({len(cables)} kablo, kablo alanı "
                   f"{_num(res.cable_area_mm2, 0)} mm², kap alanı {_num(res.container_area_mm2, 0)} mm²)")
            if rid == "NEC_CH9_T1":
                txt += f"<br>Gereken en küçük boru iç çapı: {_num(min_conduit_inner_d(cables, rid))} mm"
            txt += "".join(f"<br>⚠ {w}" for w in res.warnings)
            txt += f"<br><i>Kaynak: {res.source}</i>"
            self.fill_label.setText(txt)
        except ValueError as exc:
            self.fill_label.setText(f"Hesaplanamadı: {exc}")
