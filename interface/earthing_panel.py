"""Hat hesabı → "8. Topraklama ve Kabul" sekmesi (v0.32).

Zs (TN) ve RA·IΔn (TT) kontrolü, PE kesiti, harmonikli nötr, ekonomik kesit ve IEC 60364-6 kabul testi
kayıtları. Hesaplar ``line_sizing.advanced`` içindedir; bu dosya yalnızca form kurar.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from line_sizing.advanced import (
    AcceptanceRecord,
    AcceptanceStore,
    economic_section,
    harmonic_neutral,
    pe_section,
    rcd_tt_check,
    zs_check,
)


def _spin(lo, hi, val, dec=2, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _opt(edit: QLineEdit) -> float | None:
    t = edit.text().strip().replace(",", ".")
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _label() -> QLabel:
    lab = QLabel("—")
    lab.setWordWrap(True)
    lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return lab


STATUS_COLOR = {"GEÇ": "#2e7d32", "KAL": "#c62828"}


def _html(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return ""
    head = lines[0]
    for k, c in STATUS_COLOR.items():
        if head.endswith(k):
            head = f"<b style='color:{c}'>{head}</b>"
            break
    return "<br>".join([head] + lines[1:])


class EarthingPanel(QWidget):
    COLUMNS = ("Tarih", "Devre", "Yalıtım MΩ", "Zs Ω", "RCD 1× ms", "RCD 5× ms", "Sonuç", "Test eden")

    def __init__(self, results_dir: str | Path, line_window=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.line_window = line_window
        self.store = AcceptanceStore(Path(results_dir) / "kabul_testleri.sqlite")
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        self.from_line_button = QPushButton("Hat bilgilerinden al")
        self.from_line_button.setToolTip("1. sekmedeki girdileri ve seçili/önerilen kesiti aktarır")
        self.from_line_button.clicked.connect(self.take_from_line)
        top.addWidget(self.from_line_button)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        top.addWidget(self.source_label, 1)
        lay.addLayout(top)
        cols = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()
        cols.addLayout(left, 1)
        cols.addLayout(right, 1)
        lay.addLayout(cols)

        # ---- ortak devre bilgileri
        g = QGroupBox("Devre")
        f = QFormLayout(g)
        self.earthing_combo = QComboBox()
        self.earthing_combo.addItem("TN (TN-S / TN-C-S)", "TN")
        self.earthing_combo.addItem("TT", "TT")
        self.u0_spin = _spin(50, 1000, 230, 0, " V")
        self.length_spin = _spin(0.1, 5000, 30, 1, " m")
        self.section_spin = _spin(0.5, 630, 2.5, 1, " mm²")
        self.material_combo = QComboBox()
        self.material_combo.addItem("Bakır", "CU")
        self.material_combo.addItem("Alüminyum", "AL")
        self.insulation_combo = QComboBox()
        for code in ("PVC", "XLPE"):
            self.insulation_combo.addItem(code, code)
        f.addRow("Topraklama sistemi", self.earthing_combo)
        f.addRow("U0 (faz-toprak)", self.u0_spin)
        f.addRow("Hat uzunluğu", self.length_spin)
        f.addRow("Faz kesiti", self.section_spin)
        f.addRow("İletken", self.material_combo)
        f.addRow("Yalıtım", self.insulation_combo)
        left.addWidget(g)

        # ---- PE + nötr
        g = QGroupBox("Koruma iletkeni (PE) ve harmonikli nötr")
        f = QFormLayout(g)
        self.pe_label = _label()
        self.pe_spin = _spin(0.5, 630, 2.5, 1, " mm²")
        self.ib_spin = _spin(0.1, 5000, 16, 1, " A")
        self.h3_spin = _spin(0, 100, 0, 0, " %")
        self.neutral_label = _label()
        f.addRow("Önerilen PE", self.pe_label)
        f.addRow("Kullanılan PE kesiti", self.pe_spin)
        f.addRow("Yük akımı IB", self.ib_spin)
        f.addRow("3. harmonik oranı", self.h3_spin)
        f.addRow("Nötr", self.neutral_label)
        left.addWidget(g)

        # ---- Zs / TT
        g = QGroupBox("Dolaylı temasa karşı koruma (otomatik açma)")
        f = QFormLayout(g)
        self.ze_edit = QLineEdit()
        self.ze_edit.setPlaceholderText("ör. 0,35 (dağıtım şirketi/ölçüm)")
        self.device_combo = QComboBox()
        self.device_combo.addItem("MCB (IEC 60898)", "MCB")
        self.device_combo.addItem("Sigorta / diğer (Ia elle)", "GG")
        self.curve_combo = QComboBox()
        for c in ("B", "C", "D"):
            self.curve_combo.addItem(c, c)
        self.curve_combo.setCurrentIndex(1)
        self.in_spin = _spin(0.5, 6300, 16, 1, " A")
        self.ia_edit = QLineEdit()
        self.ia_edit.setPlaceholderText("boş = MCB eğrisinden")
        self.distribution_check = QCheckBox("Dağıtım devresi (5 s)")
        self.ra_edit = QLineEdit()
        self.ra_edit.setPlaceholderText("TT: ölçülen topraklayıcı direnci, Ω")
        self.idn_spin = _spin(0.006, 3.0, 0.03, 3, " A")
        self.zs_label = _label()
        f.addRow("Ze (kaynak çevrim empedansı, Ω)", self.ze_edit)
        f.addRow("Koruma cihazı", self.device_combo)
        f.addRow("Eğri", self.curve_combo)
        f.addRow("In", self.in_spin)
        f.addRow("Ia (açma akımı, A)", self.ia_edit)
        f.addRow("", self.distribution_check)
        f.addRow("RA (Ω)", self.ra_edit)
        f.addRow("RCD IΔn", self.idn_spin)
        f.addRow("Sonuç", self.zs_label)
        left.addWidget(g)
        left.addStretch(1)

        # ---- ekonomik
        g = QGroupBox("Ekonomik kesit (basitleştirilmiş toplam maliyet)")
        f = QFormLayout(g)
        self.prices_edit = QLineEdit()
        self.prices_edit.setPlaceholderText("kesit:fiyat/m, ör. 16:120 25:180 35:250")
        self.hours_spin = _spin(0, 8760, 3000, 0, " h/yıl")
        self.energy_spin = _spin(0, 1000, 3.0, 3, " /kWh")
        self.years_spin = QSpinBox()
        self.years_spin.setRange(1, 60)
        self.years_spin.setValue(20)
        self.discount_spin = _spin(0, 100, 10, 1, " %")
        self.loaded_spin = QSpinBox()
        self.loaded_spin.setRange(1, 4)
        self.loaded_spin.setValue(2)
        self.econ_label = _label()
        f.addRow("Kesit fiyatları", self.prices_edit)
        f.addRow("Eşdeğer tam yük süresi", self.hours_spin)
        f.addRow("Enerji fiyatı", self.energy_spin)
        f.addRow("Ömür", self.years_spin)
        f.addRow("İskonto oranı", self.discount_spin)
        f.addRow("Yüklü iletken sayısı", self.loaded_spin)
        f.addRow("Sonuç", self.econ_label)
        right.addWidget(g)

        self.calc_button = QPushButton("Hesapla")
        self.calc_button.setObjectName("primaryButton")
        self.calc_button.clicked.connect(self.recompute)
        top.insertWidget(1, self.calc_button)

        # ---- kabul testi
        g = QGroupBox("Kabul testi kaydı (IEC 60364-6)")
        v = QVBoxLayout(g)
        f = QFormLayout()
        self.circuit_edit = QLineEdit()
        self.circuit_edit.setPlaceholderText("ör. D3 - Mutfak prizleri")
        self.selv_check = QCheckBox("SELV / PELV devresi")
        self.ir_edit = QLineEdit()
        self.ir_test_spin = _spin(0, 5000, 500, 0, " V DC")
        self.cont_edit = QLineEdit()
        self.zs_meas_edit = QLineEdit()
        self.t1_edit = QLineEdit()
        self.t5_edit = QLineEdit()
        self.tester_edit = QLineEdit()
        self.notes_edit = QLineEdit()
        f.addRow("Devre", self.circuit_edit)
        f.addRow("", self.selv_check)
        f.addRow("Yalıtım direnci (MΩ)", self.ir_edit)
        f.addRow("Test gerilimi", self.ir_test_spin)
        f.addRow("PE süreklilik (Ω)", self.cont_edit)
        f.addRow("Ölçülen Zs (Ω)", self.zs_meas_edit)
        f.addRow("RCD açma 1×IΔn (ms)", self.t1_edit)
        f.addRow("RCD açma 5×IΔn (ms)", self.t5_edit)
        f.addRow("Test eden", self.tester_edit)
        f.addRow("Not", self.notes_edit)
        v.addLayout(f)
        self.save_button = QPushButton("Kaydı değerlendir ve kaydet")
        self.save_button.clicked.connect(self.save_record)
        v.addWidget(self.save_button)
        self.record_label = _label()
        v.addWidget(self.record_label)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(160)
        v.addWidget(self.table)
        right.addWidget(g)
        right.addStretch(1)

        self.last_zs_max: float | None = None
        self.refresh_table()
        self.recompute()

    # ------------------------------------------------------------------
    def take_from_line(self) -> bool:
        w = self.line_window
        if w is None:
            return False
        try:
            inp = w.read_input()
        except Exception as exc:  # noqa: BLE001 - kullanıcıya göster
            self.source_label.setText(f"Hat bilgileri okunamadı: {exc}")
            return False
        self.length_spin.setValue(inp.length_m)
        self.ib_spin.setValue(inp.current_a)
        self.h3_spin.setValue(inp.harmonic3_pct)
        if inp.system == "1F":
            self.u0_spin.setValue(inp.nominal_voltage())
        elif inp.system == "3F":
            self.u0_spin.setValue(round(inp.nominal_voltage() / 3 ** 0.5))
        self._set(self.material_combo, inp.material)
        self._set(self.insulation_combo, inp.insulation)
        self.loaded_spin.setValue(inp.loaded_conductors)
        if inp.device in ("MCB", "GG"):
            self._set(self.device_combo, inp.device)
        if inp.device_in_a:
            self.in_spin.setValue(inp.device_in_a)
        self._set(self.curve_combo, inp.mcb_curve)
        if inp.device == "GG" and inp.fuse_ia_a:
            self.ia_edit.setText(f"{inp.fuse_ia_a:g}")
        sec = None
        if w.selected is not None:
            sec = w.selected.section_mm2
        elif w.result is not None and w.result.recommended is not None:
            sec = w.result.recommended.section_mm2
        if sec:
            self.section_spin.setValue(sec)
            pe, _ = pe_section(sec)
            if pe:
                self.pe_spin.setValue(pe)
        self.source_label.setText("Hat bilgileri aktarıldı" + (f" (kesit {sec:g} mm²)." if sec else
                                                              "; kesit için önce 2. sekmede hesaplayın."))
        self.recompute()
        return True

    @staticmethod
    def _set(combo: QComboBox, data) -> None:
        i = combo.findData(data)
        if i >= 0:
            combo.setCurrentIndex(i)

    def _prices(self) -> dict[float, float]:
        out: dict[float, float] = {}
        for tok in self.prices_edit.text().replace(";", " ").split():
            if ":" not in tok:
                continue
            a, b = tok.split(":", 1)
            try:
                out[float(a.replace(",", "."))] = float(b.replace(",", "."))
            except ValueError:
                continue
        return out

    def recompute(self) -> None:
        sec = self.section_spin.value()
        mat = self.material_combo.currentData()
        ins = self.insulation_combo.currentData()
        _pe, why = pe_section(sec)
        self.pe_label.setText(why)
        nr = harmonic_neutral(self.ib_spin.value(), self.h3_spin.value())
        self.neutral_label.setText(nr.text_tr())
        if self.earthing_combo.currentData() == "TN":
            dev = self.device_combo.currentData()
            r = zs_check(u0=self.u0_spin.value(), ze_ohm=_opt(self.ze_edit), length_m=self.length_spin.value(),
                         section=sec, pe_section=self.pe_spin.value(), material=mat, insulation=ins,
                         device=dev, curve=self.curve_combo.currentData(), in_a=self.in_spin.value(),
                         ia_user_a=_opt(self.ia_edit), distribution=self.distribution_check.isChecked())
            self.last_zs_max = r.zs_max_ohm
            self.zs_result = r
            self.zs_label.setText(_html(r.text_tr()))
        else:
            r = rcd_tt_check(_opt(self.ra_edit), self.idn_spin.value(), self.u0_spin.value())
            self.last_zs_max = None
            self.zs_result = r
            self.zs_label.setText(_html(r.text_tr()))
        prices = self._prices()
        if prices:
            e = economic_section(ib_a=self.ib_spin.value(), length_m=self.length_spin.value(),
                                 loaded_conductors=self.loaded_spin.value(), prices_per_m=prices,
                                 hours_per_year=self.hours_spin.value(), energy_price=self.energy_spin.value(),
                                 years=self.years_spin.value(), discount_pct=self.discount_spin.value(),
                                 material=mat, insulation=ins, min_section=sec)
            self.econ_result = e
            self.econ_label.setText("<br>".join(e.lines))
        else:
            self.econ_result = None
            self.econ_label.setText("Kesit fiyatları girilmedi (VERİ YOK). Program fiyat tahmini yapmaz.")

    def save_record(self) -> int | None:
        rec = AcceptanceRecord(
            circuit=self.circuit_edit.text().strip(), nominal_v=self.u0_spin.value(),
            selv=self.selv_check.isChecked(), ir_mohm=_opt(self.ir_edit), ir_test_v=self.ir_test_spin.value(),
            continuity_ohm=_opt(self.cont_edit), zs_measured_ohm=_opt(self.zs_meas_edit),
            zs_max_ohm=self.last_zs_max, rcd_idn_ma=self.idn_spin.value() * 1000.0,
            rcd_t1_ms=_opt(self.t1_edit), rcd_t5_ms=_opt(self.t5_edit),
            tester=self.tester_edit.text().strip(), notes=self.notes_edit.text().strip())
        try:
            rid = self.store.add(rec)
        except ValueError as exc:
            self.record_label.setText(f"<span style='color:#c62828'>{exc}</span>")
            return None
        col = STATUS_COLOR.get(rec.result, "#555")
        self.record_label.setText(f"<b style='color:{col}'>Kayıt {rid}: {rec.result}</b><br>" + "<br>".join(rec.details))
        self.refresh_table()
        return rid

    def refresh_table(self) -> None:
        rows = self.store.all()
        self.table.setRowCount(len(rows))

        def f(v):
            return "" if v is None else f"{v:g}"

        for i, r in enumerate(rows):
            vals = (r["created"][:16].replace("T", " "), r["circuit"], f(r["ir_mohm"]), f(r["zs_measured_ohm"]),
                    f(r["rcd_t1_ms"]), f(r["rcd_t5_ms"]), r["result"], r["tester"] or "")
            for j, val in enumerate(vals):
                self.table.setItem(i, j, QTableWidgetItem(val))
