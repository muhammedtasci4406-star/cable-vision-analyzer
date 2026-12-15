"""v0.17 Üretim modu paneli: büyük GEÇ / KAL göstergesi, sayaçlar, sesli uyarı ve otomatik kayıt.

v0.22 (Faz 5): gösterilen karar kalite durumudur (GEÇ / UYARI / KAL / DOĞRULANMADI). Doğrulanmış kalibrasyon
yoksa (ör. hızlı tek nokta ölçek) GEÇ verilmez; sınır dışı görünen ölçüm KAL yerine UYARI olur. Ölçüm kararı
(``measurement.production.Verdict``) kayıtta ayrıca saklanır."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                             QLabel, QPushButton, QRadioButton, QVBoxLayout, QWidget)

from measurement.production import AutoRecorder, Spec, Verdict, decide
from quality_control.qc import CalibrationGate, QcCounters, QcStatus, from_production


class ProductionPanel(QWidget):
    record_requested = pyqtSignal()          # otomatik kayıt: ana pencere ölçümü kaydeder
    log = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.expected_spec_provider = lambda: None     # ana pencere: beklenen katalog kablosunun aralığı
        self.gate_provider = lambda: None              # ana pencere: CalibrationGate (Faz 5)
        self.counters = QcCounters()
        self.auto = AutoRecorder()
        self.last_verdict: Verdict | None = None
        self.last_qc: QcStatus | None = None
        self.last_qc_reasons: list[str] = []
        self._last_sound: QcStatus | None = None

        self.enable_check = QCheckBox("Üretim modunu aç")
        self.src_catalog = QRadioButton("Sınır: beklenen kablonun katalog aralığı")
        self.src_manual = QRadioButton("Sınır: elle (nominal ± tolerans)")
        self.src_catalog.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self.src_catalog)
        grp.addButton(self.src_manual)
        self.nominal = QDoubleSpinBox(decimals=3, minimum=0.1, maximum=200.0, value=10.0, suffix=" mm")
        self.tol = QDoubleSpinBox(decimals=3, minimum=0.001, maximum=20.0, value=0.2, singleStep=0.05, suffix=" mm")
        self.spec_label = QLabel("Sınır: —")
        self.spec_label.setWordWrap(True)

        self.verdict_label = QLabel("—")
        self.verdict_label.setAlignment(Qt.AlignCenter)
        self.verdict_label.setMinimumHeight(110)
        self._paint(None)
        self.value_label = QLabel("")
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setWordWrap(True)
        self.counter_label = QLabel(self.counters.text_tr())
        self.auto_check = QCheckBox("Kararlı ölçümü otomatik kaydet (her kablo bir kez)")
        self.sound_check = QCheckBox("KAL ve UYARI için sesli uyarı")
        self.sound_check.setChecked(True)
        self.reset_button = QPushButton("Sayaçları sıfırla")
        note = QLabel("Karar kuralı: ölçüm ± belirsizlik aralığı sınırların tamamen içindeyse GEÇ, tamamen "
                      "dışındaysa KAL, sınırı kesiyorsa UYARI. Doğrulanmış kalibrasyon yoksa (hızlı ölçek) GEÇ "
                      "verilmez: DOĞRULANMADI; sınır dışı görünen ölçüm UYARI olur. Sınır yoksa DOĞRULANMADI.")
        note.setWordWrap(True)
        note.setProperty("role", "muted")

        box = QGroupBox("Üretim modu (GEÇ / UYARI / KAL / DOĞRULANMADI)")
        g = QGridLayout(box)
        g.addWidget(self.enable_check, 0, 0, 1, 2)
        g.addWidget(self.src_catalog, 1, 0, 1, 2)
        g.addWidget(self.src_manual, 2, 0, 1, 2)
        g.addWidget(QLabel("Nominal:"), 3, 0)
        g.addWidget(self.nominal, 3, 1)
        g.addWidget(QLabel("Tolerans (±):"), 4, 0)
        g.addWidget(self.tol, 4, 1)
        g.addWidget(self.spec_label, 5, 0, 1, 2)
        v = QVBoxLayout(self)
        v.addWidget(box)
        v.addWidget(self.verdict_label)
        v.addWidget(self.value_label)
        v.addWidget(self.counter_label)
        v.addWidget(self.auto_check)
        v.addWidget(self.sound_check)
        v.addWidget(self.reset_button)
        v.addWidget(note)
        v.addStretch(1)

        self.reset_button.clicked.connect(self.reset_counters)
        for w in (self.src_catalog, self.src_manual):
            w.toggled.connect(lambda _: self._spec_changed())
        self.nominal.valueChanged.connect(lambda _: self._spec_changed())
        self.tol.valueChanged.connect(lambda _: self._spec_changed())
        self.enable_check.toggled.connect(lambda on: (self.auto.reset(), self._paint(None if not on else
                                                                                       self.last_qc)))
        self._spec_changed()

    # ------------------------------------------------------------------
    def spec(self) -> Spec | None:
        if self.src_manual.isChecked():
            return Spec.from_nominal(self.nominal.value(), self.tol.value())
        return self.expected_spec_provider()

    def _spec_changed(self) -> None:
        manual = self.src_manual.isChecked()
        self.nominal.setEnabled(manual)
        self.tol.setEnabled(manual)
        s = self.spec()
        self.spec_label.setText("Sınır: " + (f"{s.lower_mm:.3f} – {s.upper_mm:.3f} mm"
                                             + (f"  ({s.label})" if s.label else "") if s else
                                             "— (Ölçüm sekmesinde beklenen kablo seçin veya elle girin)"))

    def refresh_spec(self) -> None:
        self._spec_changed()

    def _paint(self, v: QcStatus | None) -> None:
        from core.i18n import tr
        text = "—" if v is None else tr(v.label_tr, getattr(self, "lang", "tr"))
        color = "#6b6b6b" if v is None else v.color
        self.verdict_label.setText(text)
        self.verdict_label.setStyleSheet(f"background: {color}; color: white; font-size: 40pt; font-weight: bold;"
                                         " border-radius: 8px;")

    def reset_counters(self) -> None:
        self.counters = QcCounters()
        self.counter_label.setText(self.counters.text_tr())
        self.auto.reset()

    def update_result(self, result) -> QcStatus | None:
        """Her canlı analiz sonucunda çağrılır. Dönen kalite durumu (mod kapalıysa None)."""
        if not self.enable_check.isChecked() or result is None:
            return None
        mm = result.diameter_mm
        verdict = decide(mm.value, mm.expanded_uncertainty, self.spec())
        gate = self.gate_provider() or CalibrationGate.none()
        v, reasons = from_production(verdict, gate)
        self.last_verdict = verdict
        self.last_qc = v
        self.last_qc_reasons = reasons
        self._paint(v)
        self.verdict_label.setToolTip("\n".join(reasons))
        if mm.value is not None:
            est = "" if mm.status.value == "OK" else "  (TAHMİNİ)"
            u = f" ± {mm.expanded_uncertainty:.3f}" if mm.expanded_uncertainty is not None else ""
            why = f"\n{reasons[-1]}" if reasons else ""
            self.value_label.setText(f"{mm.value:.3f}{u} mm{est}".replace(".", ",") + why)
        else:
            self.value_label.setText("mm değer yok")
        if self.sound_check.isChecked() and v in (QcStatus.FAIL, QcStatus.WARNING) and v != self._last_sound:
            QApplication.beep()
        self._last_sound = v
        stable = bool((getattr(result, "track", None) or {}).get("stable"))
        if self.auto.feed(mm.value is not None, stable) and self.auto_check.isChecked():
            self.counters.add(v)
            self.counter_label.setText(self.counters.text_tr())
            self.log.emit(f"Üretim modu: {v.label_tr} — otomatik kayıt")
            self.record_requested.emit()
        return v

    def count_manual(self, v: QcStatus | None) -> None:
        """Elle kaydedilen ölçüm de sayaca girer."""
        if v is not None and self.enable_check.isChecked():
            self.counters.add(v)
            self.counter_label.setText(self.counters.text_tr())

    def as_dict(self) -> dict | None:
        if not self.enable_check.isChecked() or self.last_verdict is None:
            return None
        s = self.spec()
        gate = self.gate_provider()
        return {"verdict": self.last_verdict.value, "verdict_tr": self.last_verdict.label_tr,
                "qc_status": self.last_qc.value if self.last_qc else None,
                "qc_status_tr": self.last_qc.label_tr if self.last_qc else None, "qc_reasons": self.last_qc_reasons,
                "gate": gate.as_dict() if gate is not None else None,
                "spec": None if s is None else {"lower_mm": s.lower_mm, "upper_mm": s.upper_mm, "label": s.label},
                "counters": {"total": self.counters.total, **self.counters.by_status}}
