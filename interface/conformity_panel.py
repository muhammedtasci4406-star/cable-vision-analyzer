"""Biçim (ovalite) ve katalog sınırı karşılaştırma paneli (v0.14).

* Uç kesit (ROUND): canlı sonuçtaki ``shape`` (elips uydurma) gösterilir. Kesim yüzünün dikliği yazılımca
  doğrulanamadığı için ovalite en fazla LOW_CONFIDENCE'tır; panel bunu açıkça yazar.
* Yan görünüş (SIDE): tek görüntüden ovalite ölçülmez. Kablo kendi ekseni etrafında döndürülerek en az
  ``MIN_ROTATIONS`` açıda çap eklenir ve ``ovality_from_rotations`` ile hesaplanır.
* Katalog karşılaştırması ``catalog.compare`` ile yapılır: yalnızca kaynakta yazan sınır kullanılır; eşleştirme
  toleransı şartname değildir (SINIR_YOK).

Panel algoritma içermez; hesaplar ``diameter.shape`` ve ``catalog.compare`` modüllerindedir.

v0.22 (Faz 5): karşılaştırmalar ``quality_control`` ile tek bir kalite kararına (GEÇ / UYARI / KAL /
DOĞRULANMADI) bağlanır. Kalibrasyon doğrulanmamışsa GEÇ verilmez; kaynakta sınır yoksa büyüklük DOĞRULANMADI'dır.
Son uç kesit analizi (``set_section``) varsa damar sayısı, damar yalıtımı ve dış kılıf en ince kalınlığı da
karşılaştırılır.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QCheckBox,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from catalog.compare import Comparison, Verdict
from quality_control.evaluate import product_comparisons
from quality_control.qc import CalibrationGate, QcReport, QcStatus, evaluate, from_comparison
from core.types import UNIT_MM, MeasuredValue
from diameter.shape import MIN_ROTATIONS, ShapeResult, confirm_face_perpendicular, ovality_from_rotations

log = logging.getLogger(__name__)

VERDICT_COLORS = {
    Verdict.UYGUN: "#1b7a1b", Verdict.UYGUN_BELIRSIZLIKSIZ: "#4d7a1b",
    Verdict.UYGUN_DEGIL: "#a01b1b", Verdict.UYGUN_DEGIL_BELIRSIZLIKSIZ: "#a0461b",
    Verdict.BELIRSIZ: "#a06000", Verdict.SINIR_YOK: "#666666", Verdict.OLCUM_YOK: "#666666",
}
VERDICT_SHORT = {
    Verdict.UYGUN: "Uygun", Verdict.UYGUN_DEGIL: "Uygun değil", Verdict.BELIRSIZ: "Belirsiz (karar yok)",
    Verdict.UYGUN_BELIRSIZLIKSIZ: "Uygun (U yok)", Verdict.UYGUN_DEGIL_BELIRSIZLIKSIZ: "Uygun değil (U yok)",
    Verdict.SINIR_YOK: "Sınır yok", Verdict.OLCUM_YOK: "Ölçüm yok",
}
QUANTITY_TR = {"outer_diameter": "Dış çap", "ovality": "Ovalite", "core_count": "Damar sayısı",
               "sheath_min": "Dış kılıf en ince"}


def _fmt(v: float | None, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


def _mv_text(m: MeasuredValue | None, nd: int = 3) -> str:
    if m is None or m.value is None:
        return "—" if m is None else f"— ({m.status.value})"
    U = m.expanded_uncertainty if m.expanded_uncertainty is not None else (
        2.0 * m.std_uncertainty if m.std_uncertainty is not None else None)
    return f"{_fmt(m.value, nd)} {m.unit}" + (f" ± {_fmt(U, nd)} (k=2)" if U is not None else "")


class ConformityPanel(QGroupBox):
    """Ana pencere ``update_result`` ve ``set_product`` çağırır; panel yalnızca gösterir."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Biçim ve katalog sınırı (uygunluk)", parent)
        self.product = None                        # catalog.catalog_db.ProductRecord
        self.result = None                         # son LiveDiameterResult
        self.rotations: list[tuple[float, MeasuredValue]] = []
        self.rotation_shape: ShapeResult | None = None
        self.comparisons: list[Comparison] = []
        self.labels: list[str] = []
        self.section = None                        # son uç kesit sonucu (CrossSectionResult) | None
        self.qc_report: QcReport | None = None
        self.gate_provider: Callable[[], CalibrationGate | None] = lambda: None
        self.rules_provider: Callable[[], dict] = lambda: {}
        self.on_log: Callable[[str], None] = lambda _t: None

        v = QVBoxLayout(self)
        self.product_label = QLabel("Ürün seçilmedi: \"Beklenen kablo\" listesinden seçin.")
        self.product_label.setWordWrap(True)
        v.addWidget(self.product_label)
        self.shape_label = QLabel("Biçim: —")
        self.shape_label.setWordWrap(True)
        self.shape_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.shape_label)
        self.perp_check = QCheckBox("Uç kesit: kesim yüzü kameraya dik (sabit fikstürle doğrulandı)")
        self.perp_check.setToolTip("Yalnızca fikstür kesim yüzünü optik eksene dik tutuyorsa işaretleyin. "
                                   "Eğik bakış daireyi elips gibi gösterir ve yazılım bunu ayırt edemez.")
        self.perp_check.toggled.connect(lambda _on: self.refresh())
        v.addWidget(self.perp_check)

        rot = QHBoxLayout()
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(0.0, 359.0)
        self.angle_spin.setDecimals(0)
        self.angle_spin.setSingleStep(45.0)
        self.angle_spin.setSuffix("°")
        self.add_rot_btn = QPushButton("Bu açıdaki çapı ekle")
        self.add_rot_btn.setToolTip("Yan görünüş: kabloyu kendi ekseni etrafında çevirip her açıda ekleyin "
                                    f"(en az {MIN_ROTATIONS}, 180°'yi eşit aralıkla kapsayacak şekilde)")
        self.add_rot_btn.clicked.connect(lambda: self.add_rotation())
        self.clear_rot_btn = QPushButton("Açıları sil")
        self.clear_rot_btn.clicked.connect(self.clear_rotations)
        rot.addWidget(QLabel("Dönüş açısı:"))
        rot.addWidget(self.angle_spin)
        rot.addWidget(self.add_rot_btn)
        rot.addWidget(self.clear_rot_btn)
        v.addLayout(rot)
        self.rot_label = QLabel(f"Döndürerek ovalite: 0 açı (en az {MIN_ROTATIONS} gerekli)")
        self.rot_label.setWordWrap(True)
        v.addWidget(self.rot_label)

        self.qc_label = QLabel("Kalite kararı: —")
        self.qc_label.setAlignment(Qt.AlignCenter)
        self.qc_label.setWordWrap(True)
        self._paint_qc(None)
        v.addWidget(self.qc_label)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Büyüklük", "Ölçülen", "Sınır", "Karar", "Sınırın kaynağı",
                                              "Kalite"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(90)
        v.addWidget(self.table)
        self.notes_label = QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setProperty("role", "muted")
        v.addWidget(self.notes_label)
        note = QLabel("Karar yalnızca kaynak belgede yazan sınırla verilir (ölçüm belirsizliği dahil). Kaynak "
                      "yalnızca yaklaşık dış çap veriyorsa sonuç \"sınır yok\" olur; eşleştirme toleransı "
                      "şartname değildir. Doğrulanmış kalibrasyon yoksa GEÇ verilmez (DOĞRULANMADI).")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        v.addWidget(note)
        self._last_rows: list[tuple] = []

    # ------------------------------------------------------------ girdiler
    def set_product(self, product, force: bool = False) -> None:
        """``force``: aynı ürün kataloğda düzenlendiyse sınırları yeniden oku (açılar korunur)."""
        same = (product is None and self.product is None) or (
            product is not None and self.product is not None and product.id == self.product.id)
        if same and not force:
            return
        self.product = product
        if not same:
            self.clear_rotations()
        if product is None:
            self.product_label.setText("Ürün seçilmedi: \"Beklenen kablo\" listesinden seçin.")
        else:
            lo, hi, od, ov = (product["outer_diameter_min_mm"], product["outer_diameter_max_mm"],
                              product["outer_diameter_mm"], product["ovality_max_pct"])
            lim = (f"dış çap {_fmt(lo, 2)}–{_fmt(hi, 2)} mm" if lo is not None or hi is not None
                   else f"dış çap sınırı yok (yaklaşık {_fmt(od, 1)} mm)" if od is not None else "dış çap verisi yok")
            lim += f"; ovalite ≤ %{_fmt(ov, 1)}" if ov is not None else "; ovalite sınırı yok"
            self.product_label.setText(f"Ürün: {product['cable_name']} ({product['manufacturer'] or '—'}) — {lim}")
        self.refresh()

    def update_result(self, result) -> None:
        self.result = result
        self.refresh()

    def set_section(self, section) -> None:
        """Son uç kesit analizi (damar sayısı, yalıtım, kılıf karşılaştırması için). None → temizle."""
        self.section = section
        self.refresh()

    def _paint_qc(self, st: QcStatus | None) -> None:
        color = "#6b6b6b" if st is None else st.color
        self.qc_label.setStyleSheet(f"background: {color}; color: white; font-size: 16pt; font-weight: bold; "
                                    "border-radius: 6px; padding: 4px;")

    # ------------------------------------------------------- döndürerek ovalite
    def add_rotation(self, angle_deg: float | None = None) -> bool:
        r = self.result
        if r is None or r.kind is None or r.kind.value != "SIDE":
            self.rot_label.setText("Döndürerek ovalite yalnızca yan görünüşte (dış çap) alınır.")
            return False
        d = r.diameter_mm if r.diameter_mm.value is not None else r.diameter_px
        if d.value is None:
            self.rot_label.setText("Bu karede ölçülmüş çap yok.")
            return False
        if self.rotations and self.rotations[0][1].unit != d.unit:
            self.rot_label.setText("Önceki açılar başka birimde (ölçek değişti): önce açıları silin.")
            return False
        a = float(self.angle_spin.value() if angle_deg is None else angle_deg)
        self.rotations.append((a, d))
        self.angle_spin.setValue((a + 180.0 / max(MIN_ROTATIONS, 4)) % 360.0)
        self._compute_rotation()
        return True

    def clear_rotations(self) -> None:
        self.rotations.clear()
        self.rotation_shape = None
        self.rot_label.setText(f"Döndürerek ovalite: 0 açı (en az {MIN_ROTATIONS} gerekli)")
        self.refresh()

    def _compute_rotation(self) -> None:
        n = len(self.rotations)
        txt = ", ".join(f"{a:.0f}°: {_fmt(d.value, 3)} {d.unit}" for a, d in self.rotations)
        if n < MIN_ROTATIONS:
            self.rotation_shape = None
            self.rot_label.setText(f"Döndürerek ovalite: {n} açı (en az {MIN_ROTATIONS} gerekli). {txt}")
        else:
            s = ovality_from_rotations([d for _, d in self.rotations], [a for a, _ in self.rotations])
            self.rotation_shape = s
            self.rot_label.setText(
                f"Döndürerek ovalite ({n} açı): {_mv_text(s.ovality_pct, 2)}; D_max {_mv_text(s.d_max)}, "
                f"D_min {_mv_text(s.d_min)}; durum {s.status.value}. " + " ".join(s.notes))
            self.on_log(f"Döndürerek ovalite: {n} açı, {_fmt(s.ovality_pct.value, 2)} %")
        self.refresh()

    # --------------------------------------------------------------- gösterim
    def current_shape(self) -> ShapeResult | None:
        """Karşılaştırmada kullanılan biçim: yan görünüşte dönüş sonucu, uç kesitte canlı elips."""
        if self.rotation_shape is not None:
            return self.rotation_shape
        r = self.result
        shape = getattr(r, "shape", None) if r is not None else None
        if shape is not None and shape.view == "ROUND" and self.perp_check.isChecked():
            shape = confirm_face_perpendicular(shape)
        return shape

    def refresh(self) -> None:
        r = self.result
        shape = self.current_shape()
        self.shape_label.setText(self._shape_text(r, shape))
        self.add_rot_btn.setEnabled(r is not None and r.kind is not None and r.kind.value == "SIDE")
        if self.product is None:
            self.comparisons = []
            self.labels = []
            self.qc_report = None
            self.qc_label.setText("Kalite kararı: — (ürün seçilmedi)")
            self._paint_qc(None)
            self._fill([])
            self.notes_label.setText("")
            return
        dia = None
        if r is not None and r.kind is not None and r.kind.value == "SIDE":
            dia = r.diameter_mm if r.diameter_mm.unit == UNIT_MM else None
        elif r is not None and shape is not None and shape.view == "ROUND":
            dia = shape.d_mean                 # uç kesit: elipsin ortalama çapı
        oval = shape.ovality_pct if shape is not None and shape.ovality_pct.value is not None else None
        try:
            rules = self.rules_provider() or {}
        except ValueError as exc:                  # bozuk kural dosyası: kural yok sayılır, neden yazılır
            log.error("Kalite kuralları okunamadı: %s", exc)
            rules = {}
        rows = product_comparisons(self.product, dia, oval, self.section, rules)
        gate = self.gate_provider()
        self.comparisons = [r[0] for r in rows]
        self.labels = [r[1] for r in rows]
        checks = [from_comparison(c, label, gate, required=req, low_confidence=low) for c, label, req, low in rows]
        self.qc_report = evaluate(checks, gate, self.product.id)
        st = self.qc_report.overall
        self.qc_label.setText(f"Kalite kararı: {st.label_tr}")
        self.qc_label.setToolTip(self.qc_report.summary_tr())
        self._paint_qc(st)
        self._fill(self.comparisons, checks)
        notes = list(self.qc_report.reasons)
        for c, label in zip(self.comparisons, self.labels):
            notes += [f"{label}: {n}" for n in c.notes]
        for ch in checks:
            notes += [f"{ch.label_tr}: {n}" for n in ch.reasons]
        self.notes_label.setText("\n".join(dict.fromkeys(notes)))

    @staticmethod
    def _shape_text(r, shape: ShapeResult | None) -> str:
        if r is None:
            return "Biçim: canlı ölçüm yok."
        if shape is None:
            return "Biçim: bu ölçümde hesaplanmadı."
        if shape.view == "ROTATION":
            return "Biçim: döndürerek ölçülen ovalite kullanılıyor (ayrıntı aşağıda)."
        if shape.view == "SIDE":
            lon = shape.longitudinal or {}
            rng = lon.get("range_pct")
            return ("Yan görünüş: tek görüntüden ovalite ölçülemez; kabloyu çevirip açı ekleyin. "
                    + (f"Görüntüdeki boyuna çap değişimi %{_fmt(rng, 2)}." if rng is not None else ""))
        lines = [f"Biçim ({'uç kesit, elips' if shape.view == 'ROUND' else 'döndürerek'}): ovalite "
                 f"{_mv_text(shape.ovality_pct, 2)}; D_max {_mv_text(shape.d_max)}, D_min {_mv_text(shape.d_min)}; "
                 f"durum {shape.status.value}"]
        if shape.view == "ROUND" and shape.feret_max_px is not None:
            lines.append(f"Feret {_fmt(shape.feret_min_px, 1)}–{_fmt(shape.feret_max_px, 1)} px, dairesellik "
                         f"sapması (tepe-tepe) {_fmt(shape.out_of_roundness_px, 1)} px")
        rd = getattr(shape, "roundness", None) or {}
        if rd.get("mzc_px") is not None:
            mm = f" = {_fmt(rd['mzc_mm'], 3)} mm" if rd.get("mzc_mm") is not None else ""
            txt = (f"Dairesellik (ISO 1101, en küçük bölge): {_fmt(rd['mzc_px'], 2)} px{mm}; "
                   f"en küçük kareler {_fmt(rd['lsc_px'], 2)} px")
            if rd.get("resolved") is False:
                txt += " — ölçüm gürültüsü düzeyinde (gerçek sapma bundan küçük olabilir)"
            lines.append(txt)
        lines += list(shape.notes)
        return "\n".join(lines)

    def _fill(self, comps: list[Comparison], checks=()) -> None:
        rows = []
        checks = list(checks) + [None] * (len(comps) - len(checks))
        for c, ch in zip(comps, checks):
            val = "—" if c.value is None else (f"{_fmt(c.value)} {c.unit}" + (
                f" ± {_fmt(c.expanded_uncertainty)}" if c.expanded_uncertainty is not None else ""))
            if c.lower is None and c.upper is None:
                lim = "—"
            elif c.quantity == "ovality":
                lim = f"≤ {_fmt(c.upper, 1)} %"
            elif c.quantity == "core_count":
                lim = f"= {c.lower:.0f}"
            elif c.upper is None:
                lim = f"≥ {_fmt(c.lower, 3)} mm"
            else:
                lim = f"{_fmt(c.lower, 2) if c.lower is not None else '—'} – {_fmt(c.upper, 2) if c.upper is not None else '—'} mm"
            if c.quantity == "core_count" and c.value is not None:
                val = f"{c.value:.0f}"
            name = ch.label_tr if ch is not None else QUANTITY_TR.get(c.quantity, c.quantity)
            rows.append((name, val, lim, c.verdict, c.limit_source or "—", ch.status if ch is not None else None))
        if rows == self._last_rows:                # canlı akışta gereksiz yeniden çizimi önle
            return
        self._last_rows = rows
        self.table.setRowCount(len(rows))
        for i, (q, val, lim, verdict, src, st) in enumerate(rows):
            for j, text in enumerate((q, val, lim, VERDICT_SHORT.get(verdict, verdict.value), src,
                                      "—" if st is None else st.label_tr)):
                it = QTableWidgetItem(text)
                if j == 3:
                    it.setForeground(QColor(VERDICT_COLORS.get(verdict, "#222222")))
                    it.setToolTip(verdict.label_tr)
                if j == 5 and st is not None:
                    it.setForeground(QColor(st.color))
                self.table.setItem(i, j, it)

    def as_dict(self) -> dict[str, Any] | None:
        """Ölçüm kaydına eklenecek özet (ürün seçili değilse ve biçim yoksa None)."""
        shape = self.current_shape()
        if self.product is None and shape is None:
            return None
        return {"product_id": self.product.id if self.product is not None else None,
                "comparisons": [c.as_dict() for c in self.comparisons],
                "qc": self.qc_report.as_dict() if self.qc_report is not None else None,
                "shape": shape.as_dict() if shape is not None else None,
                "rotations": [{"angle_deg": a, "value": d.value, "unit": d.unit} for a, d in self.rotations],
                "face_perpendicular_confirmed": self.perp_check.isChecked() if shape is not None and
                shape.view == "ROUND" else None}
