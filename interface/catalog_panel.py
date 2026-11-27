"""Kablo kataloğu ekranı: SQLite kayıtları, arama/filtre, ölçüme uyanlar, ayrıntı, içe/dışa aktarma."""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from catalog.cable_catalog import Catalog
from catalog.catalog_db import CatalogDataError, CatalogDB, ProductRecord
from catalog.schema import FIELD_LABELS, FIELD_NAMES, VERI_YOK, MainCategory, Verification
from measurement.catalog_check import CatalogCheckResult

log = logging.getLogger(__name__)

COLUMNS = ("Kablo adı", "Üretici", "Dış çap (mm)", "Eşleşme aralığı (mm)", "Skor", "Aile", "Kategori",
           "Gerilim", "Damar", "Yalıtım / kılıf", "Zırh / ekran", "Standart", "Doğrulama")
COL_SCORE = COLUMNS.index("Skor")

GREEN = QColor(200, 240, 200)
YELLOW = QColor(255, 240, 190)


def _num(v) -> str:
    return VERI_YOK if v is None else f"{v:g}".replace(".", ",")


class _NumItem(QTableWidgetItem):
    """Sayısal sıralama yapan hücre (değer yoksa en sona)."""

    def __init__(self, value: float | None, text: str | None = None) -> None:
        super().__init__(text if text is not None else _num(value))
        self.value = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other) -> bool:  # noqa: D401
        if isinstance(other, _NumItem):
            a = self.value if self.value is not None else float("inf")
            b = other.value if other.value is not None else float("inf")
            return a < b
        return super().__lt__(other)


class CatalogPanel(QWidget):
    expected_selected = pyqtSignal(str)   # katalog kimliği
    catalog_changed = pyqtSignal()        # içe aktarma sonrası

    def __init__(self, db: CatalogDB | None, catalog: Catalog | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.db = db
        self.catalog = catalog
        self._match: dict[str, bool] = {}        # id -> tamamen içinde mi
        self._scores: dict[str, float] = {}
        self._expected_id: str | None = None
        self._text_cache: dict[str | None, str] = {}
        self._records: dict[str, ProductRecord] = {}
        self._ranges: dict[str, tuple[float, float]] = {}
        self._range_src: dict[str, str] = {}

        self.search = QLineEdit()
        self.search.setPlaceholderText("Ara: N2XY, 4x16, HES, XLPE, zırhlı…")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(220)
        self.category = QComboBox()
        self.category.addItem("Tüm kategoriler", None)
        for c in MainCategory:
            self.category.addItem(c.label_tr, c.value)
        self.manufacturer = QComboBox()
        self.manufacturer.addItem("Tüm üreticiler", None)
        self.only_matches = QCheckBox("Yalnızca ölçüme uyanlar")
        self.count_label = QLabel()
        self.import_button = QPushButton("İçe aktar (CSV/Excel)…")
        self.export_button = QPushButton("Dışa aktar (CSV/Excel)…")
        self.coverage_label = QLabel()
        self.coverage_label.setWordWrap(True)
        self.coverage_label.setStyleSheet("color: #444; font-size: 11px;")

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        # ResizeToContents her hücre değişiminde tabloyu yeniden ölçer ve canlı vurgulamada
        # GUI'yi/GIL'i kilitler; genişlikler bir kez doldurulduktan sonra ayarlanır.
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        self.details.setMinimumWidth(260)
        self.details.setPlaceholderText("Ayrıntı için bir satır seçin.")

        legend = QLabel(
            "<span style='background:#c8f0c8'>&nbsp;yeşil&nbsp;</span> ölçüm kaydın eşleşme aralığında, "
            "<span style='background:#fff0be'>&nbsp;sarı&nbsp;</span> sınırda, <b>kalın</b> = beklenen tip. "
            "Skor yalnızca dış çap tutarlılığıdır. Çift tık: beklenen tip olarak seç. "
            "Boş alanlar <b>VERİ YOK</b> (üretici belgesinde yok; tahmin edilmez)."
        )
        legend.setWordWrap(True)
        self.disclaimer = QLabel()
        self.disclaimer.setWordWrap(True)
        self.disclaimer.setStyleSheet("color: #7a4a00; font-size: 11px;")

        top = QHBoxLayout()
        top.addWidget(self.search, 3)
        top.addWidget(self.category, 1)
        top.addWidget(self.manufacturer, 1)
        top.addWidget(self.only_matches)
        top.addWidget(self.count_label)
        io = QHBoxLayout()
        io.addWidget(self.import_button)
        io.addWidget(self.export_button)
        io.addWidget(self.coverage_label, 1)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(self.details)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(legend)
        lay.addWidget(split, 1)
        lay.addLayout(io)
        lay.addWidget(self.disclaimer)

        self.search.textChanged.connect(self.apply_filter)
        self.category.currentIndexChanged.connect(self.apply_filter)
        self.manufacturer.currentIndexChanged.connect(self.apply_filter)
        self.only_matches.toggled.connect(self.apply_filter)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.itemSelectionChanged.connect(self._show_details)
        self.import_button.clicked.connect(self.on_import)
        self.export_button.clicked.connect(self.on_export)
        self.import_button.setEnabled(db is not None)
        self.export_button.setEnabled(db is not None)
        self.reload(catalog)

    # ------------------------------------------------------------------

    def reload(self, catalog: Catalog | None) -> None:
        self.catalog = catalog
        self._text_cache.clear()
        self._match, self._scores, self._expected_id = {}, {}, None
        self._records = {p.id: p for p in self.db.products()} if self.db is not None else {}
        entries = catalog.entries if catalog is not None else ()
        self._ranges = {e.id: (e.outer_diameter_min_mm, e.outer_diameter_max_mm) for e in entries}
        self._range_src = {e.id: e.range_source for e in entries}
        cur = self.manufacturer.currentData()
        self.manufacturer.blockSignals(True)
        self.manufacturer.clear()
        self.manufacturer.addItem("Tüm üreticiler", None)
        for m in (self.db.manufacturers() if self.db is not None else []):
            self.manufacturer.addItem(m, m)
        self.manufacturer.setCurrentIndex(max(self.manufacturer.findData(cur), 0))
        self.manufacturer.blockSignals(False)
        self.disclaimer.setText(("⚠ " + catalog.disclaimer) if catalog is not None else "Katalog yüklenemedi.")
        self._update_coverage()
        self._fill()
        self.apply_filter()

    def _update_coverage(self) -> None:
        if self.db is None:
            self.coverage_label.setText("")
            return
        cov = self.db.coverage()
        empty = [c["code"] for c in cov if c["n"] == 0]
        self.coverage_label.setText(
            f"Kaynaklı kayıt: {self.db.count()} | {len(cov) - len(empty)}/{len(cov)} ailede veri var. "
            f"Henüz kaynaklı verisi olmayan aileler: {', '.join(empty)}")

    def _fill(self) -> None:
        recs = list(self._records.values())
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(recs))
        for row, p in enumerate(recs):
            rng = self._ranges.get(p.id)
            rng_text = f"{_num(round(rng[0], 2))} – {_num(round(rng[1], 2))}" if rng else VERI_YOK
            try:
                cat_label = MainCategory(p["main_category"]).label_tr
            except ValueError:
                cat_label = p["main_category"]
            ver = p["verification"]
            values = [
                QTableWidgetItem(p["cable_name"]),
                QTableWidgetItem(p.display("manufacturer")),
                _NumItem(p["outer_diameter_mm"]),
                _NumItem(rng[0] if rng else None, rng_text),
                _NumItem(None, ""),
                QTableWidgetItem(p["family"]),
                QTableWidgetItem(cat_label),
                QTableWidgetItem(p.display("rated_voltage")),
                _NumItem(p["core_count"]),
                QTableWidgetItem(f"{p.display('insulation_material')} / {p.display('sheath_material')}"),
                QTableWidgetItem(f"{p.display('armour_info')} / {p.display('screen_info')}"),
                QTableWidgetItem(p.display("standard")),
                QTableWidgetItem(Verification(ver).label_tr if ver else VERI_YOK),
            ]
            values[0].setData(Qt.UserRole, p.id)
            values[0].setToolTip(f"{p.id}\nKaynak: {p.display('manufacturer_doc')}")
            if rng:
                values[3].setToolTip(self._range_src.get(p.id, ""))
            for col, item in enumerate(values):
                self.table.setItem(row, col, item)
        self.table.setSortingEnabled(True)
        self.table.sortItems(COLUMNS.index("Dış çap (mm)"), Qt.AscendingOrder)
        self.table.resizeColumnsToContents()
        for col in (COLUMNS.index("Zırh / ekran"), COLUMNS.index("Standart")):
            self.table.setColumnWidth(col, min(self.table.columnWidth(col), 260))

    def _row_id(self, row: int) -> str | None:
        item = self.table.item(row, 0)
        return item.data(Qt.UserRole) if item is not None else None

    def _entry_text(self, row: int) -> str:
        eid = self._row_id(row)
        text = self._text_cache.get(eid)
        if text is None:
            p = self._records.get(eid)
            parts = [self.table.item(row, c).text() for c in range(self.table.columnCount())]
            if p is not None:
                parts += [str(p[n]) for n in FIELD_NAMES if p[n] is not None]
            text = " ".join(parts).lower().replace("×", "x")
            self._text_cache[eid] = text
        return text

    def apply_filter(self) -> None:
        q = self.search.text().strip().lower().replace("×", "x")
        cat = self.category.currentData()
        man = self.manufacturer.currentData()
        shown = 0
        for row in range(self.table.rowCount()):
            eid = self._row_id(row)
            p = self._records.get(eid)
            visible = True
            if q and not all(tok in self._entry_text(row) for tok in q.split()):
                visible = False
            if cat is not None and (p is None or p["main_category"] != cat):
                visible = False
            if man is not None and (p is None or p["manufacturer"] != man):
                visible = False
            if self.only_matches.isChecked() and eid not in self._match:
                visible = False
            self.table.setRowHidden(row, not visible)
            shown += visible
        self.count_label.setText(f"{shown} / {self.table.rowCount()} kayıt"
                                 + (f" — {len(self._match)} tanesi ölçüme uyuyor" if self._match else ""))

    def set_check_result(self, result: CatalogCheckResult | None) -> None:
        match = {c.entry.id: c.fully_inside for c in result.candidates} if result else {}
        scores = {c.entry.id: round(c.score, 2) for c in result.candidates} if result else {}
        expected = result.expected.id if result is not None and result.expected else None
        if match == self._match and expected == self._expected_id and scores == self._scores:
            return
        old_match, old_expected, old_scores = self._match, self._expected_id, self._scores
        self._match, self._expected_id, self._scores = match, expected, scores
        bold = QFont()
        bold.setBold(True)
        normal = QFont()
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        try:
            for row in range(self.table.rowCount()):
                eid = self._row_id(row)
                s_new = scores.get(eid)
                if old_scores.get(eid) != s_new:
                    it = self.table.item(row, COL_SCORE)
                    it.value = s_new
                    it.setText(f"%{s_new * 100:.0f}" if s_new is not None else "")
                if old_match.get(eid, "yok") == match.get(eid, "yok") and \
                        (eid == old_expected) == (eid == expected):
                    continue            # yalnızca durumu değişen satırlar yeniden boyanır
                brush = QBrush(GREEN if match.get(eid) else YELLOW) if eid in match else QBrush()
                for col in range(self.table.columnCount()):
                    it = self.table.item(row, col)
                    it.setBackground(brush)
                    it.setFont(bold if eid == expected else normal)
        finally:
            self.table.setSortingEnabled(sorting)
            self.table.setUpdatesEnabled(True)
        self.apply_filter()
        if set(match) != set(old_match) or expected != old_expected:
            self._scroll_to_first_match()

    def _scroll_to_first_match(self) -> None:
        """Uyan kayıtlar tablonun altında kalmasın: beklenen tipe, yoksa en yüksek skorluya kaydır."""
        target, best = None, -1.0
        for row in range(self.table.rowCount()):
            if self.table.isRowHidden(row):
                continue
            eid = self._row_id(row)
            if eid == self._expected_id:
                target = row
                break
            if eid in self._scores and self._scores[eid] > best:
                target, best = row, self._scores[eid]
        if target is not None:
            self.table.scrollToItem(self.table.item(target, 0), QAbstractItemView.PositionAtTop)

    def visible_ids(self) -> list[str]:
        return [self._row_id(r) for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]

    def details_html(self, eid: str) -> str:
        p = self._records.get(eid)
        if p is None:
            return ""
        rows = []
        for n in FIELD_NAMES:
            val = p.display(n)
            if n == "manufacturer_doc" and val.startswith("http"):
                url = val.split(" ")[0]
                val = f"<a href='{url}'>{val}</a>"
            style = " style='color:#999'" if val == VERI_YOK else ""
            rows.append(f"<tr><td><b>{FIELD_LABELS[n]}</b></td><td{style}>{val}</td></tr>")
        if eid in self._range_src:
            rows.append(f"<tr><td><b>Eşleşme aralığı</b></td><td>{self._range_src[eid]}</td></tr>")
        return "<table cellspacing='2'>" + "".join(rows) + "</table>"

    def _show_details(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.details.setHtml(self.details_html(self._row_id(rows[0].row())))

    def _on_double_click(self, row: int, _col: int) -> None:
        eid = self._row_id(row)
        if eid:
            self.expected_selected.emit(eid)

    # ---- içe / dışa aktarma ---------------------------------------------

    def import_file(self, path: str | Path) -> tuple[int, list[str]]:
        assert self.db is not None
        path = Path(path)
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            n, errors = self.db.import_xlsx(path)
        else:
            n, errors = self.db.import_csv(path)
        self.catalog_changed.emit()
        return n, errors

    def export_file(self, path: str | Path) -> Path:
        assert self.db is not None
        path = Path(path)
        return self.db.export_xlsx(path) if path.suffix.lower() == ".xlsx" else self.db.export_csv(path)

    def on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Katalog içe aktar", "",
                                              "Katalog (*.csv *.xlsx);;CSV (*.csv);;Excel (*.xlsx)")
        if not path:
            return
        try:
            n, errors = self.import_file(path)
        except (OSError, CatalogDataError, ValueError) as exc:
            QMessageBox.warning(self, "İçe aktarma", f"İçe aktarılamadı: {exc}")
            return
        msg = f"{n} kayıt eklendi/güncellendi."
        if errors:
            msg += f"\n{len(errors)} satır atlandı:\n" + "\n".join(errors[:15])
        QMessageBox.information(self, "İçe aktarma", msg)

    def on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Katalog dışa aktar", "kablo_katalogu.xlsx",
                                              "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            out = self.export_file(path)
        except (OSError, CatalogDataError) as exc:
            QMessageBox.warning(self, "Dışa aktarma", f"Yazılamadı: {exc}")
            return
        QMessageBox.information(self, "Dışa aktarma", f"Yazıldı: {out}")
