"""Kablo kataloğu tablosu: arama, kategori filtresi, ölçüme uyanları vurgulama."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from catalog.cable_catalog import Catalog
from measurement.catalog_check import CatalogCheckResult

CATEGORY_TR = {
    "enerji_tesisat": "Enerji – tesisat",
    "enerji_bukulgen": "Enerji – bükülgen (kordon)",
    "enerji_halojensiz": "Enerji – halojensiz",
    "enerji_orta_kesit": "Enerji – 0,6/1 kV",
    "enerji_solar": "Güneş (PV)",
    "haberlesme_koaksiyel": "Koaksiyel",
    "haberlesme_veri": "Veri (LAN)",
    "haberlesme_telefon": "Telefon / sinyal",
    "haberlesme_yangin": "Yangın alarm",
    "kumanda": "Kumanda / data",
}

COLUMNS = ("Tanım", "Nominal Ø (mm)", "Min Ø (mm)", "Maks Ø (mm)", "Aile", "Kategori",
           "Standart", "Gerilim", "Açıklama", "Doğrulandı")

GREEN = QColor(200, 240, 200)
YELLOW = QColor(255, 240, 190)


class _NumItem(QTableWidgetItem):
    """Sayısal sıralama yapan hücre."""

    def __init__(self, value: float) -> None:
        super().__init__(f"{value:.2f}".replace(".", ","))
        self.value = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other) -> bool:  # noqa: D401
        if isinstance(other, _NumItem):
            return self.value < other.value
        return super().__lt__(other)


class CatalogPanel(QWidget):
    expected_selected = pyqtSignal(str)   # katalog kimliği

    def __init__(self, catalog: Catalog | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.catalog = catalog
        self._match: dict[str, bool] = {}       # id -> tamamen içinde mi
        self._expected_id: str | None = None
        self._text_cache: dict[str | None, str] = {}

        self.search = QLineEdit()
        self.search.setPlaceholderText("Ara: NYM, 3x2,5, TTR, koaksiyel, Cat6, H07RN-F…")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(240)
        self.category = QComboBox()
        self.category.addItem("Tüm kategoriler", None)
        self.only_matches = QCheckBox("Yalnızca ölçüme uyanlar")
        self.count_label = QLabel()
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(False)
        hh = self.table.horizontalHeader()
        # ResizeToContents her hücre değişiminde tüm tabloyu yeniden ölçer (canlı vurgulamada
        # GUI'yi ve GIL'i kilitler); genişlikler bir kez doldurulduktan sonra ayarlanır.
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setStretchLastSection(False)
        legend = QLabel(
            "<span style='background:#c8f0c8'>&nbsp;yeşil&nbsp;</span> ölçüm tipin aralığında, "
            "<span style='background:#fff0be'>&nbsp;sarı&nbsp;</span> sınırda, <b>kalın</b> = beklenen tip. "
            "Satıra çift tıklayınca beklenen tip olarak seçilir."
        )
        disclaimer = QLabel(
            ("⚠ " + catalog.disclaimer) if catalog is not None else "Katalog yüklenemedi."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #7a4a00; font-size: 11px;")

        top = QHBoxLayout()
        top.addWidget(self.search, 3)
        top.addWidget(self.category, 1)
        top.addWidget(self.only_matches)
        top.addWidget(self.count_label)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(legend)
        lay.addWidget(self.table, 1)
        lay.addWidget(disclaimer)

        if catalog is not None:
            cats = sorted({e.category for e in catalog.entries})
            for c in cats:
                self.category.addItem(CATEGORY_TR.get(c, c), c)
            self._fill()
        self.search.textChanged.connect(self.apply_filter)
        self.category.currentIndexChanged.connect(self.apply_filter)
        self.only_matches.toggled.connect(self.apply_filter)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.apply_filter()

    # ------------------------------------------------------------------

    def _fill(self) -> None:
        assert self.catalog is not None
        entries = self.catalog.entries
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(entries))
        for row, e in enumerate(entries):
            values = [
                QTableWidgetItem(e.designation),
                _NumItem(e.outer_diameter_nominal_mm),
                _NumItem(e.outer_diameter_min_mm),
                _NumItem(e.outer_diameter_max_mm),
                QTableWidgetItem(e.family),
                QTableWidgetItem(CATEGORY_TR.get(e.category, e.category)),
                QTableWidgetItem(e.standard),
                QTableWidgetItem(e.voltage),
                QTableWidgetItem(e.description),
                QTableWidgetItem("evet" if e.verified else "hayır (nominal)"),
            ]
            values[0].setData(Qt.UserRole, e.id)
            values[0].setToolTip(f"{e.id}\nAralık kaynağı: {e.range_source}")
            for col, item in enumerate(values):
                self.table.setItem(row, col, item)
        self.table.setSortingEnabled(True)
        self.table.sortItems(COLUMNS.index("Nominal Ø (mm)"), Qt.AscendingOrder)
        self.table.resizeColumnsToContents()
        self.table.setColumnWidth(COLUMNS.index("Açıklama"),
                                  min(self.table.columnWidth(COLUMNS.index("Açıklama")), 420))

    def _row_id(self, row: int) -> str | None:
        item = self.table.item(row, 0)
        return item.data(Qt.UserRole) if item is not None else None

    def _entry_text(self, row: int) -> str:
        eid = self._row_id(row)
        text = self._text_cache.get(eid)
        if text is None:
            text = " ".join(self.table.item(row, c).text()
                            for c in range(self.table.columnCount())).lower().replace("×", "x")
            self._text_cache[eid] = text
        return text

    def apply_filter(self) -> None:
        if self.catalog is None:
            return
        q = self.search.text().strip().lower().replace("×", "x")
        cat = self.category.currentData()
        id_to_cat = {e.id: e.category for e in self.catalog.entries}
        shown = 0
        for row in range(self.table.rowCount()):
            eid = self._row_id(row)
            visible = True
            if q and not all(tok in self._entry_text(row) for tok in q.split()):
                visible = False
            if cat is not None and id_to_cat.get(eid) != cat:
                visible = False
            if self.only_matches.isChecked() and eid not in self._match:
                visible = False
            self.table.setRowHidden(row, not visible)
            shown += visible
        self.count_label.setText(f"{shown} / {self.table.rowCount()} tip"
                                 + (f" — {len(self._match)} tanesi ölçüme uyuyor" if self._match else ""))

    def set_check_result(self, result: CatalogCheckResult | None) -> None:
        match = {c.entry.id: c.fully_inside for c in result.candidates} if result else {}
        expected = result.expected.id if result is not None and result.expected else None
        if match == self._match and expected == self._expected_id:
            return
        old_match, old_expected = self._match, self._expected_id
        self._match, self._expected_id = match, expected
        bold = QFont()
        bold.setBold(True)
        normal = QFont()
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        try:
            for row in range(self.table.rowCount()):
                eid = self._row_id(row)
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
        """Uyan tipler tablonun altında kalmasın: beklenen tipe, yoksa ilk uyana kaydır."""
        target = None
        for row in range(self.table.rowCount()):
            eid = self._row_id(row)
            if eid == self._expected_id and not self.table.isRowHidden(row):
                target = row
                break
            if target is None and eid in self._match and not self.table.isRowHidden(row):
                target = row
        if target is not None:
            self.table.scrollToItem(self.table.item(target, 0), QAbstractItemView.PositionAtTop)

    def visible_ids(self) -> list[str]:
        return [self._row_id(r) for r in range(self.table.rowCount()) if not self.table.isRowHidden(r)]

    def _on_double_click(self, row: int, _col: int) -> None:
        eid = self._row_id(row)
        if eid:
            self.expected_selected.emit(eid)
