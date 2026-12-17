"""Kablo kataloğu sayfası (v0.29, KabloSeç düzeni).

Önceki KabloSeç uygulamasındaki katalog sekmesi örnek alındı: üstte özet kartları, tek satır arama + süzgeçler +
kayıt sayısı, "＋ Ekle / ✎ Düzenle / 🗑 Sil" düğmeleri, sade tablo ve sağda seçili kablonun ayrıntı kartı.
Elle eklenen/düzenlenen kayıtta ölçü varsa üretici, belge ve veri kaynağı zorunludur (kaynaksız ölçü yazılmaz).
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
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
from catalog.schema import (
    FIELD_LABELS,
    FIELD_NAMES,
    VERI_YOK,
    MainCategory,
    Verification,
)
from measurement.catalog_check import CatalogCheckResult

log = logging.getLogger(__name__)

COLUMNS = ("Kablo adı", "Aile", "Yapı", "Kesit (mm²)", "Damar", "Dış çap (mm)", "Eşleşme aralığı (mm)", "Skor",
           "Gerilim", "İletken", "Üretici", "Doğrulama")
COL_SCORE = COLUMNS.index("Skor")

# Koyu temada da okunur vurgu: açık zemin + koyu yazı
GREEN = QColor("#A7F3D0")
YELLOW = QColor("#FDE68A")
DARK_TEXT = QColor("#0F172A")

CONDUCTORS = ("Bakır", "Alüminyum")

# Ekle/Düzenle formundaki alanlar (alan adı, etiket, sayısal mı)
FORM_FIELDS: tuple[tuple[str, str, bool], ...] = (
    ("cable_name", "Kablo adı *", False),
    ("manufacturer", "Üretici", False),
    ("construction", "Yapı (ör. 3x2,5)", False),
    ("cross_section_mm2", "İletken kesiti (mm²)", True),
    ("core_count", "Damar sayısı", True),
    ("rated_voltage", "Anma gerilimi (ör. 0,6/1 kV)", False),
    ("outer_diameter_mm", "Dış çap (mm)", True),
    ("outer_diameter_min_mm", "Dış çap min (mm)", True),
    ("outer_diameter_max_mm", "Dış çap maks (mm)", True),
    ("insulation_material", "Yalıtım malzemesi", False),
    ("sheath_material", "Dış kılıf malzemesi", False),
    ("standard", "Standart", False),
    ("manufacturer_doc", "Üretici belgesi (bağlantı / sayfa)", False),
    ("data_source", "Veri kaynağı (nereden aktarıldı)", False),
)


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


def _stat_card(title: str) -> tuple[QFrame, QLabel]:
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(12, 8, 12, 8)
    lay.setSpacing(2)
    t = QLabel(title)
    t.setObjectName("cardTitle")
    v = QLabel("—")
    v.setObjectName("valueMid")
    lay.addWidget(t)
    lay.addWidget(v)
    return frame, v


class CatalogEntryDialog(QDialog):
    """＋ Ekle / ✎ Düzenle formu. Kaydetmeden önce ``normalize_record`` kurallarıyla denetlenir."""

    def __init__(self, families: list[dict], record: dict | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Kabloyu düzenle" if record else "Kataloğa kablo ekle")
        self.base = dict(record or {})
        self.family = QComboBox()
        self._category = {f["code"]: f["main_category"] for f in families}
        for f in families:
            self.family.addItem(f"{f['code']} — {f['alt_names']}" if f.get("alt_names") else f["code"], f["code"])
        self.conductor = QComboBox()
        self.conductor.addItem(VERI_YOK, None)
        for c in CONDUCTORS:
            self.conductor.addItem(c, c)
        self.edits: dict[str, QLineEdit] = {}
        form = QFormLayout()
        form.addRow("Aile *", self.family)
        for name, label, _numeric in FORM_FIELDS:
            e = QLineEdit()
            v = self.base.get(name)
            if v is not None:
                e.setText(_num(v) if isinstance(v, (int, float)) else str(v))
            if name in ("manufacturer_doc", "data_source"):
                e.setPlaceholderText("Ölçü girdiyseniz zorunlu")
            self.edits[name] = e
            form.addRow(label, e)
            if name == "rated_voltage":
                form.addRow("İletken", self.conductor)
        self.notes = QPlainTextEdit(self.base.get("notes") or "")
        self.notes.setFixedHeight(60)
        form.addRow("Notlar", self.notes)
        if record:
            i = self.family.findData(record.get("family"))
            self.family.setCurrentIndex(max(i, 0))
            self.conductor.setCurrentIndex(max(self.conductor.findData(record.get("conductor_material")), 0))
        info = QLabel("Boş bırakılan alan <b>VERİ YOK</b> olarak kalır; tahmin yazılmaz. Ölçü değeri girilen "
                      "kayıtta üretici, belge ve veri kaynağı zorunludur.")
        info.setWordWrap(True)
        info.setProperty("role", "muted")
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#F87171;")
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("Kaydet")
        buttons.button(QDialogButtonBox.Cancel).setText("Vazgeç")
        buttons.accepted.connect(self._try_accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(info)
        lay.addWidget(self.error)
        lay.addWidget(buttons)
        self.result_record: dict | None = None

    def values(self) -> dict:
        rec = dict(self.base)
        fam = self.family.currentData()
        if fam:
            rec["family"], rec["main_category"] = fam, self._category[fam]
        for name, _label, _numeric in FORM_FIELDS:
            rec[name] = self.edits[name].text().strip() or None
        rec["conductor_material"] = self.conductor.currentData()
        rec["notes"] = self.notes.toPlainText().strip() or None
        return rec

    def _try_accept(self) -> None:
        from catalog.catalog_db import normalize_record

        if not self.edits["cable_name"].text().strip() or not self.family.currentData():
            self.error.setText("Kablo adı ve aile zorunlu.")
            return
        try:
            normalize_record(self.values())
        except (CatalogDataError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        self.result_record = self.values()
        self.accept()


class CatalogPanel(QWidget):
    expected_selected = pyqtSignal(str)   # katalog kimliği
    catalog_changed = pyqtSignal()        # içe aktarma / ekleme / düzenleme / silme sonrası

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

        # ---- özet kartları
        cards = QHBoxLayout()
        c1, self.stat_records = _stat_card("Kayıtlı kablo")
        c2, self.stat_families = _stat_card("Kablo ailesi")
        c3, self.stat_makers = _stat_card("Üretici")
        c4, self.stat_matches = _stat_card("Son ölçüme uyan")
        for c in (c1, c2, c3, c4):
            cards.addWidget(c)

        # ---- arama + süzgeçler (KabloSeç: Ara… + iletken + sayı)
        self.search = QLineEdit()
        self.search.setPlaceholderText("🔍 Ara: N2XY, 4x16, NYM 3x2,5, XLPE, zırhlı…")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(240)
        self.family = QComboBox()
        self.family.addItem("Tüm aileler", None)
        self.conductor = QComboBox()
        self.conductor.addItem("İletken: Tümü", None)
        for c in CONDUCTORS:
            self.conductor.addItem(c, c)
        self.category = QComboBox()
        self.category.addItem("Tüm kategoriler", None)
        for c in MainCategory:
            self.category.addItem(c.label_tr, c.value)
        self.manufacturer = QComboBox()
        self.manufacturer.addItem("Tüm üreticiler", None)
        self.only_matches = QCheckBox("Yalnızca ölçüme uyanlar")
        self.count_label = QLabel()
        self.count_label.setProperty("role", "muted")
        self.clear_filters_button = QPushButton("Süzgeçleri temizle")
        self.clear_filters_button.setObjectName("ghost")

        # ---- işlem düğmeleri
        self.add_button = QPushButton("＋ Ekle")
        self.add_button.setObjectName("primary")
        self.edit_button = QPushButton("✎ Düzenle")
        self.delete_button = QPushButton("🗑 Sil")
        self.delete_button.setObjectName("danger")
        self.expected_button = QPushButton("★ Beklenen kablo yap")
        self.expected_button.setToolTip("Seçili kabloyu ölçümde beklenen tip yapar (çift tık ile aynı).")
        self.import_button = QPushButton("⇩ İçe aktar (CSV/Excel)…")
        self.export_button = QPushButton("⇧ Dışa aktar (CSV/Excel)…")
        self.coverage_label = QLabel()
        self.coverage_label.setWordWrap(True)
        self.coverage_label.setProperty("role", "muted")

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        # ResizeToContents her hücre değişiminde tabloyu yeniden ölçer ve canlı vurgulamada
        # GUI'yi/GIL'i kilitler; genişlikler bir kez doldurulduktan sonra ayarlanır.
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.detail_title = QLabel("Kablo seçin")
        self.detail_title.setObjectName("cardTitle")
        self.detail_title.setWordWrap(True)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        self.details.setMinimumWidth(300)
        self.details.setPlaceholderText("Ayrıntı için tablodan bir satır seçin.")
        detail_card = QFrame()
        detail_card.setObjectName("card")
        dl = QVBoxLayout(detail_card)
        dl.setContentsMargins(10, 10, 10, 10)
        dl.addWidget(self.detail_title)
        dl.addWidget(self.details, 1)

        legend = QLabel(
            "<span style='background:#A7F3D0;color:#0F172A'>&nbsp;yeşil&nbsp;</span> ölçüm kaydın eşleşme "
            "aralığında, <span style='background:#FDE68A;color:#0F172A'>&nbsp;sarı&nbsp;</span> sınırda, "
            "<b>kalın</b> = beklenen tip. Skor yalnızca dış çap tutarlılığıdır. Boş alanlar <b>VERİ YOK</b> "
            "(üretici belgesinde yok; tahmin edilmez).")
        legend.setWordWrap(True)
        legend.setProperty("role", "muted")
        self.disclaimer = QLabel()
        self.disclaimer.setWordWrap(True)
        self.disclaimer.setProperty("role", "muted")

        filt_frame = QFrame()
        filt_frame.setObjectName("panel")
        fl = QVBoxLayout(filt_frame)
        fl.setContentsMargins(10, 8, 10, 8)
        r1 = QHBoxLayout()
        r1.addWidget(self.search, 3)
        r1.addWidget(self.family, 1)
        r1.addWidget(self.conductor)
        r1.addWidget(self.category)
        r1.addWidget(self.manufacturer)
        r2 = QHBoxLayout()
        for b in (self.add_button, self.edit_button, self.delete_button, self.expected_button):
            r2.addWidget(b)
        r2.addSpacing(12)
        r2.addWidget(self.only_matches)
        r2.addWidget(self.clear_filters_button)
        r2.addStretch(1)
        r2.addWidget(self.count_label)
        fl.addLayout(r1)
        fl.addLayout(r2)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.table)
        split.addWidget(detail_card)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        io = QHBoxLayout()
        io.addWidget(self.import_button)
        io.addWidget(self.export_button)
        io.addWidget(self.coverage_label, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addLayout(cards)
        lay.addWidget(filt_frame)
        lay.addWidget(split, 1)
        lay.addWidget(legend)
        lay.addLayout(io)
        lay.addWidget(self.disclaimer)

        for combo in (self.family, self.conductor, self.category, self.manufacturer):
            combo.currentIndexChanged.connect(self.apply_filter)
        self.search.textChanged.connect(self.apply_filter)
        self.only_matches.toggled.connect(self.apply_filter)
        self.clear_filters_button.clicked.connect(self.clear_filters)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.itemSelectionChanged.connect(self._show_details)
        self.add_button.clicked.connect(self.on_add)
        self.edit_button.clicked.connect(self.on_edit)
        self.delete_button.clicked.connect(self.on_delete)
        self.expected_button.clicked.connect(self.on_make_expected)
        self.import_button.clicked.connect(self.on_import)
        self.export_button.clicked.connect(self.on_export)
        for b in (self.import_button, self.export_button, self.add_button):
            b.setEnabled(db is not None)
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
        cur_f = self.family.currentData()
        fams = sorted({p["family"] for p in self._records.values() if p["family"]})
        self.family.blockSignals(True)
        self.family.clear()
        self.family.addItem("Tüm aileler", None)
        for f in fams:
            self.family.addItem(f, f)
        self.family.setCurrentIndex(max(self.family.findData(cur_f), 0))
        self.family.blockSignals(False)
        self.stat_records.setText(str(len(self._records)))
        self.stat_families.setText(str(len(fams)))
        self.stat_makers.setText(str(self.manufacturer.count() - 1))
        self.disclaimer.setText(("⚠ " + catalog.disclaimer) if catalog is not None else "Katalog yüklenemedi.")
        self._update_coverage()
        self._fill()
        self.apply_filter()
        self._show_details()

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
                QTableWidgetItem(p["family"]),
                QTableWidgetItem(p.display("construction")),
                _NumItem(p["cross_section_mm2"]),
                _NumItem(p["core_count"]),
                _NumItem(p["outer_diameter_mm"]),
                _NumItem(rng[0] if rng else None, rng_text),
                _NumItem(None, ""),
                QTableWidgetItem(p.display("rated_voltage")),
                QTableWidgetItem(p.display("conductor_material")),
                QTableWidgetItem(p.display("manufacturer")),
                QTableWidgetItem(Verification(ver).label_tr if ver else VERI_YOK),
            ]
            values[1].setToolTip(cat_label)
            values[0].setData(Qt.UserRole, p.id)
            values[0].setToolTip(f"{p.id}\nKaynak: {p.display('manufacturer_doc')}")
            if rng:
                values[6].setToolTip(self._range_src.get(p.id, ""))
            for col, item in enumerate(values):
                self.table.setItem(row, col, item)
        self.table.setSortingEnabled(True)
        self.table.sortItems(COLUMNS.index("Dış çap (mm)"), Qt.AscendingOrder)
        self.table.resizeColumnsToContents()
        caps = {"Kablo adı": 190, "Aile": 110, "Yapı": 110, "Kesit (mm²)": 90, "Damar": 64, "Dış çap (mm)": 108,
                "Eşleşme aralığı (mm)": 150, "Skor": 64, "Gerilim": 110, "İletken": 90, "Üretici": 130,
                "Doğrulama": 220}
        for col, name in enumerate(COLUMNS):
            w = self.table.columnWidth(col)
            self.table.setColumnWidth(col, max(min(w, caps[name]), 60 if name == "Skor" else 0))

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
        fam = self.family.currentData()
        cond = self.conductor.currentData()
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
            if fam is not None and (p is None or p["family"] != fam):
                visible = False
            if cond is not None and (p is None or p["conductor_material"] != cond):
                visible = False
            if self.only_matches.isChecked() and eid not in self._match:
                visible = False
            self.table.setRowHidden(row, not visible)
            shown += visible
        self.count_label.setText(f"{shown} / {self.table.rowCount()} kayıt"
                                 + (f" — {len(self._match)} tanesi ölçüme uyuyor" if self._match else ""))
        self.stat_matches.setText(str(len(self._match)) if self._match else "—")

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
                fg = QBrush(DARK_TEXT) if eid in match else QBrush()
                for col in range(self.table.columnCount()):
                    it = self.table.item(row, col)
                    it.setBackground(brush)
                    it.setForeground(fg)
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

    def selected_id(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        return self._row_id(rows[0].row()) if rows else None

    def select_id(self, eid: str) -> bool:
        for row in range(self.table.rowCount()):
            if self._row_id(row) == eid:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                return True
        return False

    def _show_details(self) -> None:
        eid = self.selected_id()
        has = eid is not None
        self.edit_button.setEnabled(has and self.db is not None)
        self.delete_button.setEnabled(has and self.db is not None)
        self.expected_button.setEnabled(has)
        if not has:
            self.detail_title.setText("Kablo seçin")
            return
        p = self._records.get(eid)
        if p is not None:
            od = p["outer_diameter_mm"]
            self.detail_title.setText(f"{p['cable_name']}  ·  {p.display('manufacturer')}"
                                      + (f"  ·  Ø {_num(od)} mm" if od is not None else ""))
        self.details.setHtml(self.details_html(eid))

    def clear_filters(self) -> None:
        for w in (self.family, self.conductor, self.category, self.manufacturer):
            w.blockSignals(True)
            w.setCurrentIndex(0)
            w.blockSignals(False)
        self.only_matches.blockSignals(True)
        self.only_matches.setChecked(False)
        self.only_matches.blockSignals(False)
        self.search.setText("")
        self.apply_filter()

    # ---- ekle / düzenle / sil (KabloSeç düğmeleri) ------------------------

    def add_record(self, raw: dict) -> str:
        """Yeni kayıt ekler (aynı kimlik varsa reddeder). Dönüş: kayıt kimliği."""
        assert self.db is not None
        from catalog.catalog_db import normalize_record

        rec = normalize_record(raw)
        if self.db.get(rec["id"]) is not None:
            raise CatalogDataError(f"Bu kablo zaten katalogda: {rec['id']} (Düzenle'yi kullanın)")
        eid = self.db.upsert(rec)
        self.catalog_changed.emit()
        return eid

    def update_record(self, eid: str, raw: dict) -> str:
        """Var olan kaydı değiştirir; kimlik aynı kalır."""
        assert self.db is not None
        old = self.db.get(eid)
        if old is None:
            raise CatalogDataError(f"Kayıt bulunamadı: {eid}")
        rec = dict(old.data) if hasattr(old, "data") else {n: old[n] for n in FIELD_NAMES}
        rec.update(raw)
        rec["id"] = eid
        new_id = self.db.upsert(rec)
        self.catalog_changed.emit()
        return new_id

    def delete_record(self, eid: str) -> None:
        assert self.db is not None
        self.db.delete(eid)
        self.catalog_changed.emit()

    def _families(self) -> list[dict]:
        return self.db.families() if self.db is not None else []

    def on_add(self) -> None:
        dlg = CatalogEntryDialog(self._families(), None, self)
        if dlg.exec_() != QDialog.Accepted or dlg.result_record is None:
            return
        try:
            eid = self.add_record(dlg.result_record)
        except (CatalogDataError, ValueError) as exc:
            QMessageBox.warning(self, "Ekle", str(exc))
            return
        self.select_id(eid)

    def on_edit(self) -> None:
        eid = self.selected_id()
        if eid is None or self.db is None:
            return
        rec = self.db.get(eid)
        if rec is None:
            return
        data = {n: rec[n] for n in FIELD_NAMES}
        dlg = CatalogEntryDialog(self._families(), data, self)
        if dlg.exec_() != QDialog.Accepted or dlg.result_record is None:
            return
        try:
            self.update_record(eid, dlg.result_record)
        except (CatalogDataError, ValueError) as exc:
            QMessageBox.warning(self, "Düzenle", str(exc))
            return
        self.select_id(eid)

    def on_delete(self) -> None:
        eid = self.selected_id()
        if eid is None or self.db is None:
            return
        p = self._records.get(eid)
        name = p["cable_name"] if p is not None else eid
        ans = QMessageBox.question(
            self, "Sil", f"'{name}' katalogdan silinsin mi?\n\nÜretici tohum verisindense program yeniden "
            "başlatıldığında geri gelmez; gerekirse kaynak dosyadan yeniden içe aktarın.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans == QMessageBox.Yes:
            self.delete_record(eid)

    def on_make_expected(self) -> None:
        eid = self.selected_id()
        if eid:
            self.expected_selected.emit(eid)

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
