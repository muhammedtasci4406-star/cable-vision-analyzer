"""Sol panel: Proje → Numune → Oturum ağacı, etkin numune/oturum ve referans ölçümler."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from workspace.project_db import QUANTITY_LABELS, ProjectDB

ROLE_KIND = Qt.UserRole
ROLE_ID = Qt.UserRole + 1


def _fmt(v, nd=3):
    return "—" if v is None else f"{v:.{nd}f}".replace(".", ",")


class SampleDialog(QDialog):
    def __init__(self, catalog_items: list[tuple[str, str]], parent=None, sample: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Numune" if sample else "Yeni numune")
        self.code = QLineEdit((sample or {}).get("code", ""))
        self.code.setPlaceholderText("ör. N01 (fiziksel kablo parçası kodu)")
        self.catalog = QComboBox()
        self.catalog.addItem("— katalogda yok / bilinmiyor —", None)
        for cid, text in catalog_items:
            self.catalog.addItem(text, cid)
        if sample and sample.get("catalog_id"):
            self.catalog.setCurrentIndex(max(0, self.catalog.findData(sample["catalog_id"])))
        self.manufacturer = QLineEdit((sample or {}).get("manufacturer", "") or "")
        self.notes = QLineEdit((sample or {}).get("notes", "") or "")
        f = QFormLayout(self)
        f.addRow("Numune kodu:", self.code)
        f.addRow("Katalog kaydı:", self.catalog)
        f.addRow("Üretici (baskı yazısı):", self.manufacturer)
        f.addRow("Not:", self.notes)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self) -> dict:
        return {"code": self.code.text().strip(), "catalog_id": self.catalog.currentData(),
                "manufacturer": self.manufacturer.text().strip(), "notes": self.notes.text().strip()}


class ReferenceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Referans ölçüm (kumpas / mikrometre)")
        self.quantity = QComboBox()
        for k, v in QUANTITY_LABELS.items():
            self.quantity.addItem(v, k)
        self.value = QDoubleSpinBox()
        self.value.setRange(0.0, 500.0)
        self.value.setDecimals(3)
        self.instrument = QComboBox()
        self.instrument.setEditable(True)
        self.instrument.addItems(["mikrometre", "kumpas", "optik komparatör", "göz (sayım)"])
        self.resolution = QDoubleSpinBox()
        self.resolution.setRange(0.0, 1.0)
        self.resolution.setDecimals(3)
        self.resolution.setValue(0.01)
        self.operator = QLineEdit()
        f = QFormLayout(self)
        f.addRow("Nicelik:", self.quantity)
        f.addRow("Değer:", self.value)
        f.addRow("Alet:", self.instrument)
        f.addRow("Alet çözünürlüğü (mm):", self.resolution)
        f.addRow("Ölçen:", self.operator)
        hint = QLabel("Her numune için dış çapı en az 3 farklı noktadan girin (tekrarlar otomatik numaralanır).")
        hint.setWordWrap(True)
        hint.setProperty("role", "muted")
        f.addRow(hint)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)


class ProjectPanel(QWidget):
    active_changed = pyqtSignal(object, object)     # sample_id | None, session_id | None
    expected_catalog = pyqtSignal(str)              # numunenin katalog kaydı
    data_changed = pyqtSignal()

    def __init__(self, db: ProjectDB, catalog_items: list[tuple[str, str]] | None = None, parent=None):
        super().__init__(parent)
        self.db = db
        self.catalog_items = catalog_items or []
        self.project_id = db.ensure_default_project()
        self.active_sample: int | None = None
        self.active_session: int | None = None

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Çalışma alanı", "Ölçüm"])
        self.tree.setColumnWidth(0, 190)
        self.new_sample_button = QPushButton("+ Numune")
        self.new_session_button = QPushButton("+ Oturum")
        self.ref_button = QPushButton("+ Referans")
        self.edit_button = QPushButton("Düzenle")
        for b in (self.new_session_button, self.ref_button, self.edit_button):
            b.setEnabled(False)
        self.active_label = QLabel()
        self.active_label.setWordWrap(True)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setProperty("role", "muted")

        bl = QHBoxLayout()
        for b in (self.new_sample_button, self.new_session_button, self.ref_button, self.edit_button):
            bl.addWidget(b)
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addLayout(bl)
        v.addWidget(self.tree, 1)
        v.addWidget(self.active_label)
        v.addWidget(self.summary_label)

        self.new_sample_button.clicked.connect(self.on_new_sample)
        self.new_session_button.clicked.connect(lambda: self.add_session())
        self.ref_button.clicked.connect(self.on_add_reference)
        self.edit_button.clicked.connect(self.on_edit_sample)
        self.tree.currentItemChanged.connect(self._on_current)
        self.reload()

    # ------------------------------------------------------------ programatik
    def add_sample(self, code: str, catalog_id: str | None = None, manufacturer: str = "", notes: str = "") -> int:
        sid = self.db.create_sample(self.project_id, code, catalog_id=catalog_id, manufacturer=manufacturer,
                                    notes=notes, family=self._family_of(catalog_id))
        self.reload()
        self.set_active(sid, None)
        self.data_changed.emit()
        return sid

    def add_session(self, view: str = "", camera: str = "") -> int | None:
        if self.active_sample is None:
            return None
        ses = self.db.create_session(self.active_sample, view=view, camera=camera)
        self.reload()
        self.set_active(self.active_sample, ses)
        self.data_changed.emit()
        return ses

    def ensure_session(self, camera: str = "") -> int | None:
        """Etkin numunenin etkin oturumu; yoksa yenisini açar."""
        if self.active_sample is None:
            return None
        if self.active_session is None:
            return self.add_session(camera=camera)
        return self.active_session

    def set_active(self, sample_id: int | None, session_id: int | None) -> None:
        if session_id is None and sample_id is not None:
            ses = self.db.sessions(sample_id)
            session_id = ses[-1]["id"] if ses else None
        changed = (sample_id, session_id) != (self.active_sample, self.active_session)
        sample_changed = sample_id != self.active_sample
        self.active_sample, self.active_session = sample_id, session_id
        self._select_item(("session", session_id) if session_id else ("sample", sample_id))
        self._update_labels()
        for b in (self.new_session_button, self.ref_button, self.edit_button):
            b.setEnabled(sample_id is not None)
        if changed:
            self.active_changed.emit(sample_id, session_id)
        if sample_changed and sample_id is not None:
            s = self.db.sample(sample_id)
            if s and s.get("catalog_id"):
                self.expected_catalog.emit(s["catalog_id"])

    def active_text(self) -> str:
        if self.active_sample is None:
            return "Etkin numune yok"
        s = self.db.sample(self.active_sample) or {}
        ses = self.db.session(self.active_session) if self.active_session else None
        return f"{s.get('code', '?')} / {ses['name'] if ses else 'oturum yok'}"

    # ------------------------------------------------------------- arayüz
    def _family_of(self, catalog_id: str | None) -> str:
        if not catalog_id:
            return ""
        for cid, text in self.catalog_items:
            if cid == catalog_id:
                return text.split()[0]
        return ""

    def reload(self) -> None:
        self.tree.blockSignals(True)
        self.tree.clear()
        for p in self.db.projects():
            pi = QTreeWidgetItem([p["name"], ""])
            pi.setData(0, ROLE_KIND, "project")
            pi.setData(0, ROLE_ID, p["id"])
            self.tree.addTopLevelItem(pi)
            for s in self.db.samples(p["id"]):
                n = len(self.db.measurements(s["id"]))
                label = s["code"] + (f"  [{s['catalog_id']}]" if s["catalog_id"] else "  [katalog dışı]")
                si = QTreeWidgetItem([label, str(n)])
                si.setData(0, ROLE_KIND, "sample")
                si.setData(0, ROLE_ID, s["id"])
                si.setToolTip(0, s["notes"] or "")
                pi.addChild(si)
                for ses in self.db.sessions(s["id"]):
                    m = len(self.db.measurements(session_id=ses["id"]))
                    ti = QTreeWidgetItem([f"{ses['name']}  ({ses['started'][:16].replace('T', ' ')})", str(m)])
                    ti.setData(0, ROLE_KIND, "session")
                    ti.setData(0, ROLE_ID, ses["id"])
                    si.addChild(ti)
                n_ref = len(self.db.references(s["id"]))
                ri = QTreeWidgetItem([f"Referans ölçümler", str(n_ref)])
                ri.setData(0, ROLE_KIND, "refs")
                ri.setData(0, ROLE_ID, s["id"])
                si.addChild(ri)
            pi.setExpanded(True)
        self.tree.expandAll()
        self.tree.blockSignals(False)
        if self.active_session or self.active_sample:
            self._select_item(("session", self.active_session) if self.active_session
                              else ("sample", self.active_sample))
        self._update_labels()

    def _select_item(self, key) -> None:
        kind, ident = key
        if ident is None:
            return
        it = self._find(kind, ident)
        if it is not None:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(it)
            self.tree.blockSignals(False)

    def _find(self, kind, ident):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            it = stack.pop()
            if it.data(0, ROLE_KIND) == kind and it.data(0, ROLE_ID) == ident:
                return it
            stack.extend(it.child(i) for i in range(it.childCount()))
        return None

    def _on_current(self, item, _prev) -> None:
        if item is None:
            return
        kind, ident = item.data(0, ROLE_KIND), item.data(0, ROLE_ID)
        if kind == "sample" or kind == "refs":
            self.set_active(ident, None)
        elif kind == "session":
            ses = self.db.session(ident)
            if ses:
                self.set_active(ses["sample_id"], ident)

    def _update_labels(self) -> None:
        self.active_label.setText("<b>Etkin:</b> " + self.active_text())
        if self.active_sample is None:
            self.summary_label.setText("Ölçüm kaydetmek için bir numune oluşturun veya seçin.")
            return
        sm = self.db.sample_summary(self.active_sample)
        refs = self.db.references(self.active_sample)
        lines = [f"{sm['n_measurements']} ölçüm ({sm['n_mm']} mm değerli), {len(refs)} referans ölçüm"]
        if "mean_mm" in sm:
            lines.append(f"Sistem ortalaması: {_fmt(sm['mean_mm'])} mm"
                         + (f", s = {_fmt(sm['std_mm'])} mm" if "std_mm" in sm else ""))
        if "ref_mean_mm" in sm:
            lines.append(f"Referans dış çap ortalaması: {_fmt(sm['ref_mean_mm'])} mm")
        if "bias_mm" in sm:
            lines.append(f"Fark (sistem − referans): {_fmt(sm['bias_mm'])} mm")
        self.summary_label.setText("\n".join(lines))

    # ------------------------------------------------------------ diyaloglar
    def on_new_sample(self) -> None:
        dlg = SampleDialog(self.catalog_items, self)
        if dlg.exec_() != QDialog.Accepted:
            return
        v = dlg.values()
        try:
            self.add_sample(v["code"], v["catalog_id"], v["manufacturer"], v["notes"])
        except Exception as exc:  # boş/tekrarlı kod
            QMessageBox.warning(self, "Numune eklenemedi", str(exc))

    def on_edit_sample(self) -> None:
        if self.active_sample is None:
            return
        dlg = SampleDialog(self.catalog_items, self, self.db.sample(self.active_sample))
        if dlg.exec_() != QDialog.Accepted:
            return
        v = dlg.values()
        self.db.update_sample(self.active_sample, code=v["code"], catalog_id=v["catalog_id"],
                              manufacturer=v["manufacturer"], notes=v["notes"],
                              family=self._family_of(v["catalog_id"]), in_catalog=int(bool(v["catalog_id"])))
        self.reload()
        self.data_changed.emit()
        if v["catalog_id"]:
            self.expected_catalog.emit(v["catalog_id"])

    def on_add_reference(self) -> None:
        if self.active_sample is None:
            return
        dlg = ReferenceDialog(self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self.db.add_reference(self.active_sample, dlg.quantity.currentData(), dlg.value.value(),
                              dlg.instrument.currentText(), dlg.resolution.value(), dlg.operator.text())
        self.reload()
        self.data_changed.emit()

    def set_catalog_items(self, items: list[tuple[str, str]]) -> None:
        self.catalog_items = items
