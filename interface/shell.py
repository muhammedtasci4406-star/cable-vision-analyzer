"""v0.29 ana pencere kabuğu: KabloSeç görünümünde başlık, adım göstergesi, Ana Sayfa ve Ayarlar sayfaları.

Kullanıcının önceki KabloSeç uygulamasındaki tasarım (üst başlık + turkuaz çizgi + adım göstergesi + tam sayfa
sekmeler) buraya taşındı. Bu modül yalnızca görünüm kurar; işi ``MainWindow`` metotları yapar.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def make_accent_line() -> QFrame:
    line = QFrame()
    line.setObjectName("accentLine")
    line.setFixedHeight(2)
    return line


def make_panel(title: str = "", name: str = "panel") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(name)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(12, 12, 12, 12)
    lay.setSpacing(8)
    if title:
        t = QLabel(title)
        t.setObjectName("sectionTitle")
        lay.addWidget(t)
    return frame, lay


class StepIndicator(QWidget):
    """1 Kamera → 2 Ölçek → 3 Ölçüm → 4 Kayıt: kullanıcının nerede olduğunu gösterir."""

    def __init__(self, steps: list[str]) -> None:
        super().__init__()
        self.steps = steps
        self.labels: list[QLabel] = []
        self.state: tuple = ()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(6)
        for i, s in enumerate(steps):
            lab = QLabel(s)
            lab.setObjectName("stepPending")
            lab.setAlignment(Qt.AlignCenter)
            self.labels.append(lab)
            lay.addWidget(lab)
            if i < len(steps) - 1:
                lay.addWidget(QLabel("→"))
        self.hint = QLabel("")
        self.hint.setProperty("role", "muted")
        lay.addSpacing(12)
        lay.addWidget(self.hint, 1)

    def set_state(self, done: set[int], hint: str = "") -> None:
        current = next((i for i in range(len(self.steps)) if i not in done), None)
        key = (tuple(sorted(done)), hint)
        if key == self.state:
            return
        self.state = key
        for i, lab in enumerate(self.labels):
            if i in done:
                lab.setObjectName("stepDone")
                lab.setText("✓ " + self.steps[i])
            else:
                lab.setObjectName("stepActive" if i == current else "stepPending")
                lab.setText(self.steps[i])
            lab.style().unpolish(lab)
            lab.style().polish(lab)
        self.hint.setText(hint)

    def is_done(self, i: int) -> bool:
        return self.labels[i].objectName() == "stepDone"


class StatCard(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        self.title = QLabel(title)
        self.title.setObjectName("cardTitle")
        self.value = QLabel("—")
        self.value.setObjectName("valueMid")
        self.value.setWordWrap(True)
        self.note = QLabel("")
        self.note.setProperty("role", "muted")
        self.note.setWordWrap(True)
        lay.addWidget(self.title)
        lay.addWidget(self.value)
        lay.addWidget(self.note)
        lay.addStretch(1)

    def set(self, value: str, note: str = "", color: str | None = None) -> None:
        self.value.setText(value)
        self.note.setText(note)
        self.value.setStyleSheet(f"color: {color};" if color else "")


def nav_tile(title: str, text: str, slot) -> QPushButton:
    b = QPushButton(f"{title}\n{text}")
    b.setObjectName("navTile")
    b.setMinimumHeight(78)
    b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(slot)
    return b


class DashboardPage(QWidget):
    """Ana Sayfa: durum kartları + "ne yapmak istiyorsunuz?" kutucukları + 4 adımlık kılavuz."""

    def __init__(self, win) -> None:
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        cards = QHBoxLayout()
        self.card_camera = StatCard("Kamera")
        self.card_scale = StatCard("Ölçek / kalibrasyon")
        self.card_last = StatCard("Son ölçüm")
        self.card_catalog = StatCard("Kablo kataloğu")
        for c in (self.card_camera, self.card_scale, self.card_last, self.card_catalog):
            cards.addWidget(c)
        root.addLayout(cards)

        panel, pl = make_panel("Ne yapmak istiyorsunuz?")
        grid = QGridLayout()
        grid.setSpacing(10)
        tiles = [
            ("📷  Kablo çapını ölç", "Kamerayı aç, canlı analiz, tahmini kablo", win.start_measuring),
            ("🎯  Ölçek / kalibrasyon", "mm için önce bunu yapın (pim veya sihirbaz)", win.open_calibration),
            ("🔬  Sargı ve uç kesit analizi", "Yakalanan karede damar, sargı, baskı", lambda: win.show_page("analysis")),
            ("📚  Kablo kataloğu", "Ara, süz, ekle / düzenle / sil, içe-dışa aktar", lambda: win.show_page("catalog")),
            ("⚡  Hat hesabı", "Kesit, gerilim düşümü, kısa devre", lambda: win.show_page("line_sizing")),
            ("📈  Geçmiş ve raporlar", "Kayıtlı ölçümler, grafik, PDF / Excel", lambda: win.show_page("history")),
            ("✋  Manuel ölçüm", "İki nokta, çember, çizgi profili", win.open_manual_measure),
            ("⚙  Ayarlar", "Tema, dil, mod, kullanıcı, rapor şablonu", lambda: win.show_page("settings")),
        ]
        self.tiles = []
        for i, (t, d, slot) in enumerate(tiles):
            b = nav_tile(t, d, slot)
            self.tiles.append(b)
            grid.addWidget(b, i // 4, i % 4)
        pl.addLayout(grid)
        root.addWidget(panel)

        guide, gl = make_panel("Nasıl ölçülür? (4 adım)")
        self.guide = QLabel(
            "<ol style='margin-left:-20px'>"
            "<li><b>Kamera:</b> üstteki listeden kamerayı seçip <b>Aç</b>'a basın.</li>"
            "<li><b>Ölçek:</b> çapı bilinen bir pimi çerçeveye koyup Ölçüm sayfasında <b>Ölçeği bu referansla "
            "al</b>'a basın ya da Kalibrasyon sihirbazını kullanın. Ölçek yoksa sonuç yalnız piksel olur.</li>"
            "<li><b>Ölçüm:</b> <b>Canlı analiz</b>'i açın, kabloyu sarı çerçeveye koyun. Çap ve "
            "<b>tahmini kablo</b> görüntünün altında yazar.</li>"
            "<li><b>Kayıt:</b> <b>Ölçümü kaydet</b> (Ctrl+M), sonra Geçmiş ve Raporlar sayfasından PDF.</li>"
            "</ol>")
        self.guide.setWordWrap(True)
        self.guide.setTextFormat(Qt.RichText)
        gl.addWidget(self.guide)
        root.addWidget(guide)
        root.addStretch(1)

    def refresh(self) -> None:
        w = self.win
        cam_open = getattr(w, "state", None) == "OPEN"
        cam_name = w.camera_combo.currentText() or "seçilmedi"
        self.card_camera.set("Açık" if cam_open else "Kapalı", cam_name, "#4CAF50" if cam_open else "#F44336")
        if getattr(w, "calibration_record", None) is not None:
            self.card_scale.set("Doğrulanmış kalibrasyon", w.calibration_record.calibration_id, "#4CAF50")
        elif getattr(w, "scale", None) is not None:
            self.card_scale.set("Hızlı ölçek (TAHMİNİ)", f"{w.scale.mm_per_px * 1000:.2f} µm/px".replace(".", ","),
                                "#FFC107")
        else:
            self.card_scale.set("Yok", "Ölçek yoksa yalnız piksel ölçülür", "#F44336")
        est = getattr(w, "last_estimate", None)
        res = getattr(w, "last_result", None)
        if res is not None and res.diameter_mm.value is not None:
            self.card_last.set(f"Ø {res.diameter_mm.value:.2f} mm".replace(".", ","),
                               est.short_text() if est is not None else "")
        else:
            try:
                n = w.workspace.conn.execute("SELECT COUNT(*) FROM measurement").fetchone()[0]
            except Exception:  # noqa: BLE001 — eski şemada tablo adı farklı olabilir; kart boş kalır
                n = None
            self.card_last.set("—", f"Kayıtlı ölçüm: {n}" if n is not None else "")
        cat = getattr(w, "catalog", None)
        if cat is not None:
            fams = len({e.family for e in cat.entries})
            self.card_catalog.set(f"{len(cat.entries)} kayıt", f"{fams} aile · yalnız üretici belgelerinden")
        else:
            self.card_catalog.set("Yüklenemedi", "")


class SettingsPage(QWidget):
    """Ayarlar: daha önce menülere dağılmış ayarlar tek sayfada."""

    def __init__(self, win) -> None:
        super().__init__()
        self.win = win
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        grid = QGridLayout()
        grid.setSpacing(12)

        def group(title: str, buttons: list[tuple[str, object]], note: str = "") -> QFrame:
            f, lay = make_panel(title)
            if note:
                n = QLabel(note)
                n.setProperty("role", "muted")
                n.setWordWrap(True)
                lay.addWidget(n)
            for text, slot in buttons:
                b = QPushButton(text)
                b.clicked.connect(slot)
                lay.addWidget(b)
            lay.addStretch(1)
            return f

        self.mode_button = QPushButton()
        self.mode_button.setObjectName("primary")
        self.mode_button.clicked.connect(lambda: win.act_advanced.trigger())
        view, vl = make_panel("Görünüm")
        vl.addWidget(self.mode_button)
        for text, slot in (("Koyu tema", lambda: win.apply_theme("dark")), ("Açık tema", lambda: win.apply_theme("light")),
                           ("Türkçe", lambda: win.set_language("tr")), ("English", lambda: win.set_language("en"))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            vl.addWidget(b)
        vl.addStretch(1)
        grid.addWidget(view, 0, 0)
        grid.addWidget(group("Ölçüm ve doğruluk", [
            ("Kalibrasyon sihirbazı…", win.open_calibration),
            ("Kalite kuralları (yalıtım / kılıf)…", win.open_qc_rules),
            ("Doğrulama sihirbazı (Gage R&R)…", win.open_validation),
            ("SPC kontrol kartı…", win.open_spc),
        ]), 0, 1)
        grid.addWidget(group("Kullanıcı ve rapor", [
            ("Kullanıcı değiştir…", win.open_user_dialog),
            ("Denetim izi…", win.open_audit),
            ("Rapor şablonu (firma, logo, imza)…", win.open_branding),
            ("Kayıt klasörü…", win.on_choose_folder),
        ]), 0, 2)
        grid.addWidget(group("Yapay zekâ ve simülasyon", [
            ("Model kartları ve CPU/GPU ataması…", win.open_model_cards),
            ("Model atölyesi…", win.open_workshop),
            ("Simülasyon penceresi…", win.open_simulation),
        ], "Ölçüm yapay zekâ olmadan da çalışır; yapay zekâ yalnızca aday önerir."), 1, 0)
        grid.addWidget(group("Kamera", [
            ("Kamera ayrıntıları ve profiller", lambda: win.show_page("measure", control_tab=0)),
            ("Kameraları yeniden tara", win.on_scan),
        ], "Odak, pozlama, parlaklık ve kamera profilleri Ölçüm sayfasının Kamera sekmesindedir "
           "(gelişmiş mod)."), 1, 1)
        grid.addWidget(group("Yardım", [
            ("Hızlı başlangıç", win._quick_help),
            ("Hakkında", win._about),
        ]), 1, 2)
        root.addLayout(grid)
        root.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        adv = getattr(self.win, "ui_mode", "") == "gelismis"
        self.mode_button.setText("Basit moda geç (Ctrl+G)" if adv else "Gelişmiş moda geç (Ctrl+G)")
