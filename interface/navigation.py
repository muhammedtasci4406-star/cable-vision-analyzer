"""CVA 1.0 sayfa haritası (Faz 1 iskeleti).

Master prompttaki 13 ana sayfa + v0.26 Hat Hesabı burada tanımlıdır. v0.29'dan beri ana pencere tam sayfa
sekmelerden oluşur (Ana Sayfa, Ölçüm, Analiz, Katalog, Hat Hesabı, Geçmiş ve Raporlar, Üretim, Ayarlar); her giriş
ya bir sayfaya / Ölçüm sayfasındaki bir kontrol sekmesine götürür ya da henüz yapılmadıysa bunu açıkça söyler.
Yapılmamış bir sayfa "hazır" gibi gösterilmez.

Durumlar:
* ``VAR``    — sayfanın işlevi mevcut panelde var.
* ``KISMI``  — bir kısmı var; eksikler ``missing_tr`` içinde yazılıdır.
* ``PLANLI`` — henüz yok; hangi fazda geleceği ``phase`` içinde yazılıdır.
Qt içe aktarmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

STATUS_VAR = "VAR"
STATUS_PARTIAL = "KISMI"
STATUS_PLANNED = "PLANLI"

STATUS_LABEL_TR = {STATUS_VAR: "", STATUS_PARTIAL: " (kısmi)", STATUS_PLANNED: " (planlı)"}


@dataclass(frozen=True)
class PageSpec:
    key: str
    title_tr: str
    title_en: str
    status: str
    target: str          # MainWindow'da nereye gidileceği: "page:<anahtar>[/<öznitelik>]", "tab:<i>" (Ölçüm sayfası kontrol sekmesi), "call:<metot>", "" (yok)
    phase: str = ""      # CVA 1.0 fazı (eksik/planlı kısım için)
    missing_tr: str = ""
    advanced: bool = False   # basit modda gizli bir panele götürüyorsa True

    @property
    def menu_text(self) -> str:
        return self.title_tr + STATUS_LABEL_TR[self.status]


PAGES: tuple[PageSpec, ...] = (
    PageSpec("dashboard", "Ana Sayfa (gösterge paneli)", "Home (dashboard)", STATUS_VAR, "page:home"),
    PageSpec("live", "Canlı Kamera", "Live Camera", STATUS_VAR, "tab:0"),
    PageSpec("cross_section", "Kesit Analizi", "Cross Section Analysis", STATUS_PARTIAL, "page:analysis", "Faz 7",
             "Damar sayısı, damar/iletken çapı, dış çap, ISO 1101 dairesellik, yalıtım ve dış kılıf kalınlığı "
             "(360 ışın), eş merkezlilik, tek/çok telli ayrımı ve katalogla kalite kararı var. Sektör (dilimli) "
             "iletken yok; gerçek numuneyle doğrulama Faz 7'de."),
    PageSpec("outer_surface", "Dış Yüzey Analizi", "Outer Surface Analysis", STATUS_PARTIAL, "page:analysis", "Faz 7",
             "Dış çap, sargı, ovalite (döndürerek), çap profili ve yüzey kusur ADAYLARI var. Kusur TÜRÜ "
             "söylenmez (gerçek kusurlu numune verisi gerekir)."),
    PageSpec("manual", "Manuel Ölçüm", "Manual Measurement", STATUS_VAR, "call:open_manual_measure"),
    PageSpec("automatic", "Otomatik Ölçüm", "Automatic Measurement", STATUS_VAR, "tab:1"),
    PageSpec("calibration", "Kalibrasyon", "Calibration", STATUS_VAR, "call:open_calibration"),
    PageSpec("ai_models", "Yapay Zekâ Modelleri", "AI Model Management", STATUS_VAR, "tab:2", advanced=True),
    PageSpec("catalog", "Kablo Kataloğu", "Cable Catalog", STATUS_VAR, "page:catalog"),
    PageSpec("quality", "Kalite Kontrol", "Quality Control", STATUS_VAR, "page:production"),
    PageSpec("history", "Ölçüm Geçmişi", "Measurement History", STATUS_VAR, "page:history/history_panel"),
    PageSpec("reports", "Raporlar", "Reports", STATUS_VAR, "page:history/history_panel"),
    PageSpec("line_sizing", "Hat Hesabı (kablo kesiti)", "Line Sizing", STATUS_VAR, "call:open_line_sizing"),
    PageSpec("settings", "Ayarlar", "Settings", STATUS_VAR, "page:settings"),
)

PAGE_BY_KEY = {p.key: p for p in PAGES}
