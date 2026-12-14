"""CVA 1.0 sayfa haritası (Faz 1 iskeleti).

Master prompttaki 13 ana sayfa burada tanımlıdır. Mevcut paneller yerinde kalır (dock + sekme düzeni
taşınmadı); her sayfa ya mevcut bir panele/pencereye götürür ya da henüz yapılmadıysa bunu açıkça söyler.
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
    target: str          # MainWindow'da nereye gidileceği: "tab:<i>", "bottom:<i>", "call:<metot>", "" (yok)
    phase: str = ""      # CVA 1.0 fazı (eksik/planlı kısım için)
    missing_tr: str = ""
    advanced: bool = False   # basit modda gizli bir panele götürüyorsa True

    @property
    def menu_text(self) -> str:
        return self.title_tr + STATUS_LABEL_TR[self.status]


PAGES: tuple[PageSpec, ...] = (
    PageSpec("dashboard", "Gösterge Paneli", "Dashboard", STATUS_PLANNED, "", "Faz 6",
             "Kamera, kalibrasyon, model durumu ve son ölçümlerin özet ekranı henüz yok."),
    PageSpec("live", "Canlı Kamera", "Live Camera", STATUS_VAR, "tab:0", advanced=True),
    PageSpec("cross_section", "Kesit Analizi", "Cross Section Analysis", STATUS_PARTIAL, "tab:3", "Faz 2–4",
             "Damar sayısı, damar/iletken çapı ve dış çap var. Yalıtım kalınlığı, tek/çok telli ayrımı, "
             "merkezler arası mesafe ve ayrı kesit kalibrasyon profili yok."),
    PageSpec("outer_surface", "Dış Yüzey Analizi", "Outer Surface Analysis", STATUS_PARTIAL, "tab:3", "Faz 2–4",
             "Dış çap, sargı ve ovalite (döndürerek) var. Uzunluk boyunca çap profili ve kusur türü tespiti yok "
             "(yalnız 'anormal bölge' adayı)."),
    PageSpec("manual", "Manuel Ölçüm", "Manual Measurement", STATUS_PLANNED, "", "Faz 2",
             "İki/çok nokta mesafe, çizgiyle çap, kontur düzeltme ve otomatik ölçümle karşılaştırma henüz yok."),
    PageSpec("automatic", "Otomatik Ölçüm", "Automatic Measurement", STATUS_VAR, "tab:1"),
    PageSpec("calibration", "Kalibrasyon", "Calibration", STATUS_PARTIAL, "call:open_calibration", "Faz 2",
             "Mercek (satranç tahtası) ve pim regresyonu var. ChArUco, X/Y ayrı ölçek ve düzlem (perspektif) "
             "kalibrasyonu yok."),
    PageSpec("ai_models", "Yapay Zekâ Modelleri", "AI Model Management", STATUS_VAR, "tab:2", advanced=True),
    PageSpec("catalog", "Kablo Kataloğu", "Cable Catalog", STATUS_VAR, "bottom:0"),
    PageSpec("quality", "Kalite Kontrol", "Quality Control", STATUS_PARTIAL, "tab:4", "Faz 5",
             "GEÇ/KAL/BELİRSİZ kararı ve SPC var. PASS/WARNING/FAIL/UNVERIFIED sınıflarına geçiş Faz 5'te."),
    PageSpec("history", "Ölçüm Geçmişi", "Measurement History", STATUS_VAR, "bottom:2"),
    PageSpec("reports", "Raporlar", "Reports", STATUS_PARTIAL, "bottom:2", "Faz 6",
             "PDF rapor ve toplu analiz Excel'i var (Ölçüm Geçmişi ve Dosya menüsü). Ayrı Excel ölçüm raporu yok."),
    PageSpec("settings", "Ayarlar", "Settings", STATUS_PARTIAL, "call:show_settings_help", "Faz 6",
             "Tema, dil, basit/gelişmiş mod Görünüm menüsünde; kamera ayarları Canlı Kamera sayfasında. "
             "Tek bir ayarlar sayfası yok."),
)

PAGE_BY_KEY = {p.key: p for p in PAGES}
