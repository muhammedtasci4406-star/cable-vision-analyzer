"""Kablo katalog modülünün sabitleri: ana kategoriler, aileler, gerilim sınıfları, alanlar.

Buradaki aile ve gerilim sınıfı listeleri kullanıcının "Kablo Katalog Modülü" isteğinden
(27.11.2026) alınmıştır. Bunlar ölçü değil, sınıflandırma bilgisidir. Hiçbir boyut
değeri bu dosyada tutulmaz: boyutlar yalnızca kaynaklı ürün kayıtlarında bulunur.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

VERI_YOK = "VERİ YOK"


class MainCategory(str, Enum):
    ALCAK_GERILIM = "ALCAK_GERILIM"
    ORTA_GERILIM = "ORTA_GERILIM"
    YUKSEK_GERILIM = "YUKSEK_GERILIM"
    EK = "EK"                       # enerji kablolarıyla karıştırılmaması gereken gruplar

    @property
    def label_tr(self) -> str:
        return {
            "ALCAK_GERILIM": "A. Alçak gerilim",
            "ORTA_GERILIM": "B. Orta gerilim",
            "YUKSEK_GERILIM": "C. Yüksek gerilim",
            "EK": "D. Ek kategoriler (enerji dışı / özel)",
        }[self.value]


class Verification(str, Enum):
    """Bir kaydın verisinin ne kadar denetlendiği."""

    KAYNAKTAN_AKTARILDI = "KAYNAKTAN_AKTARILDI"         # üretici belgesinden metin olarak aktarıldı
    GORSEL_KONTROL_EDILDI = "GORSEL_KONTROL_EDILDI"     # PDF sayfasıyla satır satır karşılaştırıldı
    KULLANICI_DOGRULADI = "KULLANICI_DOGRULADI"         # kullanıcı/kalite birimi onayladı

    @property
    def label_tr(self) -> str:
        return {
            "KAYNAKTAN_AKTARILDI": "Kaynaktan aktarıldı (görsel kontrol bekliyor)",
            "GORSEL_KONTROL_EDILDI": "Kaynak sayfasıyla kontrol edildi",
            "KULLANICI_DOGRULADI": "Kullanıcı doğruladı",
        }[self.value]


class DiameterKind(str, Enum):
    YAKLASIK = "YAKLASIK"     # üretici "yaklaşık dış çap" veriyor (aralık yok)
    NOMINAL = "NOMINAL"
    MIN_MAKS = "MIN_MAKS"     # üretici min/maks aralığı veriyor


@dataclass(frozen=True)
class FamilyDef:
    code: str
    alt_names: str
    main_category: MainCategory
    sub_category: str = ""
    note: str = ""


AG = MainCategory.ALCAK_GERILIM
OG = MainCategory.ORTA_GERILIM
YG = MainCategory.YUKSEK_GERILIM
EK = MainCategory.EK

FAMILIES: tuple[FamilyDef, ...] = (
    # A. Alçak gerilim (kullanıcı listesi)
    FamilyDef("NYA", "H07V-U", AG, "tesisat"),
    FamilyDef("H07V-R", "", AG, "tesisat"),
    FamilyDef("NYAF", "H07V-K", AG, "tesisat"),
    FamilyDef("NYM", "NVV", AG, "tesisat"),
    FamilyDef("TTR", "H05VV-F", AG, "bükülgen"),
    FamilyDef("H07VV-F", "", AG, "bükülgen"),
    FamilyDef("NYY", "YVV", AG, "0,6/1 kV"),
    FamilyDef("N2XY", "YXV", AG, "0,6/1 kV"),
    FamilyDef("NYRY", "YVZ2V", AG, "0,6/1 kV zırhlı"),
    FamilyDef("NYFGY", "YVZ3V", AG, "0,6/1 kV zırhlı"),
    FamilyDef("NYCY", "YVC7V", AG, "0,6/1 kV ekranlı"),
    FamilyDef("NYBY", "YVZ4V", AG, "0,6/1 kV zırhlı"),
    FamilyDef("N2XH", "", AG, "halojensiz"),
    FamilyDef("N2XH FE180", "", AG, "halojensiz, yangına dayanıklı"),
    FamilyDef("NHXMH", "", AG, "halojensiz"),
    FamilyDef("N2XCH", "", AG, "halojensiz ekranlı"),
    FamilyDef("N2XRH", "", AG, "halojensiz zırhlı"),
    FamilyDef("NAYY", "", AG, "alüminyum"),
    FamilyDef("NA2XY", "", AG, "alüminyum"),
    # Üretici föylerinde karşılaşılan, kullanıcı listesinde olmayan XLPE zırhlı karşılıklar
    FamilyDef("N2XRY", "YXZ2V", AG, "0,6/1 kV zırhlı", "Listede yok; HES föyünden eklendi (NYRY'nin XLPE karşılığı)"),
    FamilyDef("N2XBY", "YXZ4V", AG, "0,6/1 kV zırhlı", "Listede yok; HES föyünden eklendi (NYBY'nin XLPE karşılığı)"),
    # v0.28 (16.12.2026): HES Enerji Kabloları Ürün Kataloğu'nda bulunan, listede olmayan aileler
    FamilyDef("H07V2-U", "H05V2-U / H07V2-R", AG, "tesisat (90 °C)", "HES kataloğundan eklendi"),
    FamilyDef("H07V2-K", "H05V2-K", AG, "tesisat (90 °C)", "HES kataloğundan eklendi"),
    FamilyDef("H05V2V2-F", "H03V2V2-F", AG, "bükülgen (90 °C)", "HES kataloğundan eklendi"),
    FamilyDef("H07Z1-U", "H05Z1-U / H07Z1-R", AG, "halojensiz tesisat", "HES kataloğundan eklendi"),
    FamilyDef("H07Z-U", "H05Z-U / H07Z-R", AG, "halojensiz tesisat (çapraz bağlı)", "HES kataloğundan eklendi"),
    FamilyDef("H07Z1-K", "H05Z1-K", AG, "halojensiz tesisat", "HES kataloğundan eklendi"),
    FamilyDef("H07Z-K", "H05Z-K", AG, "halojensiz tesisat (çapraz bağlı)", "HES kataloğundan eklendi"),
    FamilyDef("H05Z1Z1-F", "H03Z1Z1-F", AG, "halojensiz bükülgen", "HES kataloğundan eklendi"),
    FamilyDef("NHXMH FE180", "", AG, "halojensiz, yangına dayanıklı", "HES kataloğundan eklendi"),
    FamilyDef("NAYCY", "YAVCV", AG, "alüminyum ekranlı", "HES kataloğundan eklendi"),
    FamilyDef("NAYRY", "YAVZ2V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NAYFGY", "YAVZ3V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NAYBY", "YAVZ4V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("N2XCY", "YXCV", AG, "0,6/1 kV ekranlı", "HES kataloğundan eklendi"),
    FamilyDef("N2XFGY", "YXZ3V", AG, "0,6/1 kV zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NA2XCY", "YAXCV", AG, "alüminyum ekranlı", "HES kataloğundan eklendi"),
    FamilyDef("NA2XRY", "YAXZ2V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NA2XBY", "YAXZ4V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NA2XFGY", "YAXZ3V", AG, "alüminyum zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("N2XFGH", "YXZ3Z1", AG, "halojensiz zırhlı", "HES kataloğundan eklendi"),
    FamilyDef("NA2XH", "YAXZ1", AG, "halojensiz alüminyum", "HES kataloğundan eklendi"),
    # B. Orta gerilim
    FamilyDef("N2XSY", "YXC7V", OG),
    FamilyDef("NA2XSY", "YAXC7V", OG),
    FamilyDef("N2XSEY", "", OG),
    FamilyDef("N2X(F)2Y", "", OG),
    FamilyDef("N2XS(F)2Y", "", OG),
    FamilyDef("N2XSRY", "", OG),
    FamilyDef("NA2XS(F)2Y", "", OG),
    FamilyDef("YXC8VZ3V", "", OG),
    # C. Yüksek gerilim
    FamilyDef("YE3S(AL)E", "", YG),
    FamilyDef("2XS(FL)2Y", "", YG),
    FamilyDef("XLPE-CU-1C-YG", "XLPE izoleli tek damarlı bakır", YG),
    FamilyDef("XLPE-AL-1C-YG", "XLPE izoleli tek damarlı alüminyum", YG),
    # D. Ek kategoriler
    FamilyDef("CAT5e", "", EK, "veri (LAN)"),
    FamilyDef("CAT6", "", EK, "veri (LAN)"),
    FamilyDef("CAT6A", "", EK, "veri (LAN)"),
    FamilyDef("RG6", "", EK, "koaksiyel"),
    FamilyDef("RG59", "", EK, "koaksiyel"),
    FamilyDef("LIYY", "", EK, "kumanda / data"),
    FamilyDef("LIYCY", "", EK, "kumanda / data"),
    FamilyDef("H1Z2Z2-K", "", EK, "güneş (PV)"),
    FamilyDef("H07RN-F", "", EK, "kauçuk bükülgen"),
    FamilyDef("YANGIN-ALARM", "Yangın alarm kabloları", EK, "yangın alarm / haberleşme"),
    FamilyDef("HABERLESME", "Haberleşme kabloları", EK, "yangın alarm / haberleşme"),
)

MV_VOLTAGE_CLASSES = ("3,6/6 kV", "6/10 kV", "8,7/15 kV", "12/20 kV", "18/30 kV", "20,3/35 kV")
HV_VOLTAGE_NOTE = "36/66 kV ve üzeri: yalnızca üretici kataloğunda bulunan ürünler için tanımlanır."

# (alan adı, Türkçe başlık, tür) — CSV/Excel başlıkları Türkçe başlıklardır.
FIELDS: tuple[tuple[str, str, str], ...] = (
    ("id", "ID", "text"),
    ("cable_name", "Kablo adı", "text"),
    ("alt_name", "Alternatif adı", "text"),
    ("manufacturer", "Üretici", "text"),
    ("family", "Aile", "text"),
    ("main_category", "Kablo kategorisi", "text"),
    ("sub_category", "Alt kategori", "text"),
    ("voltage_class", "Gerilim sınıfı", "text"),
    ("rated_voltage", "Anma gerilimi", "text"),
    ("conductor_material", "İletken malzemesi", "text"),
    ("construction", "Yapı (damar x kesit)", "text"),
    ("cross_section_mm2", "İletken kesiti (mm²)", "real"),
    ("conductor_diameter_mm", "İletken çapı (mm)", "real"),
    ("core_count", "Damar sayısı", "int"),
    ("core_outer_diameter_mm", "Damar dış çapı (mm)", "real"),
    ("outer_diameter_mm", "Kablo dış çapı (mm)", "real"),
    ("outer_diameter_min_mm", "Kablo dış çapı min (mm)", "real"),
    ("outer_diameter_max_mm", "Kablo dış çapı maks (mm)", "real"),
    ("outer_diameter_kind", "Dış çap türü", "text"),
    ("insulation_material", "Yalıtım malzemesi", "text"),
    ("sheath_material", "Dış kılıf malzemesi", "text"),
    ("screen_info", "Ekran bilgisi", "text"),
    ("armour_info", "Zırh bilgisi", "text"),
    ("standard", "Standart bilgisi", "text"),
    ("manufacturer_doc", "Üretici teknik dokümanı", "text"),
    ("data_source", "Veri kaynağı", "text"),
    ("record_date", "Kayıt tarihi", "text"),
    ("verification", "Doğrulama durumu", "text"),
    ("notes", "Notlar", "text"),
    # --- şema v2 (Aşama 6, 02.12.2026) — hepsi isteğe bağlı; kaynakta yoksa boş (VERİ YOK) ---
    ("insulation_thickness_mm", "Yalıtım kalınlığı nominal (mm)", "real"),
    ("sheath_thickness_mm", "Kılıf kalınlığı nominal (mm)", "real"),
    ("screen_type", "Ekran türü", "text"),
    ("winding_type", "Sargı / örgü türü", "text"),
    ("ovality_max_pct", "İzin verilen ovalite maks (%)", "real"),
    ("iec_reference", "IEC / TS referansı (madde no)", "text"),
    ("field_sources", "Alan bazlı kaynaklar (JSON)", "text"),
)
FIELD_NAMES = tuple(f[0] for f in FIELDS)
FIELD_LABELS = {f[0]: f[1] for f in FIELDS}
LABEL_TO_FIELD = {f[1]: f[0] for f in FIELDS}
FIELD_TYPES = {f[0]: f[2] for f in FIELDS}
DIMENSION_FIELDS = ("cross_section_mm2", "conductor_diameter_mm", "core_count", "core_outer_diameter_mm",
                    "outer_diameter_mm", "outer_diameter_min_mm", "outer_diameter_max_mm",
                    "insulation_thickness_mm", "sheath_thickness_mm", "ovality_max_pct")
V2_FIELDS = ("insulation_thickness_mm", "sheath_thickness_mm", "screen_type", "winding_type", "ovality_max_pct",
             "iec_reference", "field_sources")


class ScreenType(str, Enum):
    """Ekran yapısı (kaynak belgede yazdığı gibi seçilir; bilinmiyorsa boş)."""

    YOK = "YOK"
    BAKIR_TEL = "BAKIR_TEL"           # bakır tel ekran (konsantrik)
    BAKIR_BANT = "BAKIR_BANT"
    TEL_VE_BANT = "TEL_VE_BANT"
    ORGU = "ORGU"                     # örgü ekran
    FOLYO = "FOLYO"                   # Al/PET folyo
    FOLYO_VE_ORGU = "FOLYO_VE_ORGU"


# Standart metni kopyalanmaz: referans alanı yalnızca belge + madde numarası / başlık taşır.
IEC_REFERENCE_MAX_CHARS = 160
SOURCE_FIELDS = ("manufacturer", "manufacturer_doc", "data_source")
