"""Hat hesabı çekirdeği: gerilim düşümü, akım taşıma kapasitesi, koruma ve kısa devre kontrolleri.

Formüller ve kaynakları (sayılar ``data/*.json`` içinde, kaynaklarıyla):
* Akım kapasitesi: I'z = Iz · k1 · k2 · k3 · k4 · k5, koşul IB ≤ I'z (IEC 60364-5-52; EIG "General method").
* İletken sıcaklığı: varsayılan olarak yalıtımın en yüksek çalışma sıcaklığı (PVC 70 °C, XLPE 90 °C, ihtiyatlı).
  İsteğe bağlı tahmin: θ = θa + (θmax − θa)·(IB/I'z)² (myCableEngineering, "Cable operating temperature";
  yaklaşık bir kararlı durum modelidir).
* Direnç: Rθ = R20·[1 + α20·(θ − 20)], R20 IEC 60228 en yüksek DC direnç.
* Gerilim düşümü: ΔU = b·IB·L·(R·cosφ + X·sinφ), b = 2 (tek faz), √3 (dengeli üç faz);
  yüzde tek fazda faz-nötr Vn'ye, üç fazda fazlar arası Un'ye göre (EIG Fig. G29). X verilmezse 0,08 Ω/km.
* Koruma: IB ≤ In ≤ Iz; gG sigortada In ≤ Iz/k3 (EIG "Practical values for a protective scheme").
* Kısa devre ısıl dayanım: S ≥ Ik·√t / k, t ≤ 5 s (IEC 60364-4-43 Tablo 43A).
* En düşük kısa devre (geleneksel yöntem): Isc_min = 0,8·U / Zd, Zd = 2·L·R(θmax); koşul Im ≤ Isc_min
  (EIG "Calculation of minimum levels of short-circuit current").

Bu hesap bir mühendislik ön boyutlandırmasıdır; üretici katalog değerleri ve yerel yönetmelik önceliklidir.
Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING

from line_sizing.cable_types import CableType, find_type, suitability_errors
from line_sizing.manufacturer import required_reference
from line_sizing.tables import (
    INSULATION_TR,
    INSULATIONS,
    MATERIAL_TR,
    MATERIALS,
    METHOD_D,
    METHOD_TR,
    METHODS,
    TYPE_INSULATIONS,
    LineTables,
    Lookup,
    load_tables,
)

if TYPE_CHECKING:
    from line_sizing.manufacturer import ManufacturerProduct

SYSTEM_1P = "1F"      # faz + nötr, 2 yüklü iletken
SYSTEM_3P = "3F"      # dengeli üç faz, 3 yüklü iletken
SYSTEM_DC = "DC"      # doğru akım (ör. güneş paneli dizisi), 2 yüklü iletken
SYSTEMS = (SYSTEM_1P, SYSTEM_3P, SYSTEM_DC)
ALL_METHODS = tuple(METHOD_TR)

SOURCE_MANUFACTURER = "ÜRETİCİ VERİSİ"
SOURCE_STANDARD = "STANDART TABLO"
CONF_ASSUMED = "VARSAYIMLI"
CONF_NO_DATA = "VERİ YOK"

DEVICE_NONE = "YOK"
DEVICE_MCB = "MCB"          # IEC 60898 (B/C/D eğrisi)
DEVICE_CB = "KESICI"        # IEC 60947-2 endüstriyel kesici (Im ayarı)
DEVICE_FUSE = "GG"          # gG sigorta
DEVICES = (DEVICE_NONE, DEVICE_MCB, DEVICE_CB, DEVICE_FUSE)
DEVICE_TR = {DEVICE_NONE: "Belirtilmedi", DEVICE_MCB: "Minyatür devre kesici (IEC 60898)",
             DEVICE_CB: "Endüstriyel devre kesici (IEC 60947-2)", DEVICE_FUSE: "gG sigorta"}

TEMP_MAX = "EN_YUKSEK"
TEMP_ESTIMATED = "TAHMINI"


class CheckStatus(str, Enum):
    PASS = "GEÇ"
    FAIL = "KAL"
    NO_DATA = "VERİ YOK"
    NOT_CHECKED = "KONTROL EDİLMEDİ"


class LineInputError(ValueError):
    """Girdi hatası (Türkçe ileti)."""


@dataclass
class LineInput:
    length_m: float
    current_a: float                     # IB, tasarım (yük) akımı
    system: str = SYSTEM_1P
    voltage_v: float | None = None       # 1F: faz-nötr Vn (varsayılan 230), 3F: fazlar arası Un (varsayılan 400)
    cos_phi: float = 0.9
    material: str = "CU"
    insulation: str = "PVC"
    conductor_class: int | None = None   # IEC 60228: 2 (çok telli/som), 5 (esnek); None = tipin varsayılanı / 2
    method: str = "C"
    ambient_c: float = 30.0              # hava (A–F)
    ground_c: float = 20.0               # toprak (D)
    soil_resistivity: float = 2.5        # K·m/W (D)
    buried_in_duct: bool = True          # D1 (kanal) / D2 (doğrudan)
    arrangement: str = "BUNCHED"         # havada gruplama dizilimi
    circuits: int = 1                    # aynı gruptaki devre (veya çok damarlı kablo) sayısı
    ground_clearance: str = "TOUCHING"   # toprakta kablolar arası açıklık
    harmonic3_pct: float = 0.0
    vdrop_limit_pct: float | None = None
    upstream_vdrop_pct: float = 0.0      # beslendiği panoya kadar olan gerilim düşümü
    reactance_ohm_km: float | None = None
    temperature_mode: str = TEMP_MAX
    device: str = DEVICE_NONE
    device_in_a: float | None = None
    mcb_curve: str = "C"
    cb_im_a: float | None = None         # endüstriyel kesici ani açma ayarı
    fuse_ia_a: float | None = None       # sigortanın kablo ısıl eğrisiyle kesiştiği akım (üretici eğrisinden)
    has_neutral: bool = True             # 3F devrede nötr var mı (en düşük kısa devre faz-nötr olur)
    ik_ka: float | None = None           # hat başındaki beklenen en büyük kısa devre akımı
    clearing_time_s: float | None = None # koruma açma süresi
    let_through_i2t_a2s: float | None = None  # v0.30: koruma cihazının geçirdiği I²t (A²s, üretici eğrisinden)
    label: str = ""
    cable_type: str | None = None        # kablo tipi kimliği/kodu (NYY, N2XH, H07RN-F …); None = genel IEC hesabı
    cores: int | None = None             # çok damarlı kablonun damar sayısı (bazı tablolarda sütunu belirler)
    layout: str | None = None            # reaktans için dizilim (MULTI, TREFOIL, FLAT_TOUCHING …)
    product: ManufacturerProduct | None = field(default=None, compare=False, repr=False)

    def nominal_voltage(self) -> float:
        if self.voltage_v is not None:
            return float(self.voltage_v)
        if self.system == SYSTEM_DC:
            return float("nan")
        return 230.0 if self.system == SYSTEM_1P else 400.0

    @property
    def loaded_conductors(self) -> int:
        return 3 if self.system == SYSTEM_3P else 2

    @property
    def is_dc(self) -> bool:
        return self.system == SYSTEM_DC

    def validate(self) -> None:
        def pos(name, v, tr):
            if v is None or not math.isfinite(float(v)) or float(v) <= 0:
                raise LineInputError(f"{tr} sıfırdan büyük bir sayı olmalı (girilen: {v}).")
        pos("length_m", self.length_m, "Hat uzunluğu")
        pos("current_a", self.current_a, "Yük akımı")
        pos("voltage", self.nominal_voltage(), "Gerilim")
        if self.system not in SYSTEMS:
            raise LineInputError(f"Sistem 1F, 3F veya DC olmalı (girilen: {self.system}).")
        if not (0 < self.cos_phi <= 1):
            raise LineInputError("cos φ 0 ile 1 arasında olmalı.")
        if self.material not in MATERIALS:
            raise LineInputError(f"İletken malzemesi tanınmadı: {self.material}")
        typed = self.cable_type is not None
        if self.insulation not in INSULATIONS and not (typed and self.insulation in TYPE_INSULATIONS):
            raise LineInputError(f"Yalıtım tanınmadı: {self.insulation}")
        if self.method not in (ALL_METHODS if typed else METHODS):
            raise LineInputError(f"Döşeme yöntemi tanınmadı: {self.method}")
        if self.is_dc:
            if not typed:
                raise LineInputError("DC hesap için kablo tipi seçilmeli (DC değerleri yalnız tipe özel tablolarda var).")
            if self.voltage_v is None:
                raise LineInputError("DC devrede gerilim girilmeli (ör. dizi gerilimi).")
            if self.device != DEVICE_NONE:
                raise LineInputError("DC devrede koruma cihazı kontrolü bu programda yok; cihazı 'Belirtilmedi' bırakın.")
            if self.harmonic3_pct:
                raise LineInputError("DC devrede harmonik oranı 0 olmalı.")
        if self.cores is not None and self.cores < 1:
            raise LineInputError("Damar sayısı en az 1 olmalı.")
        if self.conductor_class is not None and self.conductor_class not in (2, 5):
            raise LineInputError("İletken sınıfı 2 veya 5 olmalı.")
        if self.material == "AL" and self.conductor_class == 5:
            raise LineInputError("Esnek (sınıf 5) iletken yalnız bakır için tanımlı.")
        if self.vdrop_limit_pct is None or not (0 < self.vdrop_limit_pct <= 100):
            raise LineInputError("İzin verilen gerilim düşümü sınırı (%) girilmeli.")
        if self.upstream_vdrop_pct < 0 or self.upstream_vdrop_pct >= self.vdrop_limit_pct:
            raise LineInputError("Önceki (pano girişine kadar) gerilim düşümü 0 ile sınır arasında olmalı.")
        if self.circuits < 1:
            raise LineInputError("Devre sayısı en az 1 olmalı.")
        if self.harmonic3_pct < 0:
            raise LineInputError("Harmonik oranı negatif olamaz.")
        if self.reactance_ohm_km is not None and self.reactance_ohm_km < 0:
            raise LineInputError("Reaktans negatif olamaz.")
        if self.device not in DEVICES:
            raise LineInputError(f"Koruma cihazı tanınmadı: {self.device}")
        if self.device != DEVICE_NONE:
            pos("device_in_a", self.device_in_a, "Koruma anma akımı In")
        if self.device == DEVICE_MCB and self.mcb_curve not in ("B", "C", "D"):
            raise LineInputError("MCB eğrisi B, C veya D olmalı.")
        if self.ik_ka is not None:
            pos("ik", self.ik_ka, "Kısa devre akımı")
        if self.clearing_time_s is not None:
            pos("t", self.clearing_time_s, "Açma süresi")
        if self.let_through_i2t_a2s is not None:
            pos("i2t", self.let_through_i2t_a2s, "Geçirilen I²t")


@dataclass
class Check:
    name: str
    status: CheckStatus
    detail: str
    mandatory: bool = True


@dataclass
class SectionEvaluation:
    section_mm2: float
    status: CheckStatus
    checks: list[Check] = field(default_factory=list)
    iz_table_a: float | None = None
    iz_corrected_a: float | None = None
    factors: dict[str, Lookup] = field(default_factory=dict)
    r20_ohm_km: float | None = None
    conductor_temp_c: float | None = None
    r_ohm_km: float | None = None
    x_ohm_km: float | None = None
    vdrop_v: float | None = None
    vdrop_pct: float | None = None
    vdrop_total_pct: float | None = None
    power_loss_w: float | None = None
    max_length_vdrop_m: float | None = None
    sc_min_section_mm2: float | None = None
    isc_min_a: float | None = None
    im_worst_a: float | None = None
    max_length_sc_m: float | None = None
    data_source: str | None = None       # akım değerinin kaynağı: ÜRETİCİ VERİSİ / STANDART TABLO
    r_source: str = ""
    x_source: str = ""
    x_typical: bool = False

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.mandatory and c.status in (CheckStatus.FAIL, CheckStatus.NO_DATA)]

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)


@dataclass
class Scenario:
    name: str
    status: CheckStatus
    detail: str


@dataclass
class SizingResult:
    inp: LineInput
    evaluations: list[SectionEvaluation]
    recommended: SectionEvaluation | None
    warnings: list[str] = field(default_factory=list)
    table_ids: list[str] = field(default_factory=list)
    cable: CableType | None = None
    suitability: list[str] = field(default_factory=list)     # engelleyici uygunsuzluklar (sonuç üretilmez)
    confidence: str = CONF_NO_DATA
    assumptions: list[str] = field(default_factory=list)
    sensitivity: list[Scenario] = field(default_factory=list)
    marginal: bool = False                                     # SINIRDA: koşullar biraz kötüleşince KAL
    robust_section: float | None = None                        # bütün senaryolarda geçen en küçük kesit

    @property
    def summary_tr(self) -> str:
        i = self.inp
        kind = {SYSTEM_1P: "Tek faz", SYSTEM_3P: "Üç faz", SYSTEM_DC: "DC"}[i.system]
        cab = (self.cable.codes[0] if self.cable else f"{MATERIAL_TR[i.material]} {INSULATION_TR.get(i.insulation, i.insulation)}")
        head = f"{kind} {i.nominal_voltage():g} V, IB = {i.current_a:g} A, L = {i.length_m:g} m, {cab}, yöntem {i.method}"
        if self.suitability:
            return f"{head}: UYGUN DEĞİL — " + " ".join(self.suitability)
        if self.recommended is None:
            last = self.evaluations[-1] if self.evaluations else None
            why = "; ".join(last.reasons) if last else "tabloda kesit yok"
            return f"{head}: UYGUN KESİT BULUNAMADI. En büyük kesitte: {why}"
        r = self.recommended
        txt = (f"{head}: önerilen kesit {r.section_mm2:g} mm² — I'z = {r.iz_corrected_a:.1f} A, "
               f"ΔU = %{r.vdrop_pct:.2f} (toplam %{r.vdrop_total_pct:.2f} ≤ %{i.vdrop_limit_pct:g}); veri: {self.confidence}")
        if self.marginal:
            txt += (". SINIRDA: koşullar biraz kötüleşirse yetmiyor"
                    + (f"; dayanıklı seçim {self.robust_section:g} mm²" if self.robust_section else ""))
        return txt


def _factor_product(factors: dict[str, Lookup]) -> float | None:
    p = 1.0
    for lk in factors.values():
        if lk.value is None:
            return None
        p *= lk.value
    return p


def resolve_input(inp: LineInput, tables: LineTables) -> tuple[LineInput, CableType | None]:
    """Kablo tipi seçildiyse malzeme/yalıtım tipten alınır; iletken sınıfı boşsa varsayılan doldurulur."""
    ct = None
    if inp.cable_type:
        ct = find_type(inp.cable_type, tables)
        if ct is None:
            raise LineInputError(f"Kablo tipi tanınmadı: {inp.cable_type}")
        cls = inp.conductor_class or ct.conductor_class
        inp = replace(inp, cable_type=ct.id, material=ct.material, insulation=ct.insulation, conductor_class=cls)
        if inp.product is not None and inp.product.cable_type != ct.id:
            raise LineInputError(f"Seçilen üretici ürünü {inp.product.cable_type} tipinde; kablo tipi {ct.id}.")
    elif inp.conductor_class is None:
        inp = replace(inp, conductor_class=2)
    if inp.product is not None and ct is None:
        raise LineInputError("Üretici verisi yalnız bir kablo tipiyle birlikte kullanılabilir.")
    return inp, ct


def _model(ct: CableType | None) -> str | None:
    return "IEC" if ct is None else ct.ampacity_model


def correction_factors(inp: LineInput, tables: LineTables, ct: CableType | None = None) -> dict[str, Lookup]:
    f: dict[str, Lookup] = {}
    model = _model(ct)
    if model in (None, "IEC"):
        if inp.method == METHOD_D:
            f["k2 toprak sıcaklığı"] = tables.k2_ground(inp.insulation, inp.ground_c)
            f["k3 toprak ısıl direnci"] = tables.k3_soil(inp.soil_resistivity, inp.buried_in_duct)
            f["k4 gruplama"] = tables.k4_ground(inp.ground_clearance, inp.circuits)
        else:
            f["k1 ortam sıcaklığı"] = tables.k1_air(inp.insulation, inp.ambient_c)
            f["k4 gruplama"] = tables.k4_air(inp.arrangement, inp.circuits, inp.method)
    else:
        f["k1 ortam sıcaklığı"] = tables.tab_temp_factor(model, inp.ambient_c)
        gm = tables.tab_group_method(model, inp.method)
        if gm is not None:
            f["k4 gruplama"] = tables.k4_air(inp.arrangement, inp.circuits, gm)
        elif inp.circuits <= 1:
            f["k4 gruplama"] = Lookup(1.0, "tek devre/kablo → 1", "")
        else:
            f["k4 gruplama"] = Lookup(None, f"{tables.tab(model)['table_id']}: kaynakta gruplama katsayısı yok; "
                                            "birden çok devre için sonuç verilmez", tables.tab(model)["table_id"])
    if not inp.is_dc:
        f["k5 harmonik"] = tables.k5_harmonic(inp.harmonic3_pct)
    return f


def _table_ampacity(inp: LineInput, ct: CableType | None, section: float, tables: LineTables) -> Lookup:
    model = _model(ct)
    if model is None:
        return Lookup(None, f"{ct.codes[0]} için kaynaklı akım tablosu yok", "")
    if model == "IEC":
        return tables.ampacity(inp.material, inp.insulation, inp.loaded_conductors, inp.method, section)
    return tables.tab_ampacity(model, inp.method, inp.loaded_conductors, inp.cores, section)


def _ampacity(inp: LineInput, ct: CableType | None, section: float, tables: LineTables) -> tuple[Lookup, str]:
    """(I_z tablo değeri, kaynak etiketi). Üretici değeri koşulları uyuyorsa önceliklidir."""
    model = _model(ct)
    note = ""
    if inp.product is not None:
        ref_air = tables.tab_reference_ambient(model) if model not in (None, "IEC") else 30.0
        v, why = inp.product.ampacity(section, inp.method, inp.loaded_conductors, inp.cores,
                                      required_reference(inp.method, ref_air))
        if v is not None:
            return Lookup(v, why, "ÜRETİCİ"), SOURCE_MANUFACTURER
        note = f" [üretici değeri kullanılmadı: {why}]"
    lk = _table_ampacity(inp, ct, section, tables)
    return Lookup(lk.value, lk.note + note, lk.table_id), SOURCE_STANDARD


def _resistance20(inp: LineInput, ct: CableType | None, section: float, tables: LineTables) -> Lookup:
    if inp.product is not None:
        r = inp.product.r20(section)
        if r is not None:
            return Lookup(float(r), f"R20 = {r:g} Ω/km (üretici: {inp.product.label})", "ÜRETİCİ")
    return tables.resistance20(inp.material, section, inp.conductor_class or 2, bool(ct and ct.tinned))


def _reactance(inp: LineInput, ct: CableType | None, section: float, tables: LineTables) -> tuple[float, str, bool]:
    """(X Ω/km, açıklama, tipik değer mi)."""
    if inp.is_dc:
        return 0.0, "DC: reaktans yok", False
    if inp.reactance_ohm_km is not None:
        return float(inp.reactance_ohm_km), f"X = {inp.reactance_ohm_km:g} Ω/km (kullanıcı girdi)", False
    if inp.product is not None:
        x = inp.product.x(section)
        if x is not None:
            return float(x), f"X = {x:g} Ω/km (üretici: {inp.product.label})", False
    layout = inp.layout or ("TREFOIL" if inp.method == "F" else (ct.default_layout if ct else "MULTI"))
    lk = tables.typical_reactance(layout)
    if lk.value is None:
        return tables.default_reactance(), f"X = {tables.default_reactance():g} Ω/km (varsayılan; {lk.note})", True
    return lk.value, lk.note, True


def evaluate_section(inp: LineInput, section: float, tables: LineTables | None = None) -> SectionEvaluation:
    tables = tables or load_tables()
    inp, ct = resolve_input(inp, tables)
    model = _model(ct)
    ev = SectionEvaluation(section_mm2=section, status=CheckStatus.PASS)
    ib = float(inp.current_a)
    L_km = float(inp.length_m) / 1000.0
    theta_max = tables.max_conductor_temp(inp.insulation, model)
    theta_amb = inp.ground_c if inp.method == METHOD_D else inp.ambient_c

    # --- akım taşıma kapasitesi
    iz, ev.data_source = _ampacity(inp, ct, section, tables)
    ev.factors = correction_factors(inp, tables, ct)
    ev.iz_table_a = iz.value
    prod = _factor_product(ev.factors)
    if iz.value is None or prod is None:
        missing = [iz.note] if iz.value is None else [lk.note for lk in ev.factors.values() if lk.value is None]
        ev.checks.append(Check("Akım kapasitesi", CheckStatus.NO_DATA, "; ".join(missing)))
    else:
        ev.iz_corrected_a = iz.value * prod
        ok = ib <= ev.iz_corrected_a
        src = " (üretici)" if ev.data_source == SOURCE_MANUFACTURER else ""
        ev.checks.append(Check("Akım kapasitesi", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"IB = {ib:g} A {'≤' if ok else '>'} I'z = {iz.value:g}{src} × {prod:.3f} = "
                               f"{ev.iz_corrected_a:.1f} A"))

    # --- iletken sıcaklığı ve direnç
    r20 = _resistance20(inp, ct, section, tables)
    ev.r20_ohm_km = r20.value
    ev.r_source = r20.note
    if inp.temperature_mode == TEMP_ESTIMATED and ev.iz_corrected_a:
        ratio = min(1.0, ib / ev.iz_corrected_a)
        ev.conductor_temp_c = theta_amb + (theta_max - theta_amb) * ratio ** 2
    else:
        ev.conductor_temp_c = theta_max
    x, ev.x_source, ev.x_typical = _reactance(inp, ct, section, tables)
    ev.x_ohm_km = x
    V = inp.nominal_voltage()
    if inp.is_dc:
        b, n_loss, cos_phi, sin_phi = 2.0, 2.0, 1.0, 0.0
    else:
        b = 2.0 if inp.system == SYSTEM_1P else math.sqrt(3.0)
        n_loss = 2.0 if inp.system == SYSTEM_1P else 3.0
        cos_phi = inp.cos_phi
        sin_phi = math.sqrt(max(0.0, 1.0 - cos_phi ** 2))
    if r20.value is None:
        ev.checks.append(Check("Gerilim düşümü", CheckStatus.NO_DATA, r20.note))
    else:
        alpha = tables.alpha20(inp.material)
        ev.r_ohm_km = r20.value * (1.0 + alpha * (ev.conductor_temp_c - 20.0))
        per_a_km = b * (ev.r_ohm_km * cos_phi + x * sin_phi)        # V / (A·km)
        ev.vdrop_v = per_a_km * ib * L_km
        ev.vdrop_pct = 100.0 * ev.vdrop_v / V
        ev.vdrop_total_pct = ev.vdrop_pct + inp.upstream_vdrop_pct
        ev.power_loss_w = n_loss * ib ** 2 * ev.r_ohm_km * L_km
        room_v = (inp.vdrop_limit_pct - inp.upstream_vdrop_pct) / 100.0 * V
        ev.max_length_vdrop_m = 1000.0 * room_v / (per_a_km * ib) if per_a_km > 0 else None
        ok = ev.vdrop_total_pct <= inp.vdrop_limit_pct + 1e-9
        xs = "" if inp.is_dc else f", X = {x:g} Ω/km"
        ev.checks.append(Check("Gerilim düşümü", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"ΔU = {ev.vdrop_v:.2f} V (%{ev.vdrop_pct:.2f}), toplam %{ev.vdrop_total_pct:.2f} "
                               f"{'≤' if ok else '>'} %{inp.vdrop_limit_pct:g}; R({ev.conductor_temp_c:.0f} °C) = "
                               f"{ev.r_ohm_km:.4g} Ω/km{xs}"))

    _protection_checks(inp, ev, tables)
    _short_circuit_checks(inp, ev, tables, r20, ct)

    mand = [c for c in ev.checks if c.mandatory]
    if any(c.status is CheckStatus.FAIL for c in mand):
        ev.status = CheckStatus.FAIL
    elif any(c.status is CheckStatus.NO_DATA for c in mand):
        ev.status = CheckStatus.NO_DATA
    else:
        ev.status = CheckStatus.PASS
    return ev


def _protection_checks(inp: LineInput, ev: SectionEvaluation, tables: LineTables) -> None:
    if inp.device == DEVICE_NONE:
        ev.checks.append(Check("Aşırı yük koruması", CheckStatus.NOT_CHECKED,
                               "Koruma cihazı girilmedi; IB ≤ In ≤ Iz denetlenmedi", mandatory=False))
        return
    In = float(inp.device_in_a)
    ib = float(inp.current_a)
    if ev.iz_corrected_a is None:
        ev.checks.append(Check("Aşırı yük koruması", CheckStatus.NO_DATA, "I'z hesaplanamadı"))
        return
    pr = tables.protection
    if inp.device == DEVICE_FUSE:
        k3 = pr["fuse_gg_k3"]["below_16A" if In < 16 else "from_16A"]
        lim = ev.iz_corrected_a / k3
        ok = ib <= In <= lim
        ev.checks.append(Check("Aşırı yük koruması", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"gG: IB = {ib:g} ≤ In = {In:g} ≤ I'z/k3 = {ev.iz_corrected_a:.1f}/{k3:g} = {lim:.1f} A"
                               + ("" if ok else " sağlanmıyor")))
    else:
        ok = ib <= In <= ev.iz_corrected_a
        ev.checks.append(Check("Aşırı yük koruması", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"IB = {ib:g} ≤ In = {In:g} ≤ I'z = {ev.iz_corrected_a:.1f} A"
                               + ("" if ok else " sağlanmıyor") + " (kesicide I2 ≤ 1,45 In)"))


def _short_circuit_checks(inp: LineInput, ev: SectionEvaluation, tables: LineTables, r20: Lookup,
                          ct: CableType | None = None) -> None:
    S = ev.section_mm2
    # v0.30: akım sınırlayıcı cihazın (MCB, gG sigorta) üretici eğrisinden geçirdiği I²t biliniyorsa
    # IEC 60364-4-43 434.5.2: k²S² ≥ I²t → S ≥ √(I²t)/k (sabit açma süresi varsayımından daha gerçekçi)
    if inp.let_through_i2t_a2s is not None:
        k = tables.k_short_circuit(inp.material, inp.insulation, S, ct.k_sc if ct else "AUTO")
        if k.value is None:
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NO_DATA, k.note))
        else:
            ev.sc_min_section_mm2 = math.sqrt(inp.let_through_i2t_a2s) / k.value
            ok = S >= ev.sc_min_section_mm2
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.PASS if ok else CheckStatus.FAIL,
                                   f"S ≥ √(I²t)/k = √{inp.let_through_i2t_a2s:g}/{k.value:g} = "
                                   f"{ev.sc_min_section_mm2:.2f} mm² (I²t cihaz eğrisinden)"))
    # ısıl dayanım (hat başındaki en büyük kısa devre)
    elif inp.ik_ka is None or inp.clearing_time_s is None:
        ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NOT_CHECKED,
                               "Ik ve açma süresi girilmedi", mandatory=False))
    else:
        t = float(inp.clearing_time_s)
        k = tables.k_short_circuit(inp.material, inp.insulation, S, ct.k_sc if ct else "AUTO")
        if k.value is None:
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NO_DATA, k.note))
        elif t > tables.sc_max_time():
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NO_DATA,
                                   f"Açma süresi {t:g} s > {tables.sc_max_time():g} s: adyabatik formül geçersiz"))
        else:
            ik = float(inp.ik_ka) * 1000.0
            ev.sc_min_section_mm2 = ik * math.sqrt(t) / k.value
            ok = S >= ev.sc_min_section_mm2
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.PASS if ok else CheckStatus.FAIL,
                                   f"S ≥ Ik·√t/k = {ik:g}·√{t:g}/{k.value:g} = {ev.sc_min_section_mm2:.2f} mm²"))
    # en düşük kısa devre ve ani açma
    if inp.is_dc:
        ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NOT_CHECKED,
                               "DC devrede bu program hesaplamaz (güneş paneli dizilerinde kısa devre akımı sınırlıdır; "
                               "koruma üretici ve IEC 60364-7-712'ye göre seçilmeli)", mandatory=False))
        return
    if inp.device == DEVICE_NONE:
        ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NOT_CHECKED,
                               "Koruma cihazı girilmedi", mandatory=False))
        return
    pr = tables.protection
    In = float(inp.device_in_a)
    if inp.device == DEVICE_MCB:
        im = pr["mcb_im_max_multiple"][inp.mcb_curve] * In
        im_note = f"{inp.mcb_curve} eğrisi üst sınırı {pr['mcb_im_max_multiple'][inp.mcb_curve]:g}·In"
    elif inp.device == DEVICE_CB:
        if inp.cb_im_a is None:
            ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NO_DATA,
                                   "Kesicinin ani açma ayarı Im girilmedi"))
            return
        im = pr["industrial_im_tolerance"] * float(inp.cb_im_a)
        im_note = f"Im = {float(inp.cb_im_a):g} A × {pr['industrial_im_tolerance']:g} (tolerans)"
    else:
        if inp.fuse_ia_a is None:
            ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NO_DATA,
                                   "Sigortada Ia (üretici eğrisinden) girilmedi"))
            return
        im = float(inp.fuse_ia_a)
        im_note = "Ia (üretici eğrisi)"
    ev.im_worst_a = im
    if r20.value is None:
        ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NO_DATA, r20.note))
        return
    theta_max = tables.max_conductor_temp(inp.insulation, _model(ct))
    r_hot = r20.value * (1.0 + tables.alpha20(inp.material) * (theta_max - 20.0))
    inc = pr["skin_increase_pct"].get(f"{S:g}")
    if S > 120 and inc is None:
        ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.NO_DATA,
                               f"{S:g} mm² için deri etkisi düzeltmesi kaynakta yok"))
        return
    if inc is not None:
        r_hot *= 1.0 + float(inc) / 100.0
    L_km = float(inp.length_m) / 1000.0
    if inp.system == SYSTEM_3P and not inp.has_neutral:
        U = inp.nominal_voltage()
        kind = "faz-faz"
    elif inp.system == SYSTEM_3P:
        U = inp.nominal_voltage() / math.sqrt(3.0)
        kind = "faz-nötr"
    else:
        U = inp.nominal_voltage()
        kind = "faz-nötr"
    zr = 2.0 * L_km * r_hot
    zx = 2.0 * L_km * (ev.x_ohm_km or 0.0) if S > 120 else 0.0
    zd = math.hypot(zr, zx)
    ev.isc_min_a = pr["min_sc_voltage_factor"] * U / zd
    ev.max_length_sc_m = inp.length_m * ev.isc_min_a / im
    ok = ev.isc_min_a >= im
    ev.checks.append(Check("Hat sonu kısa devrede açma", CheckStatus.PASS if ok else CheckStatus.FAIL,
                           f"{kind} Isc_min = 0,8·{U:.0f}/{zd:.4f} Ω = {ev.isc_min_a:.0f} A "
                           f"{'≥' if ok else '<'} {im:.0f} A ({im_note}); en uzun hat ≈ {ev.max_length_sc_m:.0f} m"))


def _sections(inp: LineInput, ct: CableType | None, tables: LineTables) -> list[float]:
    model = _model(ct)
    if model is None:
        secs: set[float] = set()
    elif model == "IEC":
        secs = set(tables.sections(inp.material, inp.method))
    else:
        secs = set(tables.tab_sections(model, inp.method))
    if inp.product is not None:
        secs |= set(inp.product.sections())
    return sorted(secs)


def _scenarios(inp: LineInput) -> list[tuple[str, LineInput]]:
    """Duyarlılık: koşullar biraz kötüleşirse? (ortam +5 °C, hat boyu +%10, bir devre daha)."""
    out = []
    if inp.method == METHOD_D:
        out.append(("Toprak sıcaklığı +5 °C", replace(inp, ground_c=inp.ground_c + 5.0)))
    else:
        out.append(("Ortam sıcaklığı +5 °C", replace(inp, ambient_c=inp.ambient_c + 5.0)))
    out.append(("Hat boyu +%10", replace(inp, length_m=inp.length_m * 1.10)))
    out.append(("Aynı grupta bir devre daha", replace(inp, circuits=inp.circuits + 1)))
    return out


def sensitivity(inp: LineInput, section: float, tables: LineTables | None = None) -> list[Scenario]:
    tables = tables or load_tables()
    res = []
    for name, sc in _scenarios(inp):
        ev = evaluate_section(sc, section, tables)
        bad = [c for c in ev.checks if c.mandatory and c.status is not CheckStatus.PASS]
        res.append(Scenario(name, ev.status, "; ".join(f"{c.name}: {c.detail}" for c in bad) if bad else "geçiyor"))
    return res


def _confidence(inp: LineInput, rec: SectionEvaluation | None) -> tuple[str, list[str]]:
    if rec is None:
        return CONF_NO_DATA, []
    assumptions: list[str] = []
    if inp.temperature_mode == TEMP_ESTIMATED:
        assumptions.append("İletken sıcaklığı yükten yaklaşık formülle tahmin edildi.")
    if rec.x_typical and not inp.is_dc and rec.r_ohm_km is not None:
        sin_phi = math.sqrt(max(0.0, 1.0 - inp.cos_phi ** 2))
        xs = (rec.x_ohm_km or 0.0) * sin_phi
        share = xs / (rec.r_ohm_km * inp.cos_phi + xs) if xs > 0 else 0.0
        if share >= 0.10:
            assumptions.append(f"Reaktans tipik değerle alındı ({rec.x_source}); gerilim düşümündeki payı "
                               f"%{100 * share:.0f}. Üretici değeri girilirse sonuç kesinleşir.")
    base = SOURCE_MANUFACTURER if rec.data_source == SOURCE_MANUFACTURER else SOURCE_STANDARD
    return (CONF_ASSUMED if assumptions else base), assumptions


def size_line(inp: LineInput, tables: LineTables | None = None) -> SizingResult:
    """Tablodaki tüm kesitleri değerlendirir; bütün zorunlu kontrolleri geçen en küçük kesiti önerir."""
    inp.validate()
    tables = tables or load_tables()
    inp, ct = resolve_input(inp, tables)
    warnings: list[str] = []
    if ct is not None:
        errs = suitability_errors(ct, method=inp.method, system=inp.system, voltage_v=inp.nominal_voltage(),
                                  conductor_class=inp.conductor_class or ct.conductor_class)
        if errs and not (ct.ampacity_model is None and inp.product is not None and len(errs) == 1):
            return SizingResult(inp=inp, evaluations=[], recommended=None, cable=ct, suitability=errs,
                                warnings=list(ct.notes))
        warnings += list(ct.notes)
    model = _model(ct)
    if model == "IEC" and inp.method == METHOD_D and inp.circuits > 1:
        warnings.append("Toprak gruplama tablosunun (B.52.18) doğrudan gömülü mü kanal içi mi olduğu kaynakta "
                        "açık değil; sonuç IEC metniyle doğrulanmalı.")
    if model == "IEC" and inp.method == "A1":
        warnings.append("A1 sütunları kaynakta ters etiketli göründüğü için düzeltilerek kullanıldı (kaynak tablo notu).")
    if inp.device == DEVICE_NONE and not inp.is_dc:
        warnings.append("Koruma cihazı girilmedi: aşırı yük ve hat sonu kısa devre koşulları denetlenmedi.")
    if inp.ik_ka is None or inp.clearing_time_s is None:
        warnings.append("Kısa devre akımı ve açma süresi girilmedi: ısıl dayanım denetlenmedi.")
    if inp.temperature_mode == TEMP_ESTIMATED:
        warnings.append("İletken sıcaklığı yaklaşık formülle tahmin edildi; ihtiyatlı seçim için 'en yüksek' kipini kullanın.")
    if inp.system == SYSTEM_3P and inp.voltage_v is not None and inp.voltage_v < 300:
        warnings.append("Üç fazda gerilim fazlar arası (ör. 400 V) girilmeli; girilen değer faz-nötr gibi görünüyor.")
    secs = _sections(inp, ct, tables)
    evals = [evaluate_section(inp, s, tables) for s in secs]
    rec = next((e for e in evals if e.status is CheckStatus.PASS), None)
    tids = sorted({lk.table_id for e in evals[:1] for lk in e.factors.values() if lk.table_id})
    conf, assumptions = _confidence(inp, rec)
    res = SizingResult(inp=inp, evaluations=evals, recommended=rec, warnings=warnings, table_ids=tids, cable=ct,
                       confidence=conf, assumptions=assumptions)
    if rec is not None:
        res.sensitivity = sensitivity(inp, rec.section_mm2, tables)
        res.marginal = any(sc.status is not CheckStatus.PASS for sc in res.sensitivity)
        if res.marginal:
            for e in evals:
                if e.section_mm2 > rec.section_mm2 and e.status is CheckStatus.PASS and all(
                        sc.status is CheckStatus.PASS for sc in sensitivity(inp, e.section_mm2, tables)):
                    res.robust_section = e.section_mm2
                    break
        else:
            res.robust_section = rec.section_mm2
    return res


def vdrop_profile(inp: LineInput, section: float, points: int = 50,
                  tables: LineTables | None = None) -> list[tuple[float, float]]:
    """Hat boyunca (0..L) toplam gerilim düşümü yüzdesi; grafik için. Veri yoksa boş liste."""
    tables = tables or load_tables()
    ev = evaluate_section(inp, section, tables)
    if ev.vdrop_pct is None:
        return []
    out = []
    for i in range(points + 1):
        x = inp.length_m * i / points
        out.append((x, inp.upstream_vdrop_pct + ev.vdrop_pct * i / points))
    return out
