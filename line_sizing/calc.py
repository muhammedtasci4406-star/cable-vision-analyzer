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
from dataclasses import dataclass, field
from enum import Enum

from line_sizing.tables import (
    INSULATIONS,
    MATERIAL_TR,
    MATERIALS,
    METHOD_D,
    METHODS,
    LineTables,
    Lookup,
    load_tables,
)

SYSTEM_1P = "1F"      # faz + nötr, 2 yüklü iletken
SYSTEM_3P = "3F"      # dengeli üç faz, 3 yüklü iletken
SYSTEMS = (SYSTEM_1P, SYSTEM_3P)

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
    conductor_class: int = 2             # IEC 60228: 2 (çok telli/som), 5 (esnek; yalnız bakır)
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
    label: str = ""

    def nominal_voltage(self) -> float:
        if self.voltage_v is not None:
            return float(self.voltage_v)
        return 230.0 if self.system == SYSTEM_1P else 400.0

    @property
    def loaded_conductors(self) -> int:
        return 2 if self.system == SYSTEM_1P else 3

    def validate(self) -> None:
        def pos(name, v, tr):
            if v is None or not math.isfinite(float(v)) or float(v) <= 0:
                raise LineInputError(f"{tr} sıfırdan büyük bir sayı olmalı (girilen: {v}).")
        pos("length_m", self.length_m, "Hat uzunluğu")
        pos("current_a", self.current_a, "Yük akımı")
        pos("voltage", self.nominal_voltage(), "Gerilim")
        if self.system not in SYSTEMS:
            raise LineInputError(f"Sistem 1F veya 3F olmalı (girilen: {self.system}).")
        if not (0 < self.cos_phi <= 1):
            raise LineInputError("cos φ 0 ile 1 arasında olmalı.")
        if self.material not in MATERIALS:
            raise LineInputError(f"İletken malzemesi tanınmadı: {self.material}")
        if self.insulation not in INSULATIONS:
            raise LineInputError(f"Yalıtım tanınmadı: {self.insulation}")
        if self.method not in METHODS:
            raise LineInputError(f"Döşeme yöntemi tanınmadı: {self.method}")
        if self.conductor_class not in (2, 5):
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

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if c.mandatory and c.status in (CheckStatus.FAIL, CheckStatus.NO_DATA)]

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)


@dataclass
class SizingResult:
    inp: LineInput
    evaluations: list[SectionEvaluation]
    recommended: SectionEvaluation | None
    warnings: list[str] = field(default_factory=list)
    table_ids: list[str] = field(default_factory=list)

    @property
    def summary_tr(self) -> str:
        i = self.inp
        head = (f"{'Tek faz' if i.system == SYSTEM_1P else 'Üç faz'} {i.nominal_voltage():g} V, IB = {i.current_a:g} A, "
                f"L = {i.length_m:g} m, {MATERIAL_TR[i.material]} {i.insulation}, yöntem {i.method}")
        if self.recommended is None:
            last = self.evaluations[-1] if self.evaluations else None
            why = "; ".join(last.reasons) if last else "tabloda kesit yok"
            return f"{head}: UYGUN KESİT BULUNAMADI. En büyük kesitte: {why}"
        r = self.recommended
        return (f"{head}: önerilen kesit {r.section_mm2:g} mm² — I'z = {r.iz_corrected_a:.1f} A, "
                f"ΔU = %{r.vdrop_pct:.2f} (toplam %{r.vdrop_total_pct:.2f} ≤ %{i.vdrop_limit_pct:g})")


def _factor_product(factors: dict[str, Lookup]) -> float | None:
    p = 1.0
    for lk in factors.values():
        if lk.value is None:
            return None
        p *= lk.value
    return p


def correction_factors(inp: LineInput, tables: LineTables) -> dict[str, Lookup]:
    f: dict[str, Lookup] = {}
    if inp.method == METHOD_D:
        f["k2 toprak sıcaklığı"] = tables.k2_ground(inp.insulation, inp.ground_c)
        f["k3 toprak ısıl direnci"] = tables.k3_soil(inp.soil_resistivity, inp.buried_in_duct)
        f["k4 gruplama"] = tables.k4_ground(inp.ground_clearance, inp.circuits)
    else:
        f["k1 ortam sıcaklığı"] = tables.k1_air(inp.insulation, inp.ambient_c)
        f["k4 gruplama"] = tables.k4_air(inp.arrangement, inp.circuits, inp.method)
    f["k5 harmonik"] = tables.k5_harmonic(inp.harmonic3_pct)
    return f


def evaluate_section(inp: LineInput, section: float, tables: LineTables | None = None) -> SectionEvaluation:
    tables = tables or load_tables()
    ev = SectionEvaluation(section_mm2=section, status=CheckStatus.PASS)
    ib = float(inp.current_a)
    L_km = float(inp.length_m) / 1000.0
    theta_max = tables.max_conductor_temp(inp.insulation)
    theta_amb = inp.ground_c if inp.method == METHOD_D else inp.ambient_c

    # --- akım taşıma kapasitesi
    iz = tables.ampacity(inp.material, inp.insulation, inp.loaded_conductors, inp.method, section)
    ev.factors = correction_factors(inp, tables)
    ev.iz_table_a = iz.value
    prod = _factor_product(ev.factors)
    if iz.value is None or prod is None:
        missing = [iz.note] if iz.value is None else [lk.note for lk in ev.factors.values() if lk.value is None]
        ev.checks.append(Check("Akım kapasitesi", CheckStatus.NO_DATA, "; ".join(missing)))
    else:
        ev.iz_corrected_a = iz.value * prod
        ok = ib <= ev.iz_corrected_a
        ev.checks.append(Check("Akım kapasitesi", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"IB = {ib:g} A {'≤' if ok else '>'} I'z = {iz.value:g} × {prod:.3f} = "
                               f"{ev.iz_corrected_a:.1f} A"))

    # --- iletken sıcaklığı ve direnç
    r20 = tables.resistance20(inp.material, section, inp.conductor_class)
    ev.r20_ohm_km = r20.value
    if inp.temperature_mode == TEMP_ESTIMATED and ev.iz_corrected_a:
        ratio = min(1.0, ib / ev.iz_corrected_a)
        ev.conductor_temp_c = theta_amb + (theta_max - theta_amb) * ratio ** 2
    else:
        ev.conductor_temp_c = theta_max
    x = inp.reactance_ohm_km if inp.reactance_ohm_km is not None else tables.default_reactance()
    ev.x_ohm_km = x
    V = inp.nominal_voltage()
    b = 2.0 if inp.system == SYSTEM_1P else math.sqrt(3.0)
    n_loss = 2.0 if inp.system == SYSTEM_1P else 3.0
    sin_phi = math.sqrt(max(0.0, 1.0 - inp.cos_phi ** 2))
    if r20.value is None:
        ev.checks.append(Check("Gerilim düşümü", CheckStatus.NO_DATA, r20.note))
    else:
        alpha = tables.alpha20(inp.material)
        ev.r_ohm_km = r20.value * (1.0 + alpha * (ev.conductor_temp_c - 20.0))
        per_a_km = b * (ev.r_ohm_km * inp.cos_phi + x * sin_phi)        # V / (A·km)
        ev.vdrop_v = per_a_km * ib * L_km
        ev.vdrop_pct = 100.0 * ev.vdrop_v / V
        ev.vdrop_total_pct = ev.vdrop_pct + inp.upstream_vdrop_pct
        ev.power_loss_w = n_loss * ib ** 2 * ev.r_ohm_km * L_km
        room_v = (inp.vdrop_limit_pct - inp.upstream_vdrop_pct) / 100.0 * V
        ev.max_length_vdrop_m = 1000.0 * room_v / (per_a_km * ib) if per_a_km > 0 else None
        ok = ev.vdrop_total_pct <= inp.vdrop_limit_pct + 1e-9
        ev.checks.append(Check("Gerilim düşümü", CheckStatus.PASS if ok else CheckStatus.FAIL,
                               f"ΔU = {ev.vdrop_v:.2f} V (%{ev.vdrop_pct:.2f}), toplam %{ev.vdrop_total_pct:.2f} "
                               f"{'≤' if ok else '>'} %{inp.vdrop_limit_pct:g}; R({ev.conductor_temp_c:.0f} °C) = "
                               f"{ev.r_ohm_km:.4g} Ω/km, X = {x:g} Ω/km"))

    _protection_checks(inp, ev, tables)
    _short_circuit_checks(inp, ev, tables, r20)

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


def _short_circuit_checks(inp: LineInput, ev: SectionEvaluation, tables: LineTables, r20: Lookup) -> None:
    S = ev.section_mm2
    # ısıl dayanım (hat başındaki en büyük kısa devre)
    if inp.ik_ka is None or inp.clearing_time_s is None:
        ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NOT_CHECKED,
                               "Ik ve açma süresi girilmedi", mandatory=False))
    else:
        t = float(inp.clearing_time_s)
        k = tables.k_short_circuit(inp.material, inp.insulation, S)
        if t > tables.sc_max_time():
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.NO_DATA,
                                   f"Açma süresi {t:g} s > {tables.sc_max_time():g} s: adyabatik formül geçersiz"))
        else:
            ik = float(inp.ik_ka) * 1000.0
            ev.sc_min_section_mm2 = ik * math.sqrt(t) / k.value
            ok = S >= ev.sc_min_section_mm2
            ev.checks.append(Check("Kısa devre ısıl dayanımı", CheckStatus.PASS if ok else CheckStatus.FAIL,
                                   f"S ≥ Ik·√t/k = {ik:g}·√{t:g}/{k.value:g} = {ev.sc_min_section_mm2:.2f} mm²"))
    # en düşük kısa devre ve ani açma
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
    theta_max = tables.max_conductor_temp(inp.insulation)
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


def size_line(inp: LineInput, tables: LineTables | None = None) -> SizingResult:
    """Tablodaki tüm kesitleri değerlendirir; bütün zorunlu kontrolleri geçen en küçük kesiti önerir."""
    inp.validate()
    tables = tables or load_tables()
    warnings: list[str] = []
    if inp.method == METHOD_D and inp.circuits > 1:
        warnings.append("Toprak gruplama tablosunun (B.52.18) doğrudan gömülü mü kanal içi mi olduğu kaynakta "
                        "açık değil; sonuç IEC metniyle doğrulanmalı.")
    if inp.method == "A1":
        warnings.append("A1 sütunları kaynakta ters etiketli göründüğü için düzeltilerek kullanıldı (kaynak tablo notu).")
    if inp.device == DEVICE_NONE:
        warnings.append("Koruma cihazı girilmedi: aşırı yük ve hat sonu kısa devre koşulları denetlenmedi.")
    if inp.ik_ka is None or inp.clearing_time_s is None:
        warnings.append("Kısa devre akımı ve açma süresi girilmedi: ısıl dayanım denetlenmedi.")
    if inp.temperature_mode == TEMP_ESTIMATED:
        warnings.append("İletken sıcaklığı yaklaşık formülle tahmin edildi; ihtiyatlı seçim için 'en yüksek' kipini kullanın.")
    if inp.system == SYSTEM_3P and inp.voltage_v is not None and inp.voltage_v < 300:
        warnings.append("Üç fazda gerilim fazlar arası (ör. 400 V) girilmeli; girilen değer faz-nötr gibi görünüyor.")
    evals = [evaluate_section(inp, s, tables) for s in tables.sections(inp.material, inp.method)]
    rec = next((e for e in evals if e.status is CheckStatus.PASS), None)
    tids = sorted({lk.table_id for e in evals[:1] for lk in e.factors.values() if lk.table_id})
    return SizingResult(inp=inp, evaluations=evals, recommended=rec, warnings=warnings, table_ids=tids)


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
