"""Hat hesabı ek kontrolleri (v0.32): Zs / TT-RCD, PE kesiti, harmonikli nötr, ekonomik kesit, kabul testi.

Formüller (sayılar ``data/earth_fault.json`` içinde, kaynaklarıyla):
* TN dolaylı temas (IEC 60364-4-41 411.4.4): Zs · Ia ≤ U0. Zs = Ze + L·(Rfaz + RPE) / 1000,
  dirençler iletkenin en yüksek çalışma sıcaklığında: Rθ = R20·[1 + α20·(θ − 20)].
  Ia: MCB'de ani açma eğrisinin üst sınırı (B 5·In, C 10·In, D 20·In; ``protection.json``),
  ani açma 0,1 s'nin altında olduğu için Tablo 41.1 süresi sağlanır. Sigortada Ia üretici
  eğrisinden kullanıcıca girilir; girilmezse VERİ YOK.
* TT (411.5.3): RA · IΔn ≤ 50 V.
* PE kesiti (IEC 60364-5-54, EIG): Sph ≤ 16 → Sph; 16 < Sph ≤ 35 → 16; Sph > 35 → Sph/2.
* Harmonikli nötr (IEC 60364-5-52 Ek E): %33'e kadar faz akımı / k5; üstünde IN = 3·h3·IB, IN / k5.
* Ekonomik kesit: basitleştirilmiş toplam sahip olma maliyeti = kablo fiyatı·L + yıllık kayıp
  enerjisi bedeli · bugünkü değer çarpanı. IEC 60287-3-2'nin tam formülü (yük artışı, enerji fiyatı
  artışı, talep ücreti) UYGULANMAZ; fiyatlar ve süreler kullanıcı girdisidir.
* Kabul testi (IEC 60364-6 Tablo 6.1; RCD süreleri IEC 61008-1).

Qt içe aktarmaz.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from line_sizing.calc import CheckStatus
from line_sizing.tables import LineTables, load_tables

DATA_FILE = Path(__file__).with_name("data") / "earth_fault.json"

# IEC 60228 standart kesit serisi (mm²)
STANDARD_SECTIONS = (1.5, 2.5, 4.0, 6.0, 10.0, 16.0, 25.0, 35.0, 50.0, 70.0, 95.0, 120.0, 150.0,
                     185.0, 240.0, 300.0, 400.0, 500.0, 630.0)

EARTHING_TN = "TN"
EARTHING_TT = "TT"


@lru_cache(maxsize=2)
def load_earth_fault(path: str | None = None) -> dict:
    d = json.loads(Path(path or DATA_FILE).read_text(encoding="utf-8"))
    for k in ("table_id", "source_url", "accessed", "status"):
        if not d.get(k):
            raise ValueError(f"earth_fault.json: kaynak meta verisi eksik ({k})")
    return d


def _num(v: float, nd: int = 2) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def _g(v: float) -> str:
    return f"{v:g}".replace(".", ",")


def _money(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".")


def round_up_section(s: float) -> float | None:
    for std in STANDARD_SECTIONS:
        if std >= s - 1e-9:
            return std
    return None


def resistance_at(tables: LineTables, material: str, section: float, temp_c: float,
                  conductor_class: int = 2) -> float | None:
    """Ω/km, θ sıcaklığında. Tabloda yoksa None."""
    lk = tables.resistance20(material, section, conductor_class)
    if lk.value is None:
        return None
    return float(lk.value) * (1.0 + tables.alpha20(material) * (temp_c - 20.0))


# ----------------------------------------------------------------- Tablo 41.1
def disconnection_time(u0: float, earthing: str, distribution: bool = False) -> float | None:
    d = load_earth_fault()["disconnection_times_s"]
    if distribution:
        return float(d["tn_distribution_s"]) if earthing == EARTHING_TN else None
    for r in d["rows"]:
        if r["u0_min"] < u0 <= r["u0_max"]:
            return float(r[earthing])
    return None


@dataclass
class ZsResult:
    status: CheckStatus
    zs_ohm: float | None = None
    zs_max_ohm: float | None = None
    ia_a: float | None = None
    t_max_s: float | None = None
    max_length_m: float | None = None
    lines: list[str] = field(default_factory=list)

    def text_tr(self) -> str:
        return "\n".join([f"Zs kontrolü: {self.status.value}"] + self.lines)


def zs_check(*, u0: float, ze_ohm: float | None, length_m: float, section: float, pe_section: float,
             material: str, insulation: str, device: str, curve: str | None = None, in_a: float | None = None,
             ia_user_a: float | None = None, distribution: bool = False, conductor_class: int = 2,
             tables: LineTables | None = None) -> ZsResult:
    """TN sistemde dolaylı temas koruması: Zs·Ia ≤ U0."""
    tables = tables or load_tables()
    res = ZsResult(CheckStatus.NO_DATA)
    res.t_max_s = disconnection_time(u0, EARTHING_TN, distribution)
    if res.t_max_s is None:
        res.lines.append(f"U0 = {u0:g} V için doğrulanmış açma süresi satırı yok (VERİ YOK).")
    else:
        res.lines.append(f"İzin verilen en uzun açma süresi: {_g(res.t_max_s)} s (IEC 60364-4-41 Tablo 41.1"
                         + (", dağıtım devresi" if distribution else ", son devre") + ").")
    if ze_ohm is None:
        res.lines.append("Kaynak empedansı Ze girilmedi: dağıtım şirketinden veya ölçümle alınmalı (VERİ YOK).")
        return res
    theta = tables.max_conductor_temp(insulation)
    r_ph = resistance_at(tables, material, section, theta, conductor_class)
    r_pe = resistance_at(tables, material, pe_section, theta, conductor_class)
    if r_ph is None or r_pe is None:
        res.lines.append("Faz veya PE kesitinin IEC 60228 direnci tabloda yok (VERİ YOK).")
        return res
    loop_per_m = (r_ph + r_pe) / 1000.0
    res.zs_ohm = ze_ohm + length_m * loop_per_m
    res.lines.append(f"Zs = Ze + L·(Rfaz + RPE) = {_num(ze_ohm, 3)} + {length_m:g}·({_num(r_ph, 3)} + "
                     f"{_num(r_pe, 3)})/1000 = {_num(res.zs_ohm, 3)} Ω (iletken {theta:g} °C).")
    prot = tables.protection
    if ia_user_a:
        res.ia_a = float(ia_user_a)
        res.lines.append(f"Ia = {ia_user_a:g} A (kullanıcı girdisi, üretici açma eğrisinden).")
    elif device == "MCB" and curve in prot["mcb_im_max_multiple"] and in_a:
        mult = float(prot["mcb_im_max_multiple"][curve])
        res.ia_a = mult * in_a
        res.lines.append(f"Ia = {mult:g}·In = {res.ia_a:g} A ({curve} eğrisi ani açma üst sınırı, açma < 0,1 s).")
    elif device == "KESICI" and in_a:
        res.lines.append("Endüstriyel kesicide Ia = 1,2·Im ayarı; Im girilmediği için Ia elle girilmeli (VERİ YOK).")
    else:
        res.lines.append("Ia bilinmiyor: sigortada açma süresine karşılık gelen akım üretici eğrisinden "
                         "girilmeli (VERİ YOK).")
    if res.ia_a is None or res.t_max_s is None:
        return res
    res.zs_max_ohm = u0 / res.ia_a
    if res.zs_max_ohm > ze_ohm:
        res.max_length_m = (res.zs_max_ohm - ze_ohm) / loop_per_m
    else:
        res.max_length_m = 0.0
    ok = res.zs_ohm <= res.zs_max_ohm
    res.status = CheckStatus.PASS if ok else CheckStatus.FAIL
    res.lines.append(f"Zs,max = U0/Ia = {u0:g}/{res.ia_a:g} = {_num(res.zs_max_ohm, 3)} Ω → "
                     f"{'sağlanıyor' if ok else 'SAĞLANMIYOR'}; bu kesitle en uzun hat ≈ {res.max_length_m:.0f} m.")
    if not ok:
        res.lines.append("Çözüm: kesiti/PE kesitini büyütün, daha düşük eğrili kesici veya RCD kullanın.")
    return res


@dataclass
class TTResult:
    status: CheckStatus
    touch_v: float | None
    ra_max_ohm: float | None
    lines: list[str]

    def text_tr(self) -> str:
        return "\n".join([f"TT / RCD kontrolü: {self.status.value}"] + self.lines)


def rcd_tt_check(ra_ohm: float | None, idn_a: float, u0: float = 230.0) -> TTResult:
    ul = float(load_earth_fault()["tt_touch_voltage_limit_v"])
    lines = []
    t = disconnection_time(u0, EARTHING_TT)
    if t is not None:
        lines.append(f"RCD açma süresi en çok {_g(t)} s olmalı (Tablo 41.1, TT).")
    ra_max = ul / idn_a if idn_a > 0 else None
    if ra_max is not None:
        lines.append(f"RA,max = {ul:g} V / IΔn = {ul:g}/{idn_a:g} = {_num(ra_max, 1)} Ω (IEC 60364-4-41 411.5.3).")
    if ra_ohm is None or ra_max is None:
        lines.append("Topraklayıcı direnci RA ölçülüp girilmeli (VERİ YOK).")
        return TTResult(CheckStatus.NO_DATA, None, ra_max, lines)
    uv = ra_ohm * idn_a
    ok = uv <= ul
    lines.append(f"RA·IΔn = {ra_ohm:g}·{idn_a:g} = {_num(uv, 1)} V {'≤' if ok else '>'} {ul:g} V.")
    return TTResult(CheckStatus.PASS if ok else CheckStatus.FAIL, uv, ra_max, lines)


# ----------------------------------------------------------------- PE ve nötr
def pe_section(phase_section: float) -> tuple[float | None, str]:
    r = load_earth_fault()["pe_section_rule"]
    if phase_section <= r["upto"]:
        s, why = phase_section, f"Sfaz ≤ {r['upto']} → SPE = Sfaz"
    elif phase_section <= r["mid_max"]:
        s, why = float(r["mid_value"]), f"{r['upto']} < Sfaz ≤ {r['mid_max']} → SPE"
    else:
        s, why = round_up_section(phase_section / 2.0), f"Sfaz > {r['mid_max']} → SPE = Sfaz/2"
    if s is None:
        return None, "Standart kesit serisinin dışında (VERİ YOK)."
    return s, f"{why} = {_g(s)} mm² (aynı malzeme; IEC 60364-5-54 basitleştirilmiş yöntem)."


@dataclass
class NeutralResult:
    basis: str | None          # "FAZ" / "NOTR" / None
    factor: float | None
    neutral_current_a: float | None
    design_current_a: float | None
    lines: list[str]

    def text_tr(self) -> str:
        return "\n".join(self.lines)


def harmonic_neutral(ib_a: float, h3_pct: float) -> NeutralResult:
    """Dört/beş damarlı dengeli üç faz devrede 3. harmonik etkisi."""
    bands = load_earth_fault()["neutral_harmonic"]["bands"]
    if h3_pct < 0 or h3_pct > 100:
        return NeutralResult(None, None, None, None, ["3. harmonik oranı %0–100 arasında olmalı."])
    band = next(b for b in bands if h3_pct <= b["max_pct"])
    f = float(band["factor"])
    in_a = 3.0 * h3_pct / 100.0 * ib_a
    if band["basis"] == "FAZ":
        design = ib_a / f
        lines = [f"3. harmonik %{h3_pct:g} → kesit faz akımına göre seçilir, k5 = {f:g}.",
                 f"Tasarım akımı = IB/k5 = {ib_a:g}/{f:g} = {_num(design, 1)} A."]
    else:
        design = in_a / f
        lines = [f"3. harmonik %{h3_pct:g} → kesit NÖTR akımına göre seçilir, k5 = {f:g}.",
                 (f"IN = 3·h3·IB = 3·{h3_pct / 100:g}·{ib_a:g} = {_num(in_a, 1)} A; "
                  f"tasarım akımı = IN/k5 = {_num(design, 1)} A.")]
    lines.append(f"Nötr akımı ≈ {_num(in_a, 1)} A" + (" (faz akımından büyük: nötr kesiti azaltılamaz)."
                                                      if in_a > ib_a else "."))
    return NeutralResult(band["basis"], f, in_a, design, lines)


# ----------------------------------------------------------------- ekonomik kesit
@dataclass
class EconomicRow:
    section: float
    cable_cost: float
    loss_kwh_per_year: float
    loss_cost_pv: float
    total: float


@dataclass
class EconomicResult:
    rows: list[EconomicRow]
    best: EconomicRow | None
    pv_factor: float
    lines: list[str]

    def text_tr(self) -> str:
        return "\n".join(self.lines)


def economic_section(*, ib_a: float, length_m: float, loaded_conductors: int, prices_per_m: dict[float, float],
                     hours_per_year: float, energy_price: float, years: int, discount_pct: float,
                     material: str, insulation: str, min_section: float = 0.0, conductor_class: int = 2,
                     tables: LineTables | None = None) -> EconomicResult:
    """Kullanıcının girdiği kesit fiyatlarıyla en düşük toplam maliyetli kesit (basitleştirilmiş)."""
    tables = tables or load_tables()
    i = discount_pct / 100.0
    pv = years if i == 0 else (1.0 - (1.0 + i) ** -years) / i
    theta = tables.max_conductor_temp(insulation)
    rows: list[EconomicRow] = []
    lines = [f"Bugünkü değer çarpanı = {_num(pv, 3)} ({years} yıl, iskonto %{discount_pct:g}).",
             f"Kayıp hesabında direnç {theta:g} °C'de alındı (ihtiyatlı; gerçek kayıp daha düşük olabilir)."]
    for s, price in sorted(prices_per_m.items()):
        if s < min_section - 1e-9:
            continue
        r = resistance_at(tables, material, s, theta, conductor_class)
        if r is None:
            lines.append(f"{s:g} mm²: direnç tabloda yok, atlandı.")
            continue
        p_w = loaded_conductors * ib_a ** 2 * r * length_m / 1000.0
        e = p_w * hours_per_year / 1000.0
        lc = e * energy_price * pv
        cc = price * length_m
        rows.append(EconomicRow(s, cc, e, lc, cc + lc))
    best = min(rows, key=lambda r: r.total) if rows else None
    if best:
        lines.append(f"En düşük toplam maliyet: {best.section:g} mm² (toplam {_money(best.total)}).")
        if min_section and best.section > min_section:
            lines.append(f"Teknik en küçük kesit {min_section:g} mm²; daha büyük kesit, düşük kayıp sayesinde toplamda daha ucuz.")
    else:
        lines.append("Fiyat girilen ve teknik koşulu sağlayan kesit yok (VERİ YOK).")
    lines.append("Not: IEC 60287-3-2'nin tam ekonomik kesit formülü uygulanmadı; fiyatlar kullanıcı girdisidir.")
    return EconomicResult(rows, best, pv, lines)


# ----------------------------------------------------------------- kabul testi
def ir_limit(nominal_v: float, selv: bool = False) -> dict:
    rows = load_earth_fault()["insulation_resistance"]["rows"]
    if selv:
        return rows[0]
    return rows[1] if nominal_v <= 500 else rows[2]


@dataclass
class AcceptanceRecord:
    circuit: str
    nominal_v: float = 230.0
    selv: bool = False
    ir_mohm: float | None = None
    ir_test_v: float | None = None
    continuity_ohm: float | None = None
    zs_measured_ohm: float | None = None
    zs_max_ohm: float | None = None
    rcd_idn_ma: float | None = None
    rcd_t1_ms: float | None = None
    rcd_t5_ms: float | None = None
    tester: str = ""
    notes: str = ""
    created: str = ""
    result: str = ""
    details: list[str] = field(default_factory=list)

    def evaluate(self) -> str:
        """Her ölçümü sınırla karşılaştırır; girilmeyen ölçüm KONTROL EDİLMEDİ sayılır."""
        d = load_earth_fault()
        det: list[str] = []
        fails = 0
        checked = 0
        lim = ir_limit(self.nominal_v, self.selv)
        if self.ir_mohm is not None:
            checked += 1
            ok = self.ir_mohm >= lim["min_mohm"]
            if self.ir_test_v is not None and self.ir_test_v < lim["test_v"]:
                ok = False
                det.append(f"Yalıtım testi {self.ir_test_v:g} V ile yapılmış; en az {lim['test_v']} V DC gerekli.")
            fails += 0 if ok else 1
            det.append(f"Yalıtım direnci {self.ir_mohm:g} MΩ (sınır ≥ {lim['min_mohm']:g} MΩ, "
                       f"{lim['test_v']} V DC): {'GEÇ' if ok else 'KAL'}")
        else:
            det.append("Yalıtım direnci: KONTROL EDİLMEDİ")
        if self.continuity_ohm is not None:
            det.append(f"PE süreklilik {self.continuity_ohm:g} Ω (kayıt; Zs ile birlikte değerlendirilir)")
        if self.zs_measured_ohm is not None and self.zs_max_ohm is not None:
            checked += 1
            ok = self.zs_measured_ohm <= self.zs_max_ohm
            fails += 0 if ok else 1
            det.append(f"Zs ölçülen {self.zs_measured_ohm:g} Ω ≤ {self.zs_max_ohm:.3g} Ω: {'GEÇ' if ok else 'KAL'}")
        elif self.zs_measured_ohm is not None:
            det.append(f"Zs ölçülen {self.zs_measured_ohm:g} Ω (sınır girilmedi, karşılaştırılmadı)")
        rt = d["rcd_trip_ms"]
        for label, val, mx in (("1×IΔn", self.rcd_t1_ms, rt["x1"]), ("5×IΔn", self.rcd_t5_ms, rt["x5"])):
            if val is None:
                continue
            checked += 1
            ok = val <= mx
            fails += 0 if ok else 1
            det.append(f"RCD {label} açma {val:g} ms (sınır ≤ {mx} ms): {'GEÇ' if ok else 'KAL'}")
        if checked == 0:
            self.result = CheckStatus.NOT_CHECKED.value
        else:
            self.result = CheckStatus.FAIL.value if fails else CheckStatus.PASS.value
        self.details = det
        return self.result


class AcceptanceStore:
    """IEC 60364-6 kabul testi kayıtları için küçük SQLite deposu."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS acceptance_test (id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, "
            "circuit TEXT NOT NULL, nominal_v REAL, selv INTEGER, ir_mohm REAL, ir_test_v REAL, continuity_ohm REAL, "
            "zs_measured_ohm REAL, zs_max_ohm REAL, rcd_idn_ma REAL, rcd_t1_ms REAL, rcd_t5_ms REAL, "
            "tester TEXT, notes TEXT, result TEXT, details TEXT)")
        self.conn.commit()

    def add(self, rec: AcceptanceRecord) -> int:
        if not rec.circuit.strip():
            raise ValueError("Devre adı boş olamaz.")
        rec.evaluate()
        rec.created = rec.created or datetime.now().astimezone().isoformat(timespec="seconds")
        d = asdict(rec)
        d["selv"] = int(rec.selv)
        d["details"] = json.dumps(rec.details, ensure_ascii=False)
        cols = [k for k in d]
        cur = self.conn.execute(
            f"INSERT INTO acceptance_test ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [d[k] for k in cols])
        self.conn.commit()
        return int(cur.lastrowid)

    def all(self) -> list[dict]:
        cur = self.conn.execute("SELECT * FROM acceptance_test ORDER BY id DESC")
        names = [c[0] for c in cur.description]
        out = []
        for row in cur.fetchall():
            r = dict(zip(names, row))
            r["details"] = json.loads(r["details"] or "[]")
            out.append(r)
        return out

    def close(self) -> None:
        self.conn.close()


def nan_to_none(v: float | None) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v
