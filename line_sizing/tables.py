"""Kaynaklı standart tablolarının yüklenmesi ve aranması.

Kurallar (kullanıcı kuralı, 27.11.2026 ile aynı ilke):
* Değerler yalnız ``data/*.json`` dosyalarından gelir; her dosyada kaynak meta verisi vardır.
* Tablo aralığı dışına çıkılmaz (dış değerleme yok) → ``None`` (VERİ YOK).
* Tablo noktaları arasında doğrusal ara değer bulunmaz: her zaman daha kötü (ihtiyatlı) komşu değer
  kullanılır. Hangi değerin kullanıldığı ``Lookup.note`` ile kullanıcıya gösterilir.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

MATERIALS = ("CU", "AL")
MATERIAL_TR = {"CU": "Bakır", "AL": "Alüminyum"}
INSULATIONS = ("PVC", "XLPE")            # genel (tipsiz) hesapta seçilebilenler
TYPE_INSULATIONS = ("PVC90", "RUBBER60", "PV120")   # yalnız kablo tipi üzerinden gelir
INSULATION_TR = {"PVC": "PVC (70 °C)", "XLPE": "XLPE / EPR (90 °C)", "PVC90": "Isıya dayanıklı PVC (90 °C)",
                 "RUBBER60": "Kauçuk (60 °C)", "PV120": "Çapraz bağlı halojensiz, solar (120 °C)"}
AIR_METHODS = ("A1", "A2", "B1", "B2", "C", "E", "F")
METHOD_D = "D"
METHODS = AIR_METHODS + (METHOD_D,)
METHOD_TR = {
    "A1": "A1 — Isı yalıtımlı duvarda boru içinde tek damarlı iletkenler",
    "A2": "A2 — Isı yalıtımlı duvarda boru içinde çok damarlı kablo",
    "B1": "B1 — Duvar üstünde boru/kanal içinde tek damarlı iletkenler",
    "B2": "B2 — Duvar üstünde boru/kanal içinde çok damarlı kablo",
    "C": "C — Duvara/tavana doğrudan tutturulmuş veya deliksiz tavada kablo",
    "E": "E — Serbest havada (delikli tava, merdiven) çok damarlı kablo",
    "F": "F — Serbest havada birbirine değen tek damarlı kablolar",
    "D": "D1/D2 — Toprağa gömülü (kanal içinde veya doğrudan)",
    "CORD": "Esnek kordon, serbest (kaynak tabloda yöntem belirtilmemiş)",
    "PV_FREE_AIR": "Solar: tek kablo serbest havada",
    "PV_SURFACE": "Solar: tek kablo yüzey üzerinde",
    "PV_TOUCHING": "Solar: iki yüklü kablo yan yana, yüzey üzerinde",
}
# kablo tipine göre akım tablosu dosyaları (anahtar = cable_types.json 'ampacity_model')
TAB_MODELS = {"H07V_70": "amp_h07v", "H07V2_90": "amp_h07v2", "RUBBER60": "amp_rubber60", "CORD60": "amp_cord60",
              "PV": "amp_pv"}

FILES = {
    "ampacity_air": "ampacity_c521.json",
    "ampacity_d": "ampacity_d.json",
    "k1": "k1_air.json",
    "k2": "k2_ground.json",
    "k3": "k3_soil.json",
    "k4_air": "k4_group_air.json",
    "k4_ground": "k4_group_ground.json",
    "k5": "k5_harmonic.json",
    "insulation": "insulation_temp.json",
    "resistance": "resistance_iec60228.json",
    "vdrop": "voltage_drop.json",
    "vdrop_limits": "vdrop_limits.json",
    "k_sc": "k_short_circuit.json",
    "protection": "protection.json",
    "cable_types": "cable_types.json",
    "amp_h07v": "amp_h07v_70.json",
    "amp_h07v2": "amp_h07v2_90.json",
    "amp_rubber60": "amp_rubber60.json",
    "amp_cord60": "amp_cord60.json",
    "amp_pv": "amp_pv_en50618.json",
    "resistance_extra": "resistance_extra.json",
    "reactance": "reactance_ct158.json",
    "vdrop_limits_tr": "vdrop_limits_tr.json",
}


class TableError(RuntimeError):
    """Tablo dosyası eksik ya da kaynak meta verisi yok."""


@dataclass(frozen=True)
class Lookup:
    """Tablo araması sonucu: değer (None = VERİ YOK) ve kullanıcıya gösterilecek açıklama."""

    value: float | None
    note: str = ""
    table_id: str = ""

    @property
    def ok(self) -> bool:
        return self.value is not None


def _skey(section: float) -> str:
    return f"{float(section):g}"


def _conservative_key(keys: list[float], x: float, *, higher_is_worse: bool) -> float | None:
    """x tabloda yoksa daha kötü komşu anahtar. higher_is_worse=True: bir üst anahtar."""
    ks = sorted(keys)
    if x in ks:
        return x
    if higher_is_worse:
        ups = [k for k in ks if k >= x]
        if ups:
            return ups[0]
        return None
    downs = [k for k in ks if k <= x]
    return downs[-1] if downs else None


@dataclass
class LineTables:
    raw: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ meta
    def meta(self, name: str) -> dict:
        t = self.raw[name]
        return {k: t.get(k) for k in ("table_id", "title_tr", "standard_ref", "source_name", "source_url",
                                       "source_revision", "accessed", "status", "verification", "notes")}

    def all_meta(self) -> list[dict]:
        return [dict(self.meta(n), key=n, file=FILES[n]) for n in FILES]

    # ------------------------------------------------------------- sıcaklık
    def max_conductor_temp(self, insulation: str, model: str | None = None) -> float:
        if insulation in self.raw["insulation"]["max_temp_c"]:
            return float(self.raw["insulation"]["max_temp_c"][insulation])
        if model in TAB_MODELS:
            return float(self.raw[TAB_MODELS[model]]["max_conductor_temp_c"])
        raise KeyError(f"{insulation} için en yüksek iletken sıcaklığı yok")

    # ------------------------------------------------------------ direnç
    def alpha20(self, material: str) -> float:
        return float(self.raw["resistance"]["alpha20"][material])

    def resistance20(self, material: str, section: float, conductor_class: int = 2, tinned: bool = False) -> Lookup:
        t = self.raw["resistance"]
        if material == "CU" and conductor_class == 5 and tinned:
            x = self.raw["resistance_extra"]
            v = x["copper_class5_tinned"].get(_skey(section))
            tid = x["table_id"]
            if v is None:
                return Lookup(None, f"{tid}: kalaylı sınıf 5 {section:g} mm² için direnç yok", tid)
            return Lookup(float(v), f"R20 = {v:g} Ω/km (EN 60228 sınıf 5, kalaylı; {tid})", tid)
        if material == "AL":
            col = "aluminium_class2"
        elif conductor_class == 5:
            col = "copper_class5"
        else:
            col = "copper_class2"
        v = t[col].get(_skey(section))
        if v is None and col == "copper_class5":
            x = self.raw["resistance_extra"]
            v = x["copper_class5_bare"].get(_skey(section))
            if v is not None:
                return Lookup(float(v), f"R20 = {v:g} Ω/km (EN 60228 sınıf 5; {x['table_id']})", x["table_id"])
        if v is None:
            return Lookup(None, f"IEC 60228 tablosunda {MATERIAL_TR[material]} {section:g} mm² "
                                f"(sınıf {conductor_class}) için direnç yok", "IEC60228")
        return Lookup(float(v), f"R20 = {v:g} Ω/km (IEC 60228, sınıf {conductor_class})", "IEC60228")

    # ------------------------------------------------------- akım kapasitesi
    def sections(self, material: str, method: str) -> list[float]:
        t = self.raw["ampacity_d" if method == METHOD_D else "ampacity_air"]
        col = "copper" if material == "CU" else "aluminium"
        return sorted(float(s) for s in t[col])

    def ampacity(self, material: str, insulation: str, loaded: int, method: str, section: float) -> Lookup:
        key = f"{insulation}{loaded}"
        col = "copper" if material == "CU" else "aluminium"
        if method == METHOD_D:
            t = self.raw["ampacity_d"]
            row = t[col].get(_skey(section))
            v = None if row is None else row.get(key)
            tid = t["table_id"]
        else:
            t = self.raw["ampacity_air"]
            row = t[col].get(_skey(section))
            idx = t["column_index"][method][key]
            v = None if row is None else row[idx - 2]
            tid = t["table_id"]
        if v is None:
            return Lookup(None, f"{tid}: {method}, {insulation}, {loaded} yüklü iletken, {section:g} mm² için değer yok", tid)
        return Lookup(float(v), f"{tid}: {method}, {insulation}, {loaded} yüklü iletken → {v:g} A", tid)

    # --------------------------------------------------- düzeltme katsayıları
    def _temp_factor(self, name: str, insulation: str, temp_c: float) -> Lookup:
        t = self.raw[name]
        fac = {float(k): float(v) for k, v in t["factors"][insulation].items()}
        tid = t["table_id"]
        keys = sorted(fac)
        if temp_c < keys[0]:
            return Lookup(fac[keys[0]], f"{tid}: {temp_c:g} °C tablo altında, {keys[0]:g} °C değeri ({fac[keys[0]]:g}) "
                                         "kullanıldı (ihtiyatlı)", tid)
        k = _conservative_key(keys, temp_c, higher_is_worse=True)
        if k is None:
            return Lookup(None, f"{tid}: {insulation} için {temp_c:g} °C tabloda yok (en çok {keys[-1]:g} °C)", tid)
        extra = "" if k == temp_c else f" ({temp_c:g} °C tabloda yok, bir üst satır kullanıldı)"
        return Lookup(fac[k], f"{tid}: {k:g} °C → {fac[k]:g}{extra}", tid)

    def k1_air(self, insulation: str, ambient_c: float) -> Lookup:
        return self._temp_factor("k1", insulation, ambient_c)

    def k2_ground(self, insulation: str, ground_c: float) -> Lookup:
        return self._temp_factor("k2", insulation, ground_c)

    def k3_soil(self, resistivity: float, in_duct: bool) -> Lookup:
        t = self.raw["k3"]
        xs = [float(x) for x in t["resistivity"]]
        vals = t["duct" if in_duct else "direct"]
        tid = t["table_id"]
        if resistivity < xs[0]:
            return Lookup(float(vals[0]), f"{tid}: {resistivity:g} K·m/W tablo altında, {xs[0]:g} değeri kullanıldı", tid)
        k = _conservative_key(xs, resistivity, higher_is_worse=True)
        if k is None:
            return Lookup(None, f"{tid}: {resistivity:g} K·m/W tabloda yok (en çok {xs[-1]:g})", tid)
        v = float(vals[xs.index(k)])
        where = "kanal içinde" if in_duct else "doğrudan gömülü"
        return Lookup(v, f"{tid}: {where}, {k:g} K·m/W → {v:g}", tid)

    def air_arrangements(self, method: str) -> dict[str, str]:
        arr = self.raw["k4_air"]["arrangements"]
        return {k: a["label_tr"] for k, a in arr.items() if method in a["methods"]}

    def k4_air(self, arrangement: str, circuits: int, method: str) -> Lookup:
        t = self.raw["k4_air"]
        tid = t["table_id"]
        a = t["arrangements"].get(arrangement)
        if a is None or method not in a["methods"]:
            return Lookup(None, f"{tid}: '{arrangement}' dizilimi {method} yöntemi için tabloda yok", tid)
        counts = [int(c) for c in t["counts"]]
        if circuits <= 1:
            v = float(a["factors"][0])
            return Lookup(v, f"{tid}: 1 devre → {v:g}", tid)
        c = _conservative_key(counts, circuits, higher_is_worse=True)
        if c is None:
            return Lookup(None, f"{tid}: {circuits} devre tabloda yok (en çok {counts[-1]})", tid)
        v = float(a["factors"][counts.index(c)])
        extra = "" if c == circuits else f" ({circuits} tabloda yok, {c} devre sütunu kullanıldı)"
        return Lookup(v, f"{tid}: {c} devre → {v:g}{extra}", tid)

    def k4_ground(self, clearance: str, circuits: int) -> Lookup:
        t = self.raw["k4_ground"]
        tid = t["table_id"]
        if clearance not in t["clearances"]:
            return Lookup(None, f"{tid}: '{clearance}' açıklığı tabloda yok", tid)
        counts = [int(c) for c in t["counts"]]
        c = _conservative_key(counts, max(1, circuits), higher_is_worse=True)
        if c is None:
            return Lookup(None, f"{tid}: {circuits} devre tabloda yok (en çok {counts[-1]})", tid)
        v = t["factors"][counts.index(c)][t["clearances"].index(clearance)]
        if v is None:
            return Lookup(None, f"{tid}: {c} devre / {clearance} için değer kullanılmıyor (kaynakta tutarsız)", tid)
        extra = "" if c == circuits else f" ({circuits} tabloda yok, {c} devre satırı kullanıldı)"
        return Lookup(float(v), f"{tid}: {c} devre → {float(v):g}{extra}", tid)

    def k5_harmonic(self, h3_pct: float) -> Lookup:
        t = self.raw["k5"]
        tid = t["table_id"]
        for b in t["bands"]:
            if h3_pct <= float(b["max_pct"]):
                return Lookup(float(b["factor"]), f"{tid}: 3. harmonik %{h3_pct:g} → {float(b['factor']):g}", tid)
        return Lookup(None, f"{tid}: 3. harmonik %{h3_pct:g} > %33: kesit nötr akımına göre seçilmeli; "
                            "bunun için 8. Topraklama ve Kabul sekmesini kullanın", tid)

    # ------------------------------------------------------- gerilim düşümü
    def default_reactance(self) -> float:
        return float(self.raw["vdrop"]["default_reactance_ohm_per_km"])

    def vdrop_presets(self) -> dict[str, tuple[str, float]]:
        t = self.raw["vdrop_limits"]
        return {k: (t["labels_tr"][k], float(v)) for k, v in t["limits_pct"].items()}

    def reactance_layouts(self) -> dict[str, tuple[str, float]]:
        return {k: (v["label_tr"], float(v["x"])) for k, v in self.raw["reactance"]["layouts"].items()}

    def typical_reactance(self, layout: str) -> Lookup:
        t = self.raw["reactance"]
        lay = t["layouts"].get(layout)
        if lay is None:
            return Lookup(None, f"{t['table_id']}: '{layout}' dizilimi tabloda yok", t["table_id"])
        return Lookup(float(lay["x"]), f"X = {lay['x']:g} Ω/km, tipik ortalama ({lay['label_tr']}; {t['table_id']})",
                      t["table_id"])

    def vdrop_presets_tr(self) -> dict[str, tuple[str, float]]:
        t = self.raw["vdrop_limits_tr"]
        return {k: (t["labels_tr"][k], float(v)) for k, v in t["limits_pct"].items()}

    # ------------------------------------------ kablo tipine özel akım tabloları
    def tab(self, model: str) -> dict:
        return self.raw[TAB_MODELS[model]]

    def tab_methods(self, model: str) -> list[str]:
        return list(self.tab(model)["methods"])

    def tab_column(self, model: str, loaded: int, cores: int | None, method: str) -> str | None:
        t = self.tab(model)
        cols = t["methods"].get(method, {})
        if t.get("column_by_cores") and method == "E":
            if not cores:
                return None
            key = f"{cores}C-{loaded}"
            return key if key in cols else None
        key = str(loaded)
        return key if key in cols else None

    def tab_sections(self, model: str, method: str) -> list[float]:
        cols = self.tab(model)["methods"].get(method, {})
        return sorted({float(s) for c in cols.values() for s in c})

    def tab_ampacity(self, model: str, method: str, loaded: int, cores: int | None, section: float) -> Lookup:
        t = self.tab(model)
        tid = t["table_id"]
        if method not in t["methods"]:
            return Lookup(None, f"{tid}: {method} yöntemi bu tabloda yok", tid)
        col = self.tab_column(model, loaded, cores, method)
        if col is None:
            need = " (çok damarlı kablonun damar sayısını girin)" if t.get("column_by_cores") and method == "E" else ""
            return Lookup(None, f"{tid}: {method}, {loaded} yüklü iletken, damar {cores or '?'} için sütun yok{need}", tid)
        v = t["methods"][method][col].get(_skey(section))
        if v is None:
            return Lookup(None, f"{tid}: {method}/{col}, {section:g} mm² için değer yok", tid)
        return Lookup(float(v), f"{tid}: {method}, sütun {col} → {v:g} A", tid)

    def tab_temp_factor(self, model: str, ambient_c: float) -> Lookup:
        t = self.tab(model)
        tid = t["table_id"]
        fac = {float(k): float(v) for k, v in t["temp_factors"].items()}
        keys = sorted(fac)
        if ambient_c < keys[0]:
            return Lookup(fac[keys[0]], f"{tid}: {ambient_c:g} °C tablo altında, {keys[0]:g} °C değeri "
                                         f"({fac[keys[0]]:g}) kullanıldı (ihtiyatlı)", tid)
        k = _conservative_key(keys, ambient_c, higher_is_worse=True)
        if k is None:
            return Lookup(None, f"{tid}: {ambient_c:g} °C için ortam düzeltmesi tabloda yok (en çok {keys[-1]:g} °C)", tid)
        extra = "" if k == ambient_c else f" ({ambient_c:g} °C tabloda yok, bir üst satır kullanıldı)"
        return Lookup(fac[k], f"{tid}: ortam {k:g} °C → {fac[k]:g}{extra}", tid)

    def tab_group_method(self, model: str, method: str) -> str | None:
        return self.tab(model).get("group_methods", {}).get(method)

    def tab_reference_ambient(self, model: str) -> float:
        return float(self.tab(model)["reference_ambient_c"])

    # ------------------------------------------------------------ kısa devre
    def k_short_circuit(self, material: str, insulation: str, section: float, k_key: str | None = "AUTO") -> Lookup:
        t = self.raw["k_sc"]
        if k_key == "AUTO":
            k_key = insulation if insulation in ("XLPE", "PVC", "RUBBER60") else None
        if k_key is None:
            return Lookup(None, f"{t['table_id']}: {INSULATION_TR.get(insulation, insulation)} için k değeri kaynakta yok",
                          t["table_id"])
        if k_key == "XLPE":
            key = "XLPE"
        elif k_key == "RUBBER60":
            key = "RUBBER60"
        else:
            key = "PVC_LE300" if section <= 300 else "PVC_GT300"
        v = t["k"][material].get(key)
        if v is None:
            return Lookup(None, f"{t['table_id']}: {MATERIAL_TR[material]} {key} için k yok", t["table_id"])
        v = float(v)
        return Lookup(v, f"{t['table_id']}: {MATERIAL_TR[material]}, {key} → k = {v:g}", t["table_id"])

    def sc_max_time(self) -> float:
        return float(self.raw["k_sc"]["max_time_s"])

    @property
    def protection(self) -> dict:
        return self.raw["protection"]


def _check_meta(name: str, data: dict) -> None:
    for k in ("table_id", "source_url", "accessed", "status"):
        if not data.get(k):
            raise TableError(f"{FILES[name]}: kaynak meta verisi eksik ({k}); kaynaksız tablo kullanılmaz")


@lru_cache(maxsize=4)
def _load(data_dir: str) -> LineTables:
    raw = {}
    for name, fn in FILES.items():
        p = Path(data_dir) / fn
        if not p.is_file():
            raise TableError(f"Hat hesabı tablosu bulunamadı: {p}")
        d = json.loads(p.read_text(encoding="utf-8"))
        _check_meta(name, d)
        raw[name] = d
    return LineTables(raw)


def load_tables(data_dir: str | Path | None = None) -> LineTables:
    return _load(str(Path(data_dir) if data_dir else DATA_DIR))
