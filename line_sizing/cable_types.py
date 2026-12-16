"""Kablo tipi kataloğu (NYY, N2XH, NYM, H07RN-F, H1Z2Z2-K …) ve uygunluk kontrolü.

Kablo tipi seçildiğinde malzeme, yalıtım, izinli iletken sınıfları, akım tablosu, kısa devre k değeri ve
izinli döşeme yöntemleri tipten gelir; kullanıcı bunları ayrı ayrı değiştiremez. Veriler
``data/cable_types.json`` içindedir (kaynaklarıyla). Qt içe aktarmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from line_sizing.tables import METHOD_TR, LineTables, load_tables

AC = "AC"
DC = "DC"


@dataclass(frozen=True)
class CableType:
    id: str
    codes: tuple[str, ...]
    name_tr: str
    family: str
    material: str
    insulation: str
    conductor_class: int
    conductor_classes: tuple[int, ...]
    tinned: bool
    ampacity_model: str | None          # "IEC", TAB_MODELS anahtarı veya None (tablo yok)
    methods: tuple[str, ...]
    forbidden_methods: dict = field(default_factory=dict, hash=False, compare=False)
    ac_dc: str = AC
    rated_voltage: str = ""
    uo_v: float | None = None
    u_v: float | None = None
    u_dc_v: float | None = None
    k_sc: str | None = None
    default_layout: str = "MULTI"
    notes: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        alt = [c for c in self.codes[1:] if c != self.codes[0]]
        return f"{self.codes[0]}" + (f" ({', '.join(alt)})" if alt else "") + f" — {self.name_tr}"

    def allowed_methods(self) -> list[str]:
        return [m for m in self.methods if m not in self.forbidden_methods]

    @property
    def is_dc(self) -> bool:
        return self.ac_dc == DC


def _from_dict(d: dict) -> CableType:
    return CableType(
        id=d["id"], codes=tuple(d["codes"]), name_tr=d["name_tr"], family=d["family"], material=d["material"],
        insulation=d["insulation"], conductor_class=int(d["conductor_class"]),
        conductor_classes=tuple(int(c) for c in d.get("conductor_classes", [d["conductor_class"]])),
        tinned=bool(d.get("tinned", False)), ampacity_model=d.get("ampacity_model"), methods=tuple(d["methods"]),
        forbidden_methods=dict(d.get("forbidden_methods", {})), ac_dc=d.get("ac_dc", AC),
        rated_voltage=d.get("rated_voltage", ""), uo_v=d.get("uo_v"), u_v=d.get("u_v"), u_dc_v=d.get("u_dc_v"),
        k_sc=d.get("k_sc"), default_layout=d.get("default_layout", "MULTI"), notes=tuple(d.get("notes", [])),
        sources=tuple(d.get("sources", [])))


def cable_types(tables: LineTables | None = None) -> dict[str, CableType]:
    tables = tables or load_tables()
    return {d["id"]: _from_dict(d) for d in tables.raw["cable_types"]["types"]}


def find_type(code_or_id: str, tables: LineTables | None = None) -> CableType | None:
    """Kimlik veya herhangi bir kodla (NYY, YVV, H07V-K …) tip bulur; büyük/küçük harf ve boşluk duyarsız."""
    norm = code_or_id.strip().upper().replace(" ", "")
    for t in cable_types(tables).values():
        if t.id.upper() == norm or any(c.upper().replace(" ", "") == norm for c in t.codes):
            return t
    return None


def suitability_errors(ct: CableType, *, method: str, system: str, voltage_v: float,
                       conductor_class: int) -> list[str]:
    """Bu tip bu kullanıma uygun mu? Boş liste = uygun. Her madde engelleyicidir (sonuç üretilmez)."""
    errs: list[str] = []
    if ct.ampacity_model is None:
        errs.append(f"{ct.codes[0]} için kaynaklı akım tablosu yok; üretici veri sayfası içe aktarılmadan sonuç verilmez.")
    if method in ct.forbidden_methods:
        f = ct.forbidden_methods[method]
        src = f" (kaynak: {f['source']})" if f.get("source") else ""
        errs.append(f"{ct.codes[0]} {METHOD_TR.get(method, method)} için uygun değil: {f['reason_tr']}{src}")
    elif ct.ampacity_model is not None and method not in ct.methods:
        ok = ", ".join(ct.allowed_methods()) or "yok"
        errs.append(f"{ct.codes[0]} için {method} döşeme yönteminde kaynaklı değer yok (uygun yöntemler: {ok}).")
    is_dc = system == DC
    if is_dc and not ct.is_dc:
        errs.append(f"{ct.codes[0]} AC kablosu olarak seçildi; DC hesap için bu tipin DC değerleri katalogda yok.")
    if ct.is_dc and not is_dc:
        errs.append(f"{ct.codes[0]} yalnız DC (güneş paneli) devreleri için tanımlı.")
    if conductor_class not in ct.conductor_classes:
        errs.append(f"{ct.codes[0]} için iletken sınıfı {conductor_class} tanımlı değil "
                    f"({', '.join(map(str, ct.conductor_classes))}).")
    if is_dc:
        if ct.u_dc_v is not None and voltage_v > ct.u_dc_v:
            errs.append(f"DC gerilim {voltage_v:g} V, kablonun DC anma geriliminden ({ct.u_dc_v:g} V) büyük.")
    elif system == "1F":
        if ct.uo_v is not None and voltage_v > ct.uo_v:
            errs.append(f"Faz-nötr gerilim {voltage_v:g} V, kablonun Uo değerinden ({ct.uo_v:g} V) büyük.")
    elif ct.u_v is not None and voltage_v > ct.u_v:
        errs.append(f"Fazlar arası gerilim {voltage_v:g} V, kablonun U değerinden ({ct.u_v:g} V) büyük.")
    return errs
