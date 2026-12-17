"""Ölçülen dış çaptan tesisat kararları: rakor (EN 62444 metrik), bükülme yarıçapı, boru/kanal doluluğu."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


@cache
def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- rakor

@dataclass(frozen=True)
class GlandChoice:
    size: str
    clamp_min_mm: float
    clamp_max_mm: float
    hole_mm: float
    pg: str | None
    margin_mm: float            # çapın sıkma aralığı sınırına en yakın uzaklığı
    at_edge: bool               # aralık sınırına 0,5 mm'den yakın

    def text_tr(self) -> str:
        t = (f"{self.size}×1,5 (sıkma {self.clamp_min_mm:g}–{self.clamp_max_mm:g} mm, pano deliği "
             f"{self.hole_mm:g} mm)").replace(".", ",")
        return t + (" — aralık sınırında" if self.at_edge else "")


@dataclass(frozen=True)
class GlandResult:
    diameter_mm: float
    choices: tuple[GlandChoice, ...]
    best: GlandChoice | None
    warnings: tuple[str, ...]
    source: str


EDGE_MM = 0.5


def select_gland(d_mm: float, u_mm: float | None = None) -> GlandResult:
    """Dış çapı tipik sıkma aralığına giren metrik rakorlar. En iyi seçim: çapı aralığın ortasına en yakın olan."""
    if d_mm is None or not math.isfinite(d_mm) or d_mm <= 0:
        raise ValueError("Dış çap pozitif olmalı")
    tab = load("glands_metric.json")
    lo_d = d_mm - (u_mm or 0.0)
    hi_d = d_mm + (u_mm or 0.0)
    out = []
    for g in tab["glands"]:
        if g["clamp_min_mm"] <= d_mm <= g["clamp_max_mm"]:
            margin = min(d_mm - g["clamp_min_mm"], g["clamp_max_mm"] - d_mm)
            edge = margin < EDGE_MM or lo_d < g["clamp_min_mm"] or hi_d > g["clamp_max_mm"]
            out.append(GlandChoice(g["size"], g["clamp_min_mm"], g["clamp_max_mm"], g["hole_mm"], g.get("pg"),
                                   margin, edge))
    warnings = []
    best = None
    if out:
        best = max(out, key=lambda c: (not c.at_edge, c.margin_mm / (c.clamp_max_mm - c.clamp_min_mm)))
        if best.at_edge:
            warnings.append("Çap seçilen rakorun sıkma aralığının sınırında: ürün föyündeki aralığı kontrol edin "
                            "veya bir üst/alt boyutu deneyin.")
        if best.pg:
            warnings.append(f"Saha uyarısı: {best.pg} deliği de yaklaşık aynı çaptadır ama PG ile metrik diş farklıdır; "
                            "eski PG dişli delikte metrik rakor dişi tutmaz (geçme delik + kilit somunu kullanın).")
    else:
        warnings.append("Bu çap tablodaki metrik rakorların (M12–M63) tipik sıkma aralıklarına girmiyor.")
    warnings.append("Sıkma aralıkları tipik değerdir; rakor üreticisinin föyü geçerlidir.")
    return GlandResult(d_mm, tuple(out), best, tuple(warnings), tab["source_name"])


# --------------------------------------------------------------------------- bükülme yarıçapı

@dataclass(frozen=True)
class BendingResult:
    diameter_mm: float
    factor: float | None
    radius_mm: float | None
    rule_id: str | None
    source: str
    note: str


def bending_radius(d_mm: float, family: str | None, cores: int | None,
                   user_factor: float | None = None) -> BendingResult:
    """En küçük kurulum bükülme yarıçapı R = n·D. Önce kullanıcının föyden girdiği n, sonra aileye özel üretici
    kuralı, sonra AG güç kabloları için genel kural. Hiçbiri uymuyorsa VERİ YOK (esnek kablolar dahil)."""
    if d_mm is None or d_mm <= 0:
        raise ValueError("Dış çap pozitif olmalı")
    if user_factor is not None:
        if user_factor <= 0:
            raise ValueError("Bükülme katsayısı pozitif olmalı")
        return BendingResult(d_mm, user_factor, user_factor * d_mm, "KULLANICI", "Kullanıcının girdiği föy değeri",
                             f"R = {user_factor:g} × {d_mm:.1f} mm")
    tab = load("bending_radius.json")
    single = cores == 1 if cores is not None else None
    fam = (family or "").strip()
    lv = fam in tab["lv_power_families"]

    def ok_cores(rule) -> bool:
        if rule["cores"] == "ANY":
            return True
        if single is None:
            return False
        return (rule["cores"] == "SINGLE") == single

    cands = [r for r in tab["rules"] if fam and fam in r["families"] and ok_cores(r)]
    if not cands and lv:
        cands = [r for r in tab["rules"] if "*LV_POWER" in r["families"] and ok_cores(r)]
    if not cands:
        why = ("damar sayısı bilinmiyor" if lv and single is None else
               "bu aile için kaynaklı kural yok (esnek ve özel kablolarda üretici föyüne bakın)")
        return BendingResult(d_mm, None, None, None, "", f"VERİ YOK: {why}")
    r = cands[0]
    return BendingResult(d_mm, float(r["factor"]), r["factor"] * d_mm, r["id"], r["source"],
                         f"R = {r['factor']:g} × {d_mm:.1f} mm".replace(".", ","))


# --------------------------------------------------------------------------- boru / kanal doluluğu

@dataclass(frozen=True)
class FillResult:
    cable_area_mm2: float
    container_area_mm2: float
    fill_pct: float
    limit_pct: float
    ok: bool
    rule: str
    source: str
    warnings: tuple[str, ...] = field(default_factory=tuple)
    bends_ok: bool | None = None


def circle_area(d_mm: float) -> float:
    return math.pi * d_mm ** 2 / 4.0


def conduit_fill(cable_diameters_mm: list[float], rule_id: str, *, conduit_inner_d_mm: float | None = None,
                 trunking_w_mm: float | None = None, trunking_h_mm: float | None = None,
                 bends_deg: float | None = None) -> FillResult:
    """Kabloların toplam kesit alanı / boru (iç çap) veya kanal (iç en × yükseklik) alanı."""
    if not cable_diameters_mm or any(d <= 0 for d in cable_diameters_mm):
        raise ValueError("En az bir kablo ve pozitif çaplar gerekli")
    rules = {r["id"]: r for r in load("fill_rules.json")["rules"]}
    rule = rules.get(rule_id)
    if rule is None:
        raise ValueError(f"Bilinmeyen doluluk kuralı: {rule_id}")
    if rule["kind"] == "BORU":
        if not conduit_inner_d_mm or conduit_inner_d_mm <= 0:
            raise ValueError("Boru iç çapı girilmeli")
        area = circle_area(conduit_inner_d_mm)
    else:
        if not trunking_w_mm or not trunking_h_mm or trunking_w_mm <= 0 or trunking_h_mm <= 0:
            raise ValueError("Kanal iç eni ve yüksekliği girilmeli")
        area = trunking_w_mm * trunking_h_mm
    n = len(cable_diameters_mm)
    key = "1" if n == 1 else "2" if n == 2 else "3+"
    limit = float(rule["limits_pct"][key])
    cab = sum(circle_area(d) for d in cable_diameters_mm)
    pct = 100.0 * cab / area
    warns = []
    blocked = rule["kind"] == "BORU" and max(cable_diameters_mm) >= conduit_inner_d_mm
    if blocked:
        warns.append("En büyük kablo boru iç çapından büyük ya da eşit: çekilemez.")
    bends_ok = None
    if bends_deg is not None:
        b = load("fill_rules.json")["bends"]
        bends_ok = bends_deg <= b["max_total_deg"]
        if not bends_ok:
            warns.append(f"Çekme noktaları arasındaki dirseklerin toplamı {bends_deg:g}° > {b['max_total_deg']}°: "
                         "araya çekme kutusu koyun (NEC 358.26).")
    return FillResult(cab, area, pct, limit, pct <= limit + 1e-9 and not blocked, rule["name_tr"], rule["source"],
                      tuple(warns), bends_ok)


def min_conduit_inner_d(cable_diameters_mm: list[float], rule_id: str = "NEC_CH9_T1") -> float:
    """Kurala göre gereken en küçük boru iç çapı (mm)."""
    rule = {r["id"]: r for r in load("fill_rules.json")["rules"]}[rule_id]
    n = len(cable_diameters_mm)
    limit = float(rule["limits_pct"]["1" if n == 1 else "2" if n == 2 else "3+"]) / 100.0
    cab = sum(circle_area(d) for d in cable_diameters_mm)
    return max(math.sqrt(4.0 * cab / (math.pi * limit)), max(cable_diameters_mm) * 1.0001)
