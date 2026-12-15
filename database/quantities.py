"""Geçmiş grafiğinde çizilebilen büyüklükler (v0.25). Her büyüklük bir ``HistoryRow``'dan (değer, U) çıkarır;
değer yoksa ``None`` (ölçülmedi; 0 uydurulmaz). mm büyüklükleri yalnız kalibrasyonla kaydedilmiş değerlerdir.
Qt içe aktarmaz."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from database.repository import HistoryRow

Value = tuple[float, float | None]          # (değer, genişletilmiş U k=2 veya None)


def _result(r: HistoryRow) -> dict:
    return (r.data or {}).get("result") or {}


def _section(r: HistoryRow) -> dict:
    return (_result(r).get("analyses") or {}).get("section") or {}


def _outer(r: HistoryRow) -> Value | None:
    return None if r.diameter_mm is None else (r.diameter_mm, r.u_mm)


def _inner(r: HistoryRow) -> Value | None:
    v = (_result(r).get("inner_diameter_mm") or {})
    if v.get("value") is None:
        return None
    return v["value"], v.get("expanded_uncertainty")


def _ovality(r: HistoryRow) -> Value | None:
    ov = ((_result(r).get("shape") or {}).get("ovality_pct") or {})
    if ov.get("value") is None:
        return None
    su = ov.get("std_uncertainty")
    return ov["value"], (2.0 * su if su is not None else None)


def _thick_min(t: dict | None) -> Value | None:
    mm = (t or {}).get("mm") or {}
    if mm.get("t_min_mm") is None:
        return None
    return mm["t_min_mm"], mm.get("t_min_U_mm")


def _insulation(r: HistoryRow) -> Value | None:
    vals = [v for v in (_thick_min(c.get("insulation")) for c in _section(r).get("cores") or []) if v]
    return min(vals, key=lambda v: v[0]) if vals else None       # en ince damar yalıtımı


def _sheath(r: HistoryRow) -> Value | None:
    return _thick_min(_section(r).get("sheath"))


@dataclass(frozen=True)
class Quantity:
    key: str
    label: str
    unit: str
    extract: Callable[[HistoryRow], Value | None]
    needs_data: bool              # True → geçmiş sorgusu JSON'u da okumalı (with_data)
    spec_limits: bool = False     # katalog alt/üst sınırı bu büyüklüğe aittir


QUANTITIES: dict[str, Quantity] = {q.key: q for q in (
    Quantity("dis_cap", "Dış çap", "mm", _outer, False, spec_limits=True),
    Quantity("ic_cap", "İç çap (uç kesit)", "mm", _inner, True),
    Quantity("ovalite", "Ovalite", "%", _ovality, True),
    Quantity("yalitim_min", "Yalıtım en ince (en ince damar)", "mm", _insulation, True),
    Quantity("kilif_min", "Dış kılıf en ince", "mm", _sheath, True),
)}


@dataclass(frozen=True)
class SeriesStats:
    n: int
    n_value: int
    mean: float | None
    std: float | None
    min: float | None
    max: float | None


def series(rows: list[HistoryRow], q: Quantity) -> list[tuple[HistoryRow, Value]]:
    out = []
    for r in rows:
        v = q.extract(r)
        if v is not None:
            out.append((r, v))
    return out


def series_stats(rows: list[HistoryRow], q: Quantity) -> SeriesStats:
    xs = [v[0] for _r, v in series(rows, q)]
    mean = sum(xs) / len(xs) if xs else None
    std = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None
    return SeriesStats(len(rows), len(xs), mean, std, min(xs) if xs else None, max(xs) if xs else None)
