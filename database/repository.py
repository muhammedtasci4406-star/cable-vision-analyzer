"""Ölçüm geçmişi sorguları (SQLAlchemy 2, salt okuma) — geçmiş grafiği ve Excel raporu için. Qt içe aktarmaz."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session as OrmSession

from database.models import Audit, Measurement, Reference, Sample, Session


@dataclass(frozen=True)
class HistoryFilter:
    sample_id: int | None = None
    since: str | None = None            # ISO tarih/zaman (dahil)
    until: str | None = None            # ISO tarih/zaman (dahil; yalnız tarih verilirse o günün sonu)
    view: str | None = None             # SIDE | ROUND
    qc_status: str | None = None
    mm_only: bool = False


@dataclass(frozen=True)
class HistoryRow:
    id: int
    time: str | None
    sample_id: int
    sample_code: str
    session_name: str | None
    view: str | None
    status: str | None
    diameter_px: float | None
    diameter_mm: float | None
    u_mm: float | None
    mm_status: str | None
    scale_id: str | None
    qc_status: str | None
    expected_id: str | None
    best_catalog_id: str | None
    image_path: str | None
    data: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def as_dict(self, with_data: bool = False) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "data"}
        if with_data:
            d["data"] = self.data
        return d


@dataclass(frozen=True)
class HistoryStats:
    n: int
    n_mm: int
    mean_mm: float | None
    std_mm: float | None
    min_mm: float | None
    max_mm: float | None
    by_qc: dict[str, int]


def engine_for(db_path: str | Path) -> Engine:
    return create_engine(f"sqlite:///{Path(db_path).as_posix()}")


class MeasurementRepository:
    """``engine``: SQLAlchemy motoru (dosya). Bellek içi ``ProjectDB`` için ``from_connection`` kullanılmaz;
    testler geçici dosya kullanır."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @classmethod
    def open(cls, db_path: str | Path) -> "MeasurementRepository":
        return cls(engine_for(db_path))

    def close(self) -> None:
        self.engine.dispose()

    def samples(self) -> list[dict[str, Any]]:
        with OrmSession(self.engine) as s:
            return [{"id": r.id, "code": r.code, "catalog_id": r.catalog_id}
                    for r in s.scalars(select(Sample).order_by(Sample.code))]

    def history(self, f: HistoryFilter = HistoryFilter(), limit: int | None = None,
                with_data: bool = False) -> list[HistoryRow]:
        q = (select(Measurement, Sample.id, Sample.code, Session.name)
             .join(Session, Session.id == Measurement.session_id)
             .join(Sample, Sample.id == Session.sample_id))
        if f.sample_id is not None:
            q = q.where(Sample.id == f.sample_id)
        if f.since:
            q = q.where(Measurement.time >= f.since)
        if f.until:
            q = q.where(Measurement.time <= (f.until + "T23:59:59" if len(f.until) == 10 else f.until))
        if f.view:
            q = q.where(Measurement.view == f.view)
        if f.qc_status:
            q = q.where(Measurement.qc_status == f.qc_status)
        if f.mm_only:
            q = q.where(Measurement.diameter_mm.is_not(None))
        q = q.order_by(Measurement.time, Measurement.id)
        if limit:
            q = q.limit(int(limit))
        out = []
        with OrmSession(self.engine) as s:
            for m, sid, code, sname in s.execute(q):
                data = {}
                if with_data and m.data:
                    try:
                        data = json.loads(m.data)
                    except ValueError:
                        data = {"_bozuk_json": True}
                out.append(HistoryRow(m.id, m.time, sid, code, sname, m.view, m.status, m.diameter_px,
                                      m.diameter_mm, m.u_mm, m.mm_status, m.scale_id, m.qc_status, m.expected_id,
                                      m.best_catalog_id, m.image_path, data))
        return out

    def references(self, sample_id: int | None = None) -> list[dict[str, Any]]:
        q = select(Reference, Sample.code).join(Sample, Sample.id == Reference.sample_id)
        if sample_id is not None:
            q = q.where(Reference.sample_id == sample_id)
        with OrmSession(self.engine) as s:
            return [{"sample_code": code, "quantity": r.quantity, "value": r.value, "instrument": r.instrument,
                     "resolution": r.resolution, "repeat": r.repeat, "operator": r.operator,
                     "core_index": r.core_index, "time": r.time}
                    for r, code in s.execute(q.order_by(Sample.code, Reference.quantity, Reference.repeat))]

    def audit(self, limit: int | None = None) -> list[dict[str, Any]]:
        q = select(Audit).order_by(Audit.id.desc())
        if limit:
            q = q.limit(int(limit))
        with OrmSession(self.engine) as s:
            return [{"id": a.id, "time": a.time, "user": a.user, "action": a.action, "detail": a.detail}
                    for a in s.scalars(q)]


def stats(rows: list[HistoryRow]) -> HistoryStats:
    mm = [r.diameter_mm for r in rows if r.diameter_mm is not None]
    by: dict[str, int] = {}
    for r in rows:
        k = r.qc_status or "YOK"
        by[k] = by.get(k, 0) + 1
    mean = sum(mm) / len(mm) if mm else None
    std = math.sqrt(sum((x - mean) ** 2 for x in mm) / (len(mm) - 1)) if len(mm) > 1 else None
    return HistoryStats(len(rows), len(mm), mean, std, min(mm) if mm else None, max(mm) if mm else None, by)
