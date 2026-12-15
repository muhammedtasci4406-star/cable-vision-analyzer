"""Çalışma alanı şemasının SQLAlchemy 2 eşlemesi (Faz 6). Tablolar ``workspace.project_db.SCHEMA`` ile aynıdır;
şema değişikliği yalnız Alembic sürümüyle yapılır (``database/migrations/versions``). Qt içe aktarmaz."""

from __future__ import annotations

from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "project"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    created: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)


class Sample(Base):
    __tablename__ = "sample"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("project.id"))
    code: Mapped[str] = mapped_column(Text)
    catalog_id: Mapped[str | None] = mapped_column(Text)
    family: Mapped[str | None] = mapped_column(Text)
    manufacturer: Mapped[str | None] = mapped_column(Text)
    in_catalog: Mapped[int | None] = mapped_column(Integer)
    notes: Mapped[str | None] = mapped_column(Text)
    created: Mapped[str | None] = mapped_column(Text)


class Session(Base):
    __tablename__ = "session"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("sample.id"))
    name: Mapped[str | None] = mapped_column(Text)
    started: Mapped[str | None] = mapped_column(Text)
    view: Mapped[str | None] = mapped_column(Text)
    camera: Mapped[str | None] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)


class Measurement(Base):
    __tablename__ = "measurement"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("session.id"))
    time: Mapped[str | None] = mapped_column(Text)
    view: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str | None] = mapped_column(Text)
    diameter_px: Mapped[float | None] = mapped_column(Float)
    diameter_mm: Mapped[float | None] = mapped_column(Float)
    u_mm: Mapped[float | None] = mapped_column(Float)
    mm_status: Mapped[str | None] = mapped_column(Text)
    inner_px: Mapped[float | None] = mapped_column(Float)
    inner_mm: Mapped[float | None] = mapped_column(Float)
    scale_id: Mapped[str | None] = mapped_column(Text)
    best_catalog_id: Mapped[str | None] = mapped_column(Text)
    best_score: Mapped[float | None] = mapped_column(Float)
    best_family: Mapped[str | None] = mapped_column(Text)
    expected_id: Mapped[str | None] = mapped_column(Text)
    expected_status: Mapped[str | None] = mapped_column(Text)
    ai_score: Mapped[float | None] = mapped_column(Float)
    image_path: Mapped[str | None] = mapped_column(Text)
    data: Mapped[str | None] = mapped_column(Text)
    qc_status: Mapped[str | None] = mapped_column(String(16))      # Faz 6 (0002): GEÇ/UYARI/KAL/DOĞRULANMADI


class Reference(Base):
    __tablename__ = "reference"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("sample.id"))
    quantity: Mapped[str] = mapped_column(Text)
    value: Mapped[float] = mapped_column(Float)
    instrument: Mapped[str | None] = mapped_column(Text)
    resolution: Mapped[float | None] = mapped_column(Float)
    repeat: Mapped[int | None] = mapped_column(Integer)
    operator: Mapped[str | None] = mapped_column(Text)
    core_index: Mapped[int | None] = mapped_column(Integer)
    time: Mapped[str | None] = mapped_column(Text)


class AppUser(Base):
    __tablename__ = "app_user"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    role: Mapped[str] = mapped_column(Text)
    created: Mapped[str | None] = mapped_column(Text)
    active: Mapped[int] = mapped_column(Integer)


class Audit(Base):
    __tablename__ = "audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    time: Mapped[str] = mapped_column(Text)
    user: Mapped[str | None] = mapped_column(Text)
    action: Mapped[str] = mapped_column(Text)
    detail: Mapped[str | None] = mapped_column(Text)
