"""Başlangıç: v0.17–v0.22 çalışma alanı şeması (workspace.project_db.SCHEMA'nın o sürümdeki DONMUŞ kopyası).

Var olan eski veritabanına bu sürüm UYGULANMAZ; ``database.migrate`` onu yedekleyip bu sürüme "damgalar".

Revision ID: 0001
Revises:
Create Date: 2026-12-15
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

SCHEMA_V017 = [
    "CREATE TABLE IF NOT EXISTS project (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created TEXT, notes TEXT)",
    """CREATE TABLE IF NOT EXISTS sample (
    id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL REFERENCES project(id), code TEXT NOT NULL,
    catalog_id TEXT, family TEXT, manufacturer TEXT, in_catalog INTEGER, notes TEXT, created TEXT,
    UNIQUE(project_id, code))""",
    """CREATE TABLE IF NOT EXISTS session (
    id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL REFERENCES sample(id), name TEXT, started TEXT,
    view TEXT, camera TEXT, notes TEXT)""",
    """CREATE TABLE IF NOT EXISTS measurement (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES session(id), time TEXT, view TEXT,
    status TEXT, diameter_px REAL, diameter_mm REAL, u_mm REAL, mm_status TEXT, inner_px REAL, inner_mm REAL,
    scale_id TEXT, best_catalog_id TEXT, best_score REAL, best_family TEXT, expected_id TEXT,
    expected_status TEXT, ai_score REAL, image_path TEXT, data TEXT)""",
    """CREATE TABLE IF NOT EXISTS reference (
    id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL REFERENCES sample(id), quantity TEXT NOT NULL,
    value REAL NOT NULL, instrument TEXT, resolution REAL, repeat INTEGER, operator TEXT, core_index INTEGER,
    time TEXT)""",
    """CREATE TABLE IF NOT EXISTS app_user (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL DEFAULT 'operator', created TEXT,
    active INTEGER NOT NULL DEFAULT 1)""",
    """CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, time TEXT NOT NULL, user TEXT, action TEXT NOT NULL, detail TEXT)""",
    """CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
    BEGIN SELECT RAISE(ABORT, 'Denetim izi değiştirilemez'); END""",
    """CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
    BEGIN SELECT RAISE(ABORT, 'Denetim izi silinemez'); END""",
]


def upgrade() -> None:
    for stmt in SCHEMA_V017:
        op.execute(stmt)


def downgrade() -> None:
    raise RuntimeError("Başlangıç sürümü geri alınmaz (veri silinirdi)")
