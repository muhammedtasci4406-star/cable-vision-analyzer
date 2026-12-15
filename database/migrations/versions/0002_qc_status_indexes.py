"""Faz 6: measurement.qc_status (Faz 5 kalite durumu) + geçmiş sorguları için indeksler.

Eski kayıtların qc_status'u, kayıt JSON'unda kalite kararı varsa ondan doldurulur; yoksa NULL kalır
(uydurulmaz).

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-15
"""
import json

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def _qc_from_data(data: str | None) -> str | None:
    if not data:
        return None
    try:
        res = (json.loads(data) or {}).get("result") or {}
    except ValueError:
        return None
    qc = ((res.get("conformity") or {}).get("qc") or {}).get("overall")
    return qc or (res.get("production") or {}).get("qc_status")


def upgrade() -> None:
    bind = op.get_bind()
    cols = {c["name"] for c in sa.inspect(bind).get_columns("measurement")}
    if "qc_status" not in cols:
        with op.batch_alter_table("measurement") as b:
            b.add_column(sa.Column("qc_status", sa.String(16), nullable=True))
    rows = bind.execute(sa.text("SELECT id, data FROM measurement WHERE qc_status IS NULL")).fetchall()
    for mid, data in rows:
        q = _qc_from_data(data)
        if q:
            bind.execute(sa.text("UPDATE measurement SET qc_status=:q WHERE id=:i"), {"q": q, "i": mid})
    op.execute("CREATE INDEX IF NOT EXISTS ix_measurement_session ON measurement (session_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_measurement_time ON measurement (time)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_session_sample ON session (sample_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_measurement_session")
    op.execute("DROP INDEX IF EXISTS ix_measurement_time")
    op.execute("DROP INDEX IF EXISTS ix_session_sample")
    with op.batch_alter_table("measurement") as b:
        b.drop_column("qc_status")
