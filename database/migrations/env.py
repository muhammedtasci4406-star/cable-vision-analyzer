"""Alembic ortamı (programdan çağrılır: ``database.migrate``). Bağlantı ``config.attributes['connection']``."""

from __future__ import annotations

from alembic import context

from database.models import Base

target_metadata = Base.metadata


def run_migrations_online() -> None:
    connection = context.config.attributes.get("connection")
    if connection is None:
        from sqlalchemy import create_engine

        engine = create_engine(context.config.get_main_option("sqlalchemy.url"))
        with engine.begin() as conn:
            context.configure(connection=conn, target_metadata=target_metadata, render_as_batch=True)
            context.run_migrations()
        return
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    raise RuntimeError("Çevrimdışı (SQL betiği) mod kullanılmıyor")
run_migrations_online()
