"""Şema sürümleri (Alembic) — programdan çağrılır, komut satırı gerekmez.

``upgrade(db_path)``:

1. Dosya yoksa: boş veritabanı en son sürüme kurulur.
2. Dosya var, ``alembic_version`` yok (v0.17–v0.22 veritabanı): önce **yedek** alınır
   (``<ad>.yedek-<zaman>.sqlite``), sonra başlangıç sürümü ``0001``'e damgalanır (tablolar zaten var; veri
   taşınmaz), ardından kalan sürümler uygulanır.
3. Sürüm geride ise: yedek alınır, kalan sürümler uygulanır. Güncelse hiçbir şey yapılmaz (yedek de alınmaz).

Hata sessizce yutulmaz: ``MigrationError`` yedeğin yolunu söyler. Qt içe aktarmaz.
"""

from __future__ import annotations

import datetime as _dt
import logging
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)
logging.getLogger("alembic.runtime.plugins").setLevel(logging.WARNING)   # eklenti listesi günlüğü kalabalıklaştırıyor

BASELINE = "0001"


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MigrationResult:
    path: str
    before: str | None          # önceki sürüm (None: sürüm tablosu yoktu)
    after: str
    legacy: bool                # eski (sürümsüz) veritabanı damgalandı mı
    backup: str | None


def script_location() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / "database" / "migrations"


def _config(url: str):
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(script_location()))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def head_revision() -> str:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(_config("sqlite://")).get_current_head()


def current_revision(db_path: str | Path) -> str | None:
    p = Path(db_path)
    if not p.exists():
        return None
    con = sqlite3.connect(str(p))
    try:
        if not con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alembic_version'").fetchone():
            return None
        r = con.execute("SELECT version_num FROM alembic_version").fetchone()
        return r[0] if r else None
    finally:
        con.close()


def _has_tables(db_path: Path) -> bool:
    con = sqlite3.connect(str(db_path))
    try:
        return con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='measurement'"
                           ).fetchone() is not None
    finally:
        con.close()


def backup(db_path: str | Path, tag: str = "") -> Path:
    p = Path(db_path)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = p.with_name(f"{p.stem}.yedek-{tag + '-' if tag else ''}{stamp}{p.suffix}")
    n = 1
    while dst.exists():
        dst = p.with_name(f"{p.stem}.yedek-{tag + '-' if tag else ''}{stamp}-{n}{p.suffix}")
        n += 1
    src = sqlite3.connect(str(p))
    out = sqlite3.connect(str(dst))
    try:
        src.backup(out)                 # tutarlı kopya (açık bağlantı olsa bile)
    finally:
        out.close()
        src.close()
    return dst


def upgrade(db_path: str | Path) -> MigrationResult:
    from alembic import command
    from sqlalchemy import create_engine, event

    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    head = head_revision()
    existed = p.exists() and p.stat().st_size > 0
    before = current_revision(p) if existed else None
    legacy = existed and before is None and _has_tables(p)
    if existed and before == head:
        return MigrationResult(str(p), before, head, False, None)
    bk = None
    if existed and (legacy or before is not None):
        bk = str(backup(p, f"surum{before}" if before else "eski"))
        log.info("Veritabanı yedeklendi: %s", bk)
    engine = create_engine(f"sqlite:///{p.as_posix()}")

    @event.listens_for(engine, "connect")
    def _fk(dbapi_con, _rec):            # ProjectDB ile aynı: yabancı anahtar denetimi açık
        dbapi_con.execute("PRAGMA foreign_keys = ON")

    try:
        with engine.begin() as conn:
            cfg = _config(f"sqlite:///{p.as_posix()}")
            cfg.attributes["connection"] = conn
            if legacy:
                command.stamp(cfg, BASELINE)
            command.upgrade(cfg, "head")
    except Exception as exc:              # nedeni ve yedeği söyle; yutma
        raise MigrationError(f"Veritabanı şeması güncellenemedi ({p.name}): {exc}"
                             + (f". Yedek: {bk}" if bk else "")) from exc
    finally:
        engine.dispose()
    after = current_revision(p) or head
    if legacy or before != after:
        log.info("Veritabanı şeması %s → %s (%s)", before or ("eski" if legacy else "yok"), after, p.name)
    return MigrationResult(str(p), before, after, legacy, bk)
