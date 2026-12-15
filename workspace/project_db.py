"""Mühendislik çalışma alanı: proje → numune → oturum → ölçüm (SQLite, Qt'den bağımsız).

* **Numune**: fiziksel bir kablo parçası (doğrulama protokolündeki ``numune_id``).
* **Oturum**: aynı kamera/ışık/mesafe/ölçek ile yapılan ölçüm grubu (tekrarlanabilirlik).
* **Ölçüm**: kaydedilen her canlı sonuç; görüntü dosyası ve tam JSON ile izlenebilir.
* **Referans ölçüm**: kumpas/mikrometre değerleri (numuneye bağlı).

``export_validation`` doğrulama aracının (``tools/evaluate_validation.py``) beklediği
CSV'leri üretir; böylece uygulamada yapılan ölçümler doğrudan raporlanabilir.

v0.23 (Faz 6): dosya veritabanı açılmadan önce ``database.migrate.upgrade`` çalışır (Alembic şema sürümü;
eski veritabanı yedeklenip damgalanır). ``SCHEMA`` her zaman en son sürümle aynı tutulur (bellek içi
veritabanı ve yeni dosya için); şema değişikliği yalnız yeni bir Alembic sürümüyle yapılır.

v0.25: YAZMA işlemleri (proje/numune/oturum/referans/ölçüm oluşturma, ölçüm silme, numune düzenleme, denetim
kaydı) SQLAlchemy ORM (``database.models``) ile yapılır. ORM, ``self.conn`` ile AYNI sqlite3 bağlantısını kullanır
(``StaticPool``): bellek içi veritabanı da çalışır, ham okuma sorguları değişmeden kalır. Ölçüm (veya referans,
numune, silme) ile onun denetim kaydı TEK işlemde (transaction) yazılır: biri başarısızsa ikisi de geri alınır.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session as OrmSession
from sqlalchemy.pool import StaticPool

from database.models import Audit, Measurement, Project, Reference, Sample
from database.models import Session as SessionRow

SCHEMA = """
CREATE TABLE IF NOT EXISTS project (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS sample (
    id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL REFERENCES project(id), code TEXT NOT NULL,
    catalog_id TEXT, family TEXT, manufacturer TEXT, in_catalog INTEGER, notes TEXT, created TEXT,
    UNIQUE(project_id, code));
CREATE TABLE IF NOT EXISTS session (
    id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL REFERENCES sample(id), name TEXT, started TEXT,
    view TEXT, camera TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS measurement (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES session(id), time TEXT, view TEXT,
    status TEXT, diameter_px REAL, diameter_mm REAL, u_mm REAL, mm_status TEXT, inner_px REAL, inner_mm REAL,
    scale_id TEXT, best_catalog_id TEXT, best_score REAL, best_family TEXT, expected_id TEXT,
    expected_status TEXT, ai_score REAL, image_path TEXT, data TEXT, qc_status TEXT);
CREATE TABLE IF NOT EXISTS reference (
    id INTEGER PRIMARY KEY, sample_id INTEGER NOT NULL REFERENCES sample(id), quantity TEXT NOT NULL,
    value REAL NOT NULL, instrument TEXT, resolution REAL, repeat INTEGER, operator TEXT, core_index INTEGER,
    time TEXT);
CREATE TABLE IF NOT EXISTS app_user (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL DEFAULT 'operator', created TEXT,
    active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, time TEXT NOT NULL, user TEXT, action TEXT NOT NULL, detail TEXT);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
    BEGIN SELECT RAISE(ABORT, 'Denetim izi değiştirilemez'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
    BEGIN SELECT RAISE(ABORT, 'Denetim izi silinemez'); END;
"""

ROLES = {"operator": "Operatör", "engineer": "Mühendis", "admin": "Yönetici"}

QUANTITY_LABELS = {"dis_cap": "Dış çap (mm)", "damar_cap": "Damar çapı (mm)", "damar_sayisi": "Damar sayısı"}


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


class ProjectDB:
    def __init__(self, path: str | os.PathLike[str] = ":memory:") -> None:
        self.path = str(path)
        self.migration = None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            from database.migrate import upgrade

            self.migration = upgrade(self.path)      # hata MigrationError olarak yükselir (yedeğin yolu ile)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        with self.conn:
            self.conn.executescript(SCHEMA)
        self.current_user: str = ""          # v0.17: denetim izine yazılan kullanıcı
        # v0.25: ORM aynı bağlantıyı kullanır (ayrı bağlantı açılmaz; kilit çakışması olmaz)
        self.engine = create_engine("sqlite://", creator=lambda: self.conn, poolclass=StaticPool)

    def _orm(self) -> OrmSession:
        return OrmSession(self.engine, expire_on_commit=False)

    def _audit(self, action: str, detail: str = "", user: str | None = None) -> Audit:
        return Audit(time=_now(), user=self.current_user if user is None else user, action=action,
                     detail=detail[:2000])

    # ---- v0.17 kullanıcı ve denetim izi -------------------------------------
    def add_user(self, name: str, role: str = "operator") -> int:
        name = name.strip()
        if not name:
            raise ValueError("Kullanıcı adı boş olamaz")
        if role not in ROLES:
            raise ValueError(f"Bilinmeyen rol: {role}")
        with self.conn:
            cur = self.conn.execute("INSERT INTO app_user (name, role, created) VALUES (?, ?, ?)",
                                    (name, role, _now()))
        self.log("KULLANICI_EKLENDI", f"{name} ({ROLES[role]})")
        return cur.lastrowid

    def users(self) -> list[dict]:
        return self._rows("SELECT * FROM app_user WHERE active=1 ORDER BY name")

    def user(self, name: str) -> dict | None:
        r = self._rows("SELECT * FROM app_user WHERE name=?", (name,))
        return r[0] if r else None

    def log(self, action: str, detail: str = "", user: str | None = None) -> int:
        a = self._audit(action, detail, user)
        with self._orm() as s, s.begin():
            s.add(a)
        return a.id

    def audit_log(self, limit: int | None = None) -> list[dict]:
        q = "SELECT * FROM audit ORDER BY id DESC" + (f" LIMIT {int(limit)}" if limit else "")
        return self._rows(q)

    def export_audit_csv(self, path: str | Path) -> Path:
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["No", "Zaman", "Kullanıcı", "İşlem", "Ayrıntı"])
            for r in reversed(self.audit_log()):
                w.writerow([r["id"], r["time"], r["user"], r["action"], r["detail"]])
        return path

    def close(self) -> None:
        self.engine.dispose()          # StaticPool: paylaşılan bağlantıyı kapatır
        self.conn.close()

    def _rows(self, q: str, args=()) -> list[dict]:
        return [dict(r) for r in self.conn.execute(q, args)]

    # ---- oluşturma -------------------------------------------------------
    def create_project(self, name: str, notes: str = "") -> int:
        p = Project(name=name.strip(), created=_now(), notes=notes)
        with self._orm() as s, s.begin():
            s.add(p)
        return p.id

    def ensure_default_project(self) -> int:
        r = self.conn.execute("SELECT id FROM project ORDER BY id LIMIT 1").fetchone()
        return r["id"] if r else self.create_project("Varsayılan proje")

    def create_sample(self, project_id: int, code: str, catalog_id: str | None = None, family: str = "",
                      manufacturer: str = "", in_catalog: bool | None = None, notes: str = "") -> int:
        if not code.strip():
            raise ValueError("Numune kodu boş olamaz")
        if in_catalog is None:
            in_catalog = bool(catalog_id)
        smp = Sample(project_id=project_id, code=code.strip(), catalog_id=catalog_id, family=family,
                     manufacturer=manufacturer, in_catalog=int(in_catalog), notes=notes, created=_now())
        with self._orm() as s, s.begin():
            s.add(smp)
            s.flush()
            s.add(self._audit("NUMUNE_OLUSTURULDU", f"#{smp.id} {smp.code} (katalog: {catalog_id or '—'})"))
        return smp.id

    def update_sample(self, sample_id: int, **fields) -> None:
        allowed = {"code", "catalog_id", "family", "manufacturer", "in_catalog", "notes"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        with self._orm() as s, s.begin():
            smp = s.get(Sample, sample_id)
            if smp is None:
                raise ValueError(f"Numune yok: #{sample_id}")
            for k, v in sets.items():
                setattr(smp, k, v)
            s.add(self._audit("NUMUNE_DUZENLENDI", f"#{sample_id} " + ", ".join(f"{k}={v}" for k, v in sets.items())))

    def create_session(self, sample_id: int, name: str = "", view: str = "", camera: str = "",
                       notes: str = "") -> int:
        with self._orm() as s, s.begin():
            if not name:
                n = s.scalar(select(func.count()).select_from(SessionRow).where(SessionRow.sample_id == sample_id))
                name = f"Oturum {n + 1}"
            ses = SessionRow(sample_id=sample_id, name=name, started=_now(), view=view, camera=camera, notes=notes)
            s.add(ses)
        return ses.id

    def add_reference(self, sample_id: int, quantity: str, value: float, instrument: str = "",
                      resolution: float | None = None, operator: str = "", core_index: int | None = None) -> int:
        if quantity not in QUANTITY_LABELS:
            raise ValueError(f"Bilinmeyen nicelik: {quantity}")
        with self._orm() as s, s.begin():
            rep = s.scalar(select(func.count()).select_from(Reference).where(
                Reference.sample_id == sample_id, Reference.quantity == quantity)) + 1
            ref = Reference(sample_id=sample_id, quantity=quantity, value=float(value), instrument=instrument,
                            resolution=resolution, repeat=rep, operator=operator, core_index=core_index, time=_now())
            s.add(ref)
            s.add(self._audit("REFERANS_EKLENDI",
                              f"numune #{sample_id} {quantity} = {float(value):g} ({instrument or '—'})"))
        return ref.id

    def add_measurement(self, session_id: int, result_dict: dict[str, Any], catalog_check: dict | None = None,
                        image_path: str | None = None) -> int:
        """``LiveDiameterResult.as_dict()`` + ``CatalogCheckResult.as_dict()`` biçiminde kayıt."""
        r = result_dict
        mm = r.get("diameter_mm") or {}
        px = r.get("diameter_px") or {}
        inner_px = (r.get("inner_diameter_px") or {}).get("value")
        inner_mm = (r.get("inner_diameter_mm") or {}).get("value")
        objs = r.get("objects") or []
        best = (catalog_check or {}).get("candidates") or []
        best0 = best[0] if best else {}
        qc = ((r.get("conformity") or {}).get("qc") or {}).get("overall") or (r.get("production") or {}).get(
            "qc_status")
        m = Measurement(
            session_id=session_id, time=_now(), view=r.get("kind"), status=r.get("status"),
            diameter_px=px.get("value"), diameter_mm=mm.get("value"), u_mm=mm.get("expanded_uncertainty"),
            mm_status=mm.get("status"), inner_px=inner_px, inner_mm=inner_mm, scale_id=mm.get("calibration_id"),
            best_catalog_id=best0.get("id"), best_score=best0.get("score"), best_family=best0.get("family"),
            expected_id=(catalog_check or {}).get("expected_id"),
            expected_status=(catalog_check or {}).get("expected_status"),
            ai_score=objs[0].get("ai_score") if objs else None, image_path=image_path,
            data=json.dumps({"result": r, "catalog_check": catalog_check}, ensure_ascii=False, default=str),
            qc_status=qc)
        with self._orm() as s, s.begin():          # ölçüm + denetim kaydı tek işlemde
            s.add(m)
            s.flush()
            s.add(self._audit("OLCUM_KAYDEDILDI", f"#{m.id} oturum #{session_id} Ø {mm.get('value')} mm / "
                                                  f"{px.get('value')} px, en iyi katalog {best0.get('id') or '—'}"))
        return m.id

    def delete_measurement(self, measurement_id: int) -> None:
        with self._orm() as s, s.begin():            # silme + denetim kaydı tek işlemde
            o = s.get(Measurement, measurement_id)
            if o is None:
                return
            s.add(self._audit("OLCUM_SILINDI", f"#{o.id} ({o.time}, oturum #{o.session_id}, Ø {o.diameter_mm} mm / "
                                               f"{o.diameter_px} px)"))
            s.delete(o)

    # ---- okuma -------------------------------------------------------------
    def projects(self) -> list[dict]:
        return self._rows("SELECT * FROM project ORDER BY id")

    def samples(self, project_id: int | None = None) -> list[dict]:
        if project_id is None:
            return self._rows("SELECT * FROM sample ORDER BY code")
        return self._rows("SELECT * FROM sample WHERE project_id=? ORDER BY code", (project_id,))

    def sample(self, sample_id: int) -> dict | None:
        r = self._rows("SELECT * FROM sample WHERE id=?", (sample_id,))
        return r[0] if r else None

    def sessions(self, sample_id: int) -> list[dict]:
        return self._rows("SELECT * FROM session WHERE sample_id=? ORDER BY id", (sample_id,))

    def session(self, session_id: int) -> dict | None:
        r = self._rows("SELECT * FROM session WHERE id=?", (session_id,))
        return r[0] if r else None

    def references(self, sample_id: int) -> list[dict]:
        return self._rows("SELECT * FROM reference WHERE sample_id=? ORDER BY quantity, repeat", (sample_id,))

    def measurements(self, sample_id: int | None = None, session_id: int | None = None) -> list[dict]:
        q = ("SELECT m.*, s.name AS session_name, p.code AS sample_code FROM measurement m "
             "JOIN session s ON s.id=m.session_id JOIN sample p ON p.id=s.sample_id")
        if session_id is not None:
            return self._rows(q + " WHERE m.session_id=? ORDER BY m.id", (session_id,))
        if sample_id is not None:
            return self._rows(q + " WHERE s.sample_id=? ORDER BY m.id", (sample_id,))
        return self._rows(q + " ORDER BY m.id")

    def sample_summary(self, sample_id: int) -> dict:
        ms = [m["diameter_mm"] for m in self.measurements(sample_id) if m["diameter_mm"] is not None]
        refs = [r["value"] for r in self.references(sample_id) if r["quantity"] == "dis_cap"]
        out: dict[str, Any] = {"n_measurements": len(self.measurements(sample_id)), "n_mm": len(ms),
                               "n_ref": len(refs)}
        if ms:
            mean = sum(ms) / len(ms)
            out["mean_mm"] = mean
            if len(ms) > 1:
                out["std_mm"] = (sum((x - mean) ** 2 for x in ms) / (len(ms) - 1)) ** 0.5
        if refs:
            out["ref_mean_mm"] = sum(refs) / len(refs)
            if ms:
                out["bias_mm"] = out["mean_mm"] - out["ref_mean_mm"]
        return out

    # ---- dışa aktarma -----------------------------------------------------
    def export_measurements_csv(self, path: str | Path, sample_id: int | None = None) -> Path:
        path = Path(path)
        cols = ("id", "sample_code", "session_name", "time", "view", "status", "diameter_px", "diameter_mm",
                "u_mm", "mm_status", "inner_px", "inner_mm", "scale_id", "best_catalog_id", "best_score",
                "expected_id", "expected_status", "ai_score", "qc_status", "image_path")
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(cols)
            for m in self.measurements(sample_id):
                w.writerow(["" if m[c] is None else str(m[c]).replace(".", ",") if isinstance(m[c], float) else m[c]
                            for c in cols])
        return path

    def export_validation(self, folder: str | Path, project_id: int | None = None) -> Path:
        """Doğrulama aracının CSV'lerini üretir (numuneler, referanslar, görüntüler, sonuçlar)."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        def num(v):
            return "" if v is None else str(v).replace(".", ",")

        samples = self.samples(project_id)
        with open(folder / "numuneler.csv", "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["numune_id", "katalog_id", "aile", "uretici", "katalogda_var", "notlar"])
            for s in samples:
                w.writerow([s["code"], s["catalog_id"] or "", s["family"] or "", s["manufacturer"] or "",
                            "evet" if s["in_catalog"] else "hayır", s["notes"] or ""])
        with open(folder / "referans_olcumler.csv", "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["numune_id", "nicelik", "deger", "alet", "cozunurluk", "tekrar", "olcen", "damar_no"])
            for s in samples:
                for r in self.references(s["id"]):
                    w.writerow([s["code"], r["quantity"], num(r["value"]), r["instrument"] or "",
                                num(r["resolution"]), r["repeat"], r["operator"] or "",
                                "" if r["core_index"] is None else r["core_index"]])
        with open(folder / "goruntuler.csv", "w", encoding="utf-8-sig", newline="") as gfh, \
                open(folder / "sistem_sonuclari.csv", "w", encoding="utf-8-sig", newline="") as rfh:
            gw = csv.writer(gfh, delimiter=";")
            rw = csv.writer(rfh, delimiter=";")
            gw.writerow(["goruntu_id", "numune_id", "dosya", "gorunus", "oturum", "konum"])
            rw.writerow(["goruntu_id", "dis_cap_mm", "damar_sayisi", "damar_caplari_mm", "en_iyi_katalog_id",
                         "en_iyi_skor", "en_iyi_aile"])
            for s in samples:
                for m in self.measurements(s["id"]):
                    gid = f"M{m['id']:05d}"
                    view = "KESIT" if m["view"] == "ROUND" else "YAN"
                    gw.writerow([gid, s["code"], m["image_path"] or "", view, f"S{m['session_id']}", ""])
                    rw.writerow([gid, num(m["diameter_mm"]), "", "", m["best_catalog_id"] or "",
                                 num(m["best_score"]), m["best_family"] or ""])
        return folder
