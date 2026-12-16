"""Bildirim mekanizması: tekrar engelleme, geçmiş, kurallar."""

from __future__ import annotations

from types import SimpleNamespace

from catalog.catalog_db import CatalogDB
from core.status import MeasurementStatus
from core.types import MeasuredValue
from measurement.catalog_check import check_against_catalog
from notifications.center import Level, Notification, NotificationCenter
from notifications.rules import notifications_for


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def _n(key="K", level=Level.UYARI):
    return Notification(key, level, "başlık", "mesaj", "KOD")


def test_same_condition_is_not_repeated_while_it_persists(tmp_path):
    clock = Clock()
    c = NotificationCenter(tmp_path / "h.sqlite", cooldown_s=60, gap_s=5, clock=clock)
    got = []
    c.subscribe(got.append)
    assert c.publish(_n())
    for _ in range(20):                    # durum her saniye yeniden raporlanıyor
        clock.t += 1
        assert not c.publish(_n())
    assert len(got) == 1
    h = c.history()
    assert len(h) == 1 and h[0]["repeats"] == 20


def test_condition_returns_after_gap_and_cooldown():
    clock = Clock()
    c = NotificationCenter(None, cooldown_s=60, gap_s=5, clock=clock)
    c.publish(_n())
    clock.t += 10                          # kesildi, ama soğuma süresi dolmadı
    assert not c.publish(_n())
    clock.t += 100
    assert c.publish(_n())                 # kesinti + soğuma doldu → yeniden
    assert len(c.history()) == 2


def test_escalation_is_sent_immediately_and_keys_are_independent():
    c = NotificationCenter(None, clock=Clock())
    assert c.publish(_n("A", Level.BILGI))
    assert c.publish(_n("A", Level.HATA))
    assert c.publish(_n("B"))


def test_history_persists(tmp_path):
    p = tmp_path / "h.sqlite"
    c = NotificationCenter(p)
    c.publish(_n())
    c.close()
    assert len(NotificationCenter(p).history()) == 1


def test_failing_subscriber_does_not_block_others():
    c = NotificationCenter(None)
    got = []
    c.subscribe(lambda n: 1 / 0)
    c.subscribe(got.append)
    c.publish(_n())
    assert got


def _live(kind="SIDE", mm=None, status=MeasurementStatus.OK):
    mv = (MeasuredValue(mm, "mm", status, "t", std_uncertainty=0.025, expanded_uncertainty=0.05,
                        coverage_factor=2.0, calibration_id="CAL") if mm is not None
          else MeasuredValue.not_measured(MeasurementStatus.NOT_CALIBRATED, "t", unit="mm"))
    return SimpleNamespace(kind=SimpleNamespace(value=kind),
                           diameter_px=SimpleNamespace(value=100.0), diameter_mm=mv)


def test_rules_side_view_without_scale():
    codes = [n.code for n in notifications_for(_live(), None)]
    assert codes == ["NO_SECTION", "NOT_CALIBRATED"]
    msg = notifications_for(_live(), None)[0].message
    assert "kesit görüntüsü bulunmadığı için damar sayısı ve damar çapları doğrulanamadı" in msg


def test_rules_high_match_message_and_ambiguity():
    db = CatalogDB()
    db.load_seed()
    cat = db.match_catalog()
    live = _live(mm=20.5)
    chk = check_against_catalog(live.diameter_mm, cat, max_candidates=1000)
    ns = {n.code: n for n in notifications_for(live, chk)}
    hm = ns["HIGH_MATCH"]
    assert hm.level is Level.YUKSEK_ESLESME
    assert "N2XY 4x16" in hm.message or "N2XBY" in hm.message or "N2XRY" in hm.message
    assert "eşleşme gösteriyor" in hm.message and "fiziksel ölçüm kontrolü gereklidir" in hm.message
    assert "başka kayıt" in hm.message          # 20,5 mm'de birden çok kayıt var
    assert "TAHMİNİ" not in hm.message


def test_rules_no_match_and_estimated():
    db = CatalogDB()
    db.load_seed()
    live = _live(mm=0.6, status=MeasurementStatus.LOW_CONFIDENCE)   # v0.28: katalogdaki en küçük aralık ~1,1 mm
    chk = check_against_catalog(live.diameter_mm, db.match_catalog())
    codes = {n.code for n in notifications_for(live, chk)}
    assert {"ESTIMATED_SCALE", "NO_MATCH"} <= codes and "HIGH_MATCH" not in codes
