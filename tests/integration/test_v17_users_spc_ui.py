"""v0.17: kullanıcı rolleri, denetim izi, SPC penceresi ve QR etiket okuma (ekransız Qt, kamera açılmadan)."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from calibration.record import CalibrationRecord
from camera.camera_worker import CameraController
from camera.fake_capture import FakeCameraFactory, FakeDevice
from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
from interface.main_window import UI_MODE_ADVANCED, UI_MODE_SIMPLE, MainWindow
from interface.theme import load_ui_value

CAM_CFG = CameraConfig(backends=("FAKE",), max_probe_index=2, disconnect_fail_threshold=5,
                       disconnect_timeout_s=2.0)


def _make(qtbot, tmp_path):
    factory = FakeCameraFactory({0: FakeDevice(width=640, height=480, pattern="ring")})
    paths = PathsConfig(results_dir=tmp_path / "results", captures_dir=tmp_path / "results" / "captures",
                        logs_dir=tmp_path / "logs", dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    cfg = replace(DEFAULT_CONFIG, camera=CAM_CFG, paths=paths)
    ctrl = CameraController(CAM_CFG, factory, grab_interval_ms=10)
    ctrl.start()
    win = MainWindow(ctrl, cfg)
    qtbot.addWidget(win)
    win.show()
    return win, ctrl


@pytest.fixture
def win(qtbot, tmp_path):
    w, ctrl = _make(qtbot, tmp_path)
    yield w
    ctrl.shutdown(3000)


def test_operator_role_forces_simple_mode_and_is_remembered(qtbot, tmp_path, win):
    win.set_ui_mode(UI_MODE_ADVANCED)
    win.workspace.add_user("Ayşe", "operator")
    win.workspace.add_user("Mehmet", "engineer")
    dlg = win.open_user_dialog(exec_=False)
    assert dlg.list.count() == 2
    win.set_user("Ayşe", "operator")
    assert win.ui_mode == UI_MODE_SIMPLE and not win.act_advanced.isEnabled()
    win.set_ui_mode(UI_MODE_ADVANCED)
    assert win.ui_mode == UI_MODE_SIMPLE                     # operatör gelişmiş moda geçemez
    assert "Ayşe" in win.user_status.text() and win.workspace.current_user == "Ayşe"
    assert load_ui_value(win.ui_settings_path, "last_user", "") == "Ayşe"
    win.set_user("Mehmet", "engineer")
    assert win.act_advanced.isEnabled()
    acts = [r["action"] for r in win.workspace.audit_log()]
    assert acts.count("OTURUM") == 2 and "KULLANICI_EKLENDI" in acts


def test_audit_dialog_lists_and_exports(tmp_path, win):
    win.set_user("Ali", "admin", save=False)
    sid = win.workspace.create_sample(win.workspace.ensure_default_project(), "N-1")
    dlg = win.open_audit()
    assert dlg.table.rowCount() >= 2
    out = dlg.export_csv(tmp_path / "iz.csv")
    text = out.read_text(encoding="utf-8-sig")
    assert "NUMUNE_OLUSTURULDU" in text and "Ali" in text and sid


def test_spc_dialog_from_menu(win):
    db = win.workspace
    sid = db.create_sample(db.ensure_default_project(), "SPC-1")
    ses = db.create_session(sid)
    rng = np.random.default_rng(3)
    for v in 10.5 + rng.normal(0, 0.03, 25):
        res = {"kind": "ROUND", "status": "OK", "diameter_px": {"value": v * 30},
               "diameter_mm": {"value": float(v), "status": "OK", "calibration_id": "k"}}
        db.add_measurement(ses, res, None)
    titles = [a.text() for a in win.menu_meas.actions()]
    assert any("SPC" in t for t in titles)
    dlg = win.open_spc()
    i = [dlg.source.itemData(k)[0] for k in range(dlg.source.count())].index("smp")
    dlg.source.setCurrentIndex(i)
    dlg.lsl.setValue(10.3)
    dlg.usl.setValue(10.7)
    res = dlg.recompute()
    assert res is not None and res.cpk is not None and res.cpk > 1.0


@pytest.mark.skipif(not hasattr(cv2, "QRCodeEncoder"), reason="OpenCV QR kodlayıcı yok")
def test_qr_label_opens_sample(win):
    q = cv2.QRCodeEncoder.create().encode("MAKARA-77\nNYM 3x1,5")
    q = cv2.resize(q, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    img = np.full((q.shape[0] + 200, q.shape[1] + 300, 3), 255, np.uint8)
    img[100:100 + q.shape[0], 150:150 + q.shape[1]] = q[..., None]
    win._last_frame = img
    assert win.on_read_label() == "MAKARA-77"
    assert any(s["code"] == "MAKARA-77" for s in win.workspace.samples())
    n = len(win.workspace.samples())
    assert win.on_read_label() == "MAKARA-77" and len(win.workspace.samples()) == n   # ikinci kez yeni numune yok


def test_calibration_age():
    from datetime import datetime, timedelta
    from calibration.scale import PinRegression  # noqa: F401  (kayıt nesnesi kurmadan yaş hesabı)
    rec = CalibrationRecord.__new__(CalibrationRecord)
    rec.created = (datetime.now().astimezone() - timedelta(days=200)).isoformat(timespec="seconds")
    assert 199.5 < rec.age_days() < 200.5
    rec.created = "bozuk"
    assert rec.age_days() is None



def test_active_learning_correction_from_analysis_panel(tmp_path, win):
    from dataset_tools.manifest import read_rows
    from winding.synthetic import render_wound_cable

    img, _ = render_wound_cable("spiral", 30, 24, seed=5)
    ap = win.analysis_panel
    assert not ap.fix_class_button.isEnabled()
    ap.run_winding(img)
    assert ap.fix_class_button.isEnabled()
    ap.fix_class_combo.setCurrentIndex(ap.fix_class_combo.findData("BRAIDED"))
    win.set_user("Ayşe", "operator", save=False)
    assert ap.on_fix_class()
    root, _ = win._learning_roots()
    rows = read_rows(root / "metadata" / "duzeltmeler.csv")
    assert len(rows) == 1 and rows[0]["duzeltme"] == "BRAIDED" and rows[0]["kullanici"] == "Ayşe"
    assert (root / rows[0]["dosya"]).exists() and "Kaydedildi" in ap.learning_label.text()
    assert any(r["action"] == "DUZELTME" for r in win.workspace.audit_log())
    assert win.show_learning_status(show=False).total == 1


def test_language_switch_roundtrip_and_english_pdf(tmp_path, win):
    from reports.pdf_report import build_measurement_report

    assert win.menu_meas.title().replace("&", "") == "Ölçüm"
    n = win.set_language("en")
    assert n > 30 and win.menu_meas.title() == "Measurement" and win.pages.tabText(win.pages.indexOf(win.page_widgets["production"])) == "🏭 Production"
    assert win.act_advanced.text() == "Advanced mode"
    assert load_ui_value(win.ui_settings_path, "lang", "") == "en"
    win.set_language("tr")
    assert win.menu_meas.title() == "Ölçüm" and win.pages.tabText(win.pages.indexOf(win.page_widgets["production"])) == "🏭 Üretim"
    db = win.workspace
    sid = db.create_sample(db.ensure_default_project(), "EN-1")
    ses = db.create_session(sid)
    res = {"kind": "ROUND", "status": "OK", "diameter_px": {"value": 300.0},
           "diameter_mm": {"value": 10.0, "status": "OK", "calibration_id": "k"}}
    mid = db.add_measurement(ses, res, None)
    out = build_measurement_report(db, [mid], tmp_path / "en.pdf", lang="en")
    PdfReader = pytest.importorskip("pypdf").PdfReader
    text = "".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "Cable Measurement Report" in text and "Outer diameter (mm)" in text and "Kablo Ölçüm Raporu" not in text
    out_tr = build_measurement_report(db, [mid], tmp_path / "tr.pdf")
    assert "Kablo Ölçüm Raporu" in "".join(p.extract_text() for p in PdfReader(str(out_tr)).pages)
