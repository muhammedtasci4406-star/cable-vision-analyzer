"""Aşama 7.3: biçim (ovalite) ve katalog sınırı paneli. Ürün ölçüleri TEST VERİSİDİR (gerçek ürün değil)."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from catalog.catalog_db import CatalogDB
from catalog.compare import Verdict
from core.status import MeasurementStatus
from core.types import MeasuredValue
from diameter.shape import round_shape
from image_processing.live_diameter import ScaleCalibration, ShapeKind
from interface.conformity_panel import ConformityPanel

SRC = {"manufacturer": "TEST ÜRETİCİ", "manufacturer_doc": "test-belgesi.pdf s.1",
       "data_source": "birim testi (gerçek ürün değil)"}


def _db():
    db = CatalogDB()
    db.upsert({"id": "R", "cable_name": "N2XY 4x16 TEST", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_min_mm": 17.0, "outer_diameter_max_mm": 19.0, "ovality_max_pct": 10.0, **SRC})
    db.upsert({"id": "Y", "cable_name": "N2XY 4x10 TEST", "family": "N2XY", "main_category": "ALCAK_GERILIM",
               "outer_diameter_mm": 15.0, **SRC})
    return db


def _mm(v, U=0.1, cal="KAL-SIDE-T"):
    return MeasuredValue(v, "mm", MeasurementStatus.OK, "test", std_uncertainty=U / 2, expanded_uncertainty=U,
                         coverage_factor=2.0, calibration_id=cal)


def _side(v_mm):
    return SimpleNamespace(kind=ShapeKind.SIDE, diameter_mm=_mm(v_mm),
                           diameter_px=MeasuredValue(v_mm * 50, "px", MeasurementStatus.OK, "t"), shape=None)


def test_side_view_diameter_and_rotation_ovality(qtbot):
    db = _db()
    p = ConformityPanel()
    qtbot.addWidget(p)
    p.update_result(_side(18.0))
    assert p.comparisons == []                                  # ürün seçilmedi
    p.set_product(db.get("R"))
    assert [c.verdict for c in p.comparisons] == [Verdict.UYGUN, Verdict.OLCUM_YOK]
    assert p.table.rowCount() == 2 and "test-belgesi" in p.table.item(0, 4).text()
    # dönüş: 3 açı, D 18.0 / 18.6 / 18.3 → ovalite ≈ %3.3 < %10
    for a, d in ((0, 18.0), (60, 18.6), (120, 18.3)):
        p.update_result(_side(d))
        assert p.add_rotation(a)
    assert p.rotation_shape is not None and abs(p.rotation_shape.ovality_pct.value - 100 * 0.6 / 18.3) < 1e-6
    ov = p.comparisons[1]
    assert ov.quantity == "ovality" and ov.verdict in (Verdict.UYGUN, Verdict.BELIRSIZ)
    d = p.as_dict()
    assert d["product_id"] == "R" and len(d["rotations"]) == 3 and d["shape"]["view"] == "ROTATION"
    # yaklaşık değerli ürün: sınır yok (eşleştirme toleransı şartname değildir)
    p.set_product(db.get("Y"))
    assert p.rotations == [] and [c.verdict for c in p.comparisons] == [Verdict.SINIR_YOK, Verdict.SINIR_YOK]
    # uç kesitte dönüş eklenmez
    p.update_result(SimpleNamespace(kind=ShapeKind.ROUND, diameter_mm=_mm(18.0), diameter_px=None, shape=None))
    assert not p.add_rotation(0) and not p.add_rot_btn.isEnabled()


def test_round_view_uses_ellipse_and_flags_perpendicularity(qtbot):
    db = _db()
    p = ConformityPanel()
    qtbot.addWidget(p)
    pts = cv2.ellipse2Poly((400, 300), (200, 180), 0, 0, 360, 2).astype(np.float64)   # 400×360 px
    scale = ScaleCalibration(mm_per_px=0.045, calibration_id="KAL-ROUND-T", kind=ShapeKind.ROUND,
                             method="PIN_REGRESSION")
    shape = round_shape(pts, scale, u_px=0.5)
    p.set_product(db.get("R"))
    p.update_result(SimpleNamespace(kind=ShapeKind.ROUND, diameter_mm=_mm(17.1), diameter_px=None, shape=shape))
    dia, ov = p.comparisons
    assert dia.value is not None and abs(dia.value - 0.045 * 380) < 0.1      # elips ortalama çapı
    assert ov.value is not None and abs(ov.value - 100 * 40 / 380) < 0.5 and ov.verdict in (
        Verdict.UYGUN_DEGIL, Verdict.BELIRSIZ)
    assert "dikliği doğrulanmadı" in p.shape_label.text()
    assert any("LOW_CONFIDENCE" in n for n in p.notes_label.text().splitlines())


def test_main_window_has_panel_and_follows_expected_product(qtbot, tmp_path):
    from dataclasses import replace

    from camera.camera_worker import CameraController
    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from config import DEFAULT_CONFIG, CameraConfig, PathsConfig
    from interface.main_window import MainWindow

    cam = CameraConfig(backends=("FAKE",), max_probe_index=1)
    cfg = replace(DEFAULT_CONFIG, camera=cam,
                  paths=PathsConfig(results_dir=tmp_path, captures_dir=tmp_path / "c", logs_dir=tmp_path / "l"))
    ctrl = CameraController(cam, FakeCameraFactory({0: FakeDevice()}), grab_interval_ms=10)
    ctrl.start()
    try:
        win = MainWindow(ctrl, cfg)
        qtbot.addWidget(win)
        assert win.conformity_panel.product is None
        win.expected_combo.setCurrentIndex(1)
        assert win.conformity_panel.product is not None
        assert win.conformity_panel.product.id == win.expected_combo.currentData()
    finally:
        ctrl.shutdown(3000)
