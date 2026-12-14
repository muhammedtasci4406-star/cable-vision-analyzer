"""v0.10: sanal kamera, sanal kablo, uçtan uca simülasyon, rapor, YOLO veri/çalışma zamanı."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from simulation.cable_model import PRESETS, CableSpec, compose, render_cable, truth_for
from simulation.runner import run_simulation
from simulation.virtual_camera import VirtualCamera


def test_camera_geometry_and_side_perspective():
    cam = VirtualCamera(focal_mm=3.6, pixel_um=3.0, distance_mm=100.0)
    assert cam.f_px == pytest.approx(1200.0)
    assert cam.px_per_mm == pytest.approx(12.0)
    assert cam.end_diameter_px(10.0) == pytest.approx(120.0)
    # silindir siluetine teğet ışınlar: f·R/sqrt(Z²−R²)
    assert cam.side_diameter_px(10.0) == pytest.approx(2 * 1200 * 5 / math.sqrt(100 ** 2 - 25))
    assert cam.side_diameter_px(10.0) > cam.end_diameter_px(10.0)
    with pytest.raises(ValueError):
        cam.side_diameter_px(250.0)


def test_truth_values_for_spiral():
    spec = CableSpec("t", "side", 12.0, winding="spiral", winding_angle_deg=30, n_wires=24, wire_fraction=0.8)
    t = truth_for(spec, VirtualCamera())
    assert t["winding_class"] == "SPIRAL"
    assert t["perp_period_mm"] == pytest.approx(math.pi * 12 / 24 * math.cos(math.radians(30)))
    assert t["lay_length_mm"] == pytest.approx(math.pi * 12 / math.tan(math.radians(30)))
    assert t["gap_mm"] == pytest.approx(0.2 * t["perp_period_mm"])


def test_spec_validation():
    with pytest.raises(ValueError):
        CableSpec("x", "end", 5.0, n_cores=3, core_d_mm=4.0).validate()
    with pytest.raises(ValueError):
        CableSpec("x", "side", 5.0, winding="zigzag").validate()
    for p in PRESETS.values():
        p.validate()


def test_render_and_polygons_inside_frame():
    cam = VirtualCamera(width=640, height=480, distance_mm=60)
    rc = render_cable(PRESETS["3 damarlı kablo uç kesiti Ø9,8 mm"], cam, 0)
    img, M = compose(rc, 20, -10, 15)
    assert img.shape == (480, 640, 3)
    assert len(rc.polygons["damar"]) == 3
    assert rc.alpha.max() == pytest.approx(1.0)


def test_backlit_plain_diameter_within_target():
    rep = run_simulation(PRESETS["Düz kılıflı kablo Ø6 mm — arka ışık (çap)"], seed=0, use_yolo=False)
    row = rep.rows[0]
    assert row.quantity == "Dış çap" and row.measured is not None
    assert row.within_target, rep.summary_tr()
    assert "SİMÜLASYON" in rep.summary_tr()


def test_wound_cable_both_lights_angle_and_class():
    rep = run_simulation(PRESETS["Çapraz sargı Ø15 mm, α=40°, 30 tel (çelik)"], seed=4, use_yolo=False)
    rows = {r.quantity: r for r in rep.rows}
    assert rows["Dış çap"].within_target
    assert rows["Sargı türü"].within_target
    assert abs(rows["Sargı açısı α"].error) < 1.0
    assert rep.frame_back is not None                     # çap arka ışıklı kareden


def test_cross_section_core_count_and_colors():
    rep = run_simulation(PRESETS["5 damarlı kablo uç kesiti Ø14 mm"], seed=8, use_yolo=False)
    rows = {r.quantity: r for r in rep.rows}
    assert rows["Damar sayısı"].measured == 5
    assert rows["Damar renkleri"].within_target


def test_hose_inner_and_outer_diameter():
    spec = replace(PRESETS["Boru/hortum uç kesiti Ø12 mm, iç Ø8 mm"], jacket_color="beyaz")
    rep = run_simulation(spec, seed=0, use_yolo=False)
    rows = {r.quantity: r for r in rep.rows}
    assert rows["Dış çap"].within_target, rep.summary_tr()
    assert rows["İç çap"].within_target, rep.summary_tr()


def test_unmeasured_is_none_never_zero():
    # yalnızca ön ışıklı, düşük kontrastlı düz kablo: ölçülemeyen/başarısız değerler None kalır
    rep = run_simulation(replace(PRESETS["Düz kılıflı kablo Ø6 mm — yalnızca ön ışık (zor durum)"], lighting="front"),
                         seed=1, use_yolo=False)
    for r in rep.rows:
        assert r.measured != 0
        if r.measured is None:
            assert r.error is None and r.within_target in (None, False)


def test_scale_error_shows_up_in_diameter():
    spec = PRESETS["Düz kılıflı kablo Ø6 mm — arka ışık (çap)"]
    a = run_simulation(spec, seed=0, use_yolo=False).rows[0].measured
    b = run_simulation(spec, seed=0, use_yolo=False, scale_error_pct=2.0).rows[0].measured
    assert b / a == pytest.approx(1.02, rel=1e-6)


def test_simulation_pdf(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    from simulation.report import build_simulation_report

    rep = run_simulation(PRESETS["3 damarlı kablo uç kesiti Ø9,8 mm"], seed=7, use_yolo=False)
    out = build_simulation_report([rep], tmp_path / "s.pdf")
    text = "".join(p.extract_text() for p in pypdf.PdfReader(str(out)).pages)
    assert "SİMÜLASYON" in text and "Damar sayısı" in text


def test_live_scene_and_fake_device_source():
    import cv2

    from camera.fake_capture import FakeCameraFactory, FakeDevice
    from simulation.live_scene import SimulationScene

    sc = SimulationScene(PRESETS["Spiral sargı Ø12 mm, α=30°, 24 tel (bakır)"], VirtualCamera(width=640, height=360))
    dev = FakeDevice(width=640, height=360, supported_resolutions=((640, 360),), frame_source=sc.frame_source,
                     empty_first_frames=0)
    cap = FakeCameraFactory({0: dev})(0, cv2.CAP_ANY)
    ok, f0 = cap.read()
    assert ok and f0.shape == (360, 640, 3)
    # kablo kadraja girer: ilk kare boş zemine yakın, 2 s sonra kablo ortada
    mid0 = f0[150:210, 300:340].std()
    late = sc.frame_at(2.0)
    assert late[170:190, 300:340].mean() < f0[170:190, 300:340].mean() - 20 or late[150:210, 300:340].std() != mid0


def test_sweep_small():
    from simulation.sweep import run_sweep, sweep_table_tr

    res = run_sweep(3, seed0=5, use_yolo=False)
    assert res["simulation"] is True and "Dış çap" in res["stats"]
    assert "SİMÜLASYON" in sweep_table_tr(res)


# --- YOLO verisi ve çalışma zamanı (torch/ultralytics gerekmez) ------------------------------

def test_seg_sample_labels_valid():
    from simulation.yolo_dataset import SEG_CLASSES, seg_sample

    for sd in range(6):
        img, labels = seg_sample(sd, (320, 240))
        assert img.shape == (240, 320, 3)
        for c, p in labels:
            assert 0 <= c < len(SEG_CLASSES)
            assert p.shape[1] == 2 and len(p) >= 3
            assert (p[:, 0] >= -1).all() and (p[:, 0] <= 320).all()


def test_straighten_patch_and_cls_sample():
    from simulation.yolo_dataset import cls_sample, straighten_patch

    f = np.zeros((200, 300, 3), np.uint8)
    f[80:120] = 255                                         # yatay bant
    p = straighten_patch(f, (150, 100), 0.0, 40.0, out=64)
    assert p.shape == (64, 64, 3) and p.mean() > 200       # yama bandın içinden
    assert cls_sample(3, "BRAIDED").shape == (224, 224, 3)


def test_letterbox_and_decode_seg_mapping():
    from ai.yolo_runtime import decode_seg, letterbox

    img = np.zeros((480, 640, 3), np.uint8)
    lb, r, (px, py) = letterbox(img, 320)
    assert lb.shape == (320, 320, 3) and r == pytest.approx(0.5) and (px, py) == (0, 40)
    nc, nm, N = 3, 32, 5
    det = np.zeros((1, 4 + nc + nm, N), np.float32)
    # tek kutu: letterbox girişinde merkez (160, 160), 100×60, sınıf 1
    det[0, :4, 0] = [160, 160, 100, 60]
    det[0, 4 + 1, 0] = 0.9
    protos = np.ones((nm, 80, 80), np.float32)
    det[0, 4 + nc:, 0] = 0.5                               # maske logit > 0 → kutu içi dolu
    out = decode_seg(det, protos, nc, ["a", "b", "c"], r, px, py, 640, 480, 0.35, 0.5)
    assert len(out) == 1 and out[0].class_name == "b"
    x, y, w, h = out[0].box_xywh
    assert (x, y, w, h) == pytest.approx((220, 180, 200, 120), abs=1e-3)
    assert out[0].polygon is not None and out[0].mask_area_px > 0.6 * 200 * 120


def test_side_geometry_from_mask():
    from ai.yolo_runtime import SegDetection

    poly = np.array([[0, 100], [639, 140], [639, 200], [0, 160]], np.float32)
    g = SegDetection(0, "kablo_yan", 0.9, (0, 100, 640, 100), poly).side_geometry()
    (cx, cy), ang, d = g
    assert abs(ang - math.degrees(math.atan2(40, 639))) < 1.0
    assert d == pytest.approx(60 * math.cos(math.atan2(40, 639)), rel=0.05)


def _builtin(name):
    from ai.yolo_runtime import model_paths

    return model_paths(name)[1]


@pytest.mark.skipif(not _builtin("yolo_cable_seg").exists(), reason="yerleşik YOLO seg modeli yok")
def test_builtin_yolo_seg_finds_side_and_end():
    from ai.yolo_runtime import YoloCableSegmenter
    from simulation.runner import capture_frame, prepare_camera

    seg = YoloCableSegmenter()
    assert seg.available and "SENTETİK" in seg.message_tr
    for name, cls in (("Spiral sargı Ø12 mm, α=30°, 24 tel (bakır)", "kablo_yan"),
                      ("3 damarlı kablo uç kesiti Ø9,8 mm", "kablo_uc")):
        spec = PRESETS[name]
        f, _, _ = capture_frame(replace(spec, lighting="front") if spec.view == "side" else spec,
                                prepare_camera(spec, VirtualCamera()), 11)
        dets = seg.detect(f)
        assert dets and dets[0].class_name == cls, [d.as_dict() for d in dets]


@pytest.mark.skipif(not _builtin("yolo_winding_cls").exists(), reason="yerleşik YOLO cls modeli yok")
def test_builtin_yolo_cls_on_synthetic_patches():
    from simulation.yolo_dataset import cls_sample
    from ai.yolo_runtime import YoloWindingClassifier

    clf = YoloWindingClassifier()
    ok = 0
    labs = ["SPIRAL", "BRAIDED", "PARALLEL_RING", "PLAIN"]
    for i, lab in enumerate(labs):
        r = clf.classify_patch(cls_sample(900_000 + i, lab))
        ok += r[0] == lab
    assert ok >= 3
