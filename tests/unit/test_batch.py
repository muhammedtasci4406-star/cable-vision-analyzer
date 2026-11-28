"""Toplu analiz: girdi toplama, video örnekleme, analizler, Excel (sentetik görüntüler)."""

import cv2
import pytest
from openpyxl import load_workbook

from batch.runner import collect_inputs, export_excel, iter_frames, run_batch
from cross_section.synthetic import render_cross_section
from image_processing.live_diameter import ScaleCalibration, ShapeKind
from winding.synthetic import render_wound_cable


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "girdi"
    (d / "alt").mkdir(parents=True)
    cv2.imwrite(str(d / "kesit.png"), render_cross_section(4, n_reduced=1, seed=1)[0])
    cv2.imwrite(str(d / "alt" / "sargi.png"), render_wound_cable("braid", 35, 24)[0])
    (d / "bozuk.png").write_bytes(b"resim degil")
    (d / "not.txt").write_text("x")
    vw = cv2.VideoWriter(str(d / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for k in range(12):
        vw.write(render_cross_section(3, seed=k)[0])
    vw.release()
    return d


def _sheet(path):
    ws = load_workbook(path)["Sonuçlar"]
    rows = list(ws.values)
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_collect_inputs(folder):
    names = [p.name for p in collect_inputs([folder])]
    assert names == ["bozuk.png", "kesit.png", "video.avi"]
    assert "sargi.png" in [p.name for p in collect_inputs([folder], recursive=True)]


def test_video_sampling(folder):
    items = list(iter_frames([folder / "video.avi"], video_step=5))
    assert [i.frame_index for i in items] == [0, 5, 10]
    assert items[1].time_s == pytest.approx(0.5)
    assert len(list(iter_frames([folder / "video.avi"], video_step=1, max_frames_per_video=4))) == 4


def test_batch_to_excel(folder, tmp_path):
    seen = []
    scale = {"ROUND": ScaleCalibration(0.05, "TEST-ROUND", ShapeKind.ROUND)}
    rows = run_batch([folder], ["diameter", "section", "winding"], scales=scale, video_step=6, recursive=True,
                     progress=lambda n, s: seen.append(n))
    assert seen == list(range(1, len(rows) + 1)) and len(rows) == 5     # bozuk + kesit + 2 video + sargı
    out = export_excel(rows, tmp_path / "s.xlsx", {"Analizler": "test"})
    data = {(r["Dosya"], r["Kare"]): r for r in _sheet(out)}
    assert "okunamadı" in data[("bozuk.png", None)]["Hata"]
    assert data[("bozuk.png", None)]["Dış Ø (px)"] is None                # 0 değil, boş
    k = data[("kesit.png", None)]
    assert k["Damar sayısı"] == 4 and k["Dış Ø (mm)"] == pytest.approx(18.0, abs=0.2)
    assert k["Sargı tipi"] == "Belirsiz"                                  # uç kesitte sargı deseni yok
    assert data[("video.avi", 6)]["Damar sayısı"] == 3
    s = data[("sargi.png", None)]
    assert s["Sargı tipi"].startswith("Örgü") and abs(s["Tel açısı (°)"] - 35) < 1.5
    assert s["Dış Ø (mm)"] is None                                         # yan görünüş ölçeği yok
    info = dict(load_workbook(out)["Bilgi"].values)
    assert "TAHMİNİ" in info["Not"] and info["Analizler"] == "test"


def test_batch_stop(folder):
    rows = run_batch([folder], ["diameter"], video_step=1, progress=lambda n, s: n < 2)
    assert len(rows) == 2


def test_batch_dialog_runs(qtbot, folder, tmp_path):
    from interface.batch_dialog import BatchDialog

    dlg = BatchDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    assert dlg.start() is False                                           # girdi yok
    dlg.add_paths([folder / "kesit.png"])
    dlg.checks["section"].setChecked(True)
    assert dlg.start() is True
    qtbot.waitUntil(lambda: not dlg.running, timeout=20000)
    assert dlg.last_output is not None and dlg.last_output.exists()
    assert _sheet(dlg.last_output)[0]["Damar sayısı"] == 4
