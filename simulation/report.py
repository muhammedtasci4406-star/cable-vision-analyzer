"""Simülasyon PDF raporu. Her sayfada "SİMÜLASYON" uyarısı bulunur; ölçüm raporuyla karıştırılmaz."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

from config import SOFTWARE_NAME, SOFTWARE_VERSION
from core.image_io import save_png
from reports.pdf_report import FONT, _esc, _kv, _num, _styles, _table, register_fonts
from simulation.cable_model import JACKET_COLORS, WINDING_KINDS, WIRE_MATERIALS
from simulation.runner import SIM_BANNER, SimulationReport

SIM_DISCLAIMER = (
    "Bu bir SİMÜLASYON raporudur. Kablo ve kamera sanaldır; görüntü yazılım tarafından üretilmiştir. "
    "‘Gerçek’ sütunu simülasyona verilen girdidir, ‘Ölçülen’ sütunu uygulamanın gerçek analiz hattının bu "
    "sanal görüntüde bulduğu değerdir. Aradaki fark yazılımın SENTETİK görüntüdeki hatasıdır; gerçek kamera "
    "ve gerçek kablo üzerindeki ölçüm doğruluğu DEĞİLDİR. Gerçek doğruluk yalnızca referans cihazlarla "
    "(mikrometre, kalibre pim) yapılacak Faz 2 doğrulamasıyla belirlenir. Hedef ±0,1 mm / ±%1 şartname "
    "hedefidir, doğrulanmış bir başarım değildir. YOLO yalnızca konum/sınıf önerir; mm değeri vermez.")


def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(colors.HexColor("#b00020"))
    canvas.setFont(FONT, 9)
    canvas.drawString(1.5 * cm, A4[1] - 1.0 * cm, SIM_BANNER)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.setFont(FONT, 7.5)
    canvas.drawRightString(A4[0] - 1.5 * cm, 1.0 * cm, f"{SOFTWARE_NAME} {SOFTWARE_VERSION} — sayfa {doc.page}")
    canvas.restoreState()


def _img(path: Path, max_w: float, max_h: float) -> Image:
    from reportlab.lib.utils import ImageReader

    w, h = ImageReader(str(path)).getSize()
    f = min(max_w / w, max_h / h)
    return Image(str(path), width=w * f, height=h * f)


def build_simulation_report(reports: list[SimulationReport], path: str | Path, title: str | None = None) -> Path:
    register_fonts()
    st = _styles()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    story = [Paragraph(_esc(title or "Simülasyon Analiz Raporu"), st["title"]),
             Paragraph(_esc(SIM_DISCLAIMER), st["box"])]
    with tempfile.TemporaryDirectory() as tmp:
        for k, rep in enumerate(reports, 1):
            s, cam = rep.spec, rep.camera
            story.append(Paragraph(_esc(f"{k}. {s.name}"), st["h1"]))
            pairs = [("Görünüş", "Yan görünüş" if s.view == "side" else "Uç kesit"),
                     ("Işık", {"both": "Arka ışık (çap) + ön ışık (sargı), aynı poz", "front": "Yalnızca ön ışık",
                               "back": "Yalnızca arka ışık"}[s.lighting]),
                     ("Dış çap (girdi)", f"{_num(s.outer_d_mm)} mm")]
            if s.view == "side":
                pairs.append(("Sargı (girdi)", WINDING_KINDS[s.winding] + (
                    "" if s.winding == "plain" else f", α = {_num(s.winding_angle_deg, 1)}°, {s.n_wires} tel, "
                    f"{WIRE_MATERIALS[s.wire_material][1]}")))
            else:
                pairs.append(("Damar (girdi)", f"{s.n_cores} damar" + (
                    f", damar Ø {_num(s.core_d_mm)} mm, iletken Ø {_num(s.conductor_d_mm)} mm" if s.n_cores else "")
                    + (f", iç Ø {_num(s.inner_d_mm)} mm" if s.inner_d_mm else "")))
            pairs.append(("Kılıf rengi", JACKET_COLORS[s.jacket_color][1]))
            pairs += [("Sanal kamera", f"{cam.name}: {cam.width}×{cam.height}, f = {_num(cam.focal_mm, 2)} mm, "
                                       f"piksel {_num(cam.pixel_um, 2)} µm, yatay görüş {_num(cam.hfov_deg, 1)}°"),
                      ("Mesafe / ölçek", f"{_num(cam.distance_mm, 1)} mm → {_num(cam.px_per_mm, 3)} px/mm "
                                         f"(1 px = {_num(cam.mm_per_px * 1000, 1)} µm)"),
                      ("Görüntü bozucuları", f"bulanıklık σ {_num(cam.blur_sigma_px, 2)} px, gürültü {_num(cam.read_noise, 1)}"
                                             f" + atış {_num(cam.shot_noise, 2)}, JPEG {cam.jpeg_quality or 'yok'}, "
                                             f"kenar kararması {_num(cam.vignette, 2)}, k1 {_num(cam.k1, 3)}"),
                      ("Tohum (tekrarlanabilirlik)", rep.seed)]
            if s.view == "side":
                pairs.append(("Perspektif etkisi (fiziksel)", f"silindir eksen düzlemindeki ölçeğe göre "
                              f"+%{_num(rep.truth.get('perspective_bias_pct'), 2)} geniş görünür"))
            story.append(_kv(pairs, st))
            story.append(Spacer(1, 4))
            p = Path(tmp) / f"ov_{k}.png"
            save_png(p, rep.overlay, verify=False)
            story.append(_img(p, 17 * cm, 9 * cm))
            if rep.frame_back is not None:
                p2 = Path(tmp) / f"bk_{k}.png"
                save_png(p2, cv2.resize(rep.frame_back, None, fx=0.5, fy=0.5), verify=False)
                story.append(Paragraph("Aynı pozda arka ışıklı kare (çap bu kareden ölçüldü):", st["small"]))
                story.append(_img(p2, 8 * cm, 4.5 * cm))
            story.append(Paragraph("Gerçek / ölçülen karşılaştırması", st["h2"]))
            rows = [["Büyüklük", "Gerçek (girdi)", "Ölçülen", "Hata", "Hedef", "Durum / not"]]
            for r in rep.rows:
                err = "—" if r.error is None else (_num(r.error, 3) + (f" (%{_num(r.error_pct, 2)})"
                                                                         if r.error_pct is not None else ""))
                tgt = "—" if r.within_target is None else ("✔" if r.within_target else "✘")
                unit = f" {r.unit}" if r.unit else ""
                tv = _num(r.truth) + unit if isinstance(r.truth, (int, float)) else _esc(r.truth if r.truth is not None else "—")
                mv = _num(r.measured) + unit if isinstance(r.measured, (int, float)) else _esc(
                    r.measured if r.measured is not None else "—")
                rows.append([r.quantity, tv, mv, err, tgt, f"{r.status}" + (f" — {r.note}" if r.note else "")])
            story.append(_table(rows, st, col_widths=[3.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm, 1.1 * cm, 5.2 * cm]))
            if rep.yolo:
                y = rep.yolo
                txt = (f"YOLO segmentasyon: {y.get('segment_model', '—')} — {y.get('segment_status')}; "
                       f"sargı sınıflandırıcı: {y.get('winding_model', '—')} — {y.get('winding_status')}.")
                if y.get("winding_top"):
                    txt += " İlk 3: " + ", ".join(f"{c} {sc:.2f}" for c, sc in y["winding_top"])
                story.append(Paragraph(_esc(txt), st["small"]))
            story.append(Paragraph(_esc("Süreler (ms): " + ", ".join(f"{k} {v:.0f}" for k, v in rep.timings_ms.items())),
                                   st["small"]))
            story.append(Spacer(1, 8))
        # görüntüler derleme sırasında okunur: geçici klasör silinmeden önce derle
        doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                                topMargin=1.6 * cm, bottomMargin=1.5 * cm, title=title or "Simülasyon raporu",
                                author=SOFTWARE_NAME)
        doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)
    return path
