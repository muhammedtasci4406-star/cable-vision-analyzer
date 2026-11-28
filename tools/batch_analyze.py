"""Kamera olmadan toplu analiz: fotoğraf/video klasörü → Excel.

Kullanım:
    python -m tools.batch_analyze <dosya veya klasör> [...] -o sonuc.xlsx
        [--analiz cap,kesit,sargi,baski] [--video-adim 30] [--en-fazla-kare 200] [--alt-klasorler]
        [--olcek-mm-px 0.0412 --olcek-gorunus ROUND|SIDE]

Ölçek verilirse mm değerleri hesaplanır ve TAHMİNİ olarak işaretlenir (hızlı ölçek doğrulanmış
kalibrasyon değildir). Katalog (katalog.json / SQLite) varsa kesit ve baskı eşleştirmesi yapılır.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from batch.runner import export_excel, run_batch  # noqa: E402

NAMES = {"cap": "diameter", "kesit": "section", "sargi": "winding", "baski": "print"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Toplu kablo görüntü analizi (Excel çıktısı)")
    ap.add_argument("girdiler", nargs="+", help="fotoğraf/video dosyaları veya klasörler")
    ap.add_argument("-o", "--cikti", default="toplu_analiz.xlsx")
    ap.add_argument("--analiz", default="cap", help="virgülle: cap, kesit, sargi, baski (varsayılan: cap)")
    ap.add_argument("--video-adim", type=int, default=30, help="videoda her N karede bir (varsayılan 30)")
    ap.add_argument("--en-fazla-kare", type=int, default=None, help="video başına en fazla kare")
    ap.add_argument("--alt-klasorler", action="store_true")
    ap.add_argument("--olcek-mm-px", type=float, default=None)
    ap.add_argument("--olcek-gorunus", choices=("ROUND", "SIDE"), default="SIDE")
    ap.add_argument("--katalogsuz", action="store_true", help="katalog eşleştirmesi yapma")
    a = ap.parse_args(argv)

    try:
        analyses = [NAMES[x.strip()] for x in a.analiz.split(",") if x.strip()]
    except KeyError as exc:
        ap.error(f"bilinmeyen analiz: {exc}")
    scales = {}
    if a.olcek_mm_px:
        from image_processing.live_diameter import ScaleCalibration, ShapeKind

        scales[a.olcek_gorunus] = ScaleCalibration(a.olcek_mm_px, f"ELLE-{a.olcek_gorunus}",
                                                   ShapeKind(a.olcek_gorunus))
    catalog = None
    if not a.katalogsuz and any(x in analyses for x in ("section", "print")):
        try:
            from catalog.cable_catalog import load_catalog

            catalog = load_catalog()
        except Exception as exc:
            print(f"Uyarı: katalog yüklenemedi ({exc}); eşleştirme yapılmayacak", file=sys.stderr)

    def progress(n, src):
        print(f"\r{n} kare işlendi: {Path(src).name[:50]:50s}", end="", file=sys.stderr, flush=True)

    rows = run_batch(a.girdiler, analyses, scales, catalog, a.video_adim, a.alt_klasorler, a.en_fazla_kare,
                     progress=progress)
    print(file=sys.stderr)
    if not rows:
        print("Desteklenen fotoğraf/video bulunamadı.", file=sys.stderr)
        return 1
    out = export_excel(rows, a.cikti, {"Analizler": ", ".join(analyses), "Video adımı": a.video_adim,
                                       "Ölçek": f"{a.olcek_mm_px} mm/px ({a.olcek_gorunus}), TAHMİNİ"
                                       if a.olcek_mm_px else "yok (mm hesaplanmadı)",
                                       "Girdiler": "; ".join(a.girdiler)})
    errs = sum(1 for r in rows if r.error)
    print(f"{len(rows)} satır yazıldı: {out}" + (f" ({errs} satırda hata)" if errs else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
