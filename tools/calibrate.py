"""Kalibrasyon komut satırı aracı (arayüz sekmesi Aşama 7'de).

    # 1) İç parametre + bozulma: satranç tahtası görüntüleri (iç köşe 9x6, kare 20,0 mm — kumpasla ölçün)
    python -m tools.calibrate ic tahta_goruntuleri/ --desen 9x6 --kare 20.0 --cikti kalibrasyon/ic.json

    # 2) Ölçek: pim regresyonu (CSV: ref_mm;olculen_px[;u_ref_mm]) → kalibrasyon kaydı
    python -m tools.calibrate pim pimler.csv --gorunus SIDE --kamera-id 0 --genislik 1280 --yukseklik 720 \
        --mesafe 150 --alet "pim seti, sertifika no ..." --ic kalibrasyon/ic.json --klasor kalibrasyon/

Çıkış kodu: 0 başarılı, 1 hata, 2 kalite yetersiz (RED).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration.intrinsics import (  # noqa: E402
    CalibrationError,
    IntrinsicCalibration,
    calibrate,
)
from calibration.record import CalibrationRecord  # noqa: E402
from calibration.scale import ScaleFitError, fit_pin_regression  # noqa: E402
from dataset_tools.manifest import IMAGE_EXTS, read_image  # noqa: E402


def _pattern(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x")
    return int(a), int(b)


def cmd_intrinsics(a) -> int:
    files = sorted(p for p in Path(a.klasor).iterdir() if p.suffix.lower() in IMAGE_EXTS)
    imgs = [im for im in (read_image(p) for p in files) if im is not None]
    try:
        calib, failed = calibrate(imgs, _pattern(a.desen), a.kare, model=a.model)
    except CalibrationError as exc:
        print(f"Kalibrasyon yapılamadı: {exc}")
        return 1
    out = Path(a.cikti)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = calib.as_dict()
    d["images"] = [files[i].name for i in range(len(files)) if i not in failed]
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RMS {calib.rms_px:.3f} px, kapsama %{calib.coverage * 100:.0f}, {calib.n_views} görüntü, "
          f"kalite {calib.quality} → {out}")
    for w in calib.warnings:
        print("UYARI:", w)
    return 2 if calib.quality == "RED" else 0


def cmd_pins(a) -> int:
    ref, px, u = [], [], []
    with open(a.csv, encoding="utf-8-sig") as f:
        for row in csv.reader(f, delimiter=";"):
            if not row or row[0].strip().startswith("#") or not row[0].strip()[0].isdigit():
                continue
            ref.append(float(row[0].replace(",", ".")))
            px.append(float(row[1].replace(",", ".")))
            u.append(float(row[2].replace(",", ".")) if len(row) > 2 and row[2].strip() else 0.0)
    try:
        reg = fit_pin_regression(ref, px, u)
    except ScaleFitError as exc:
        print(f"Pim regresyonu yapılamadı: {exc}")
        return 1
    intr = None
    if a.ic:
        intr = IntrinsicCalibration.from_dict(json.loads(Path(a.ic).read_text(encoding="utf-8")))
    camera = {"camera_id": a.kamera_id, "width": a.genislik, "height": a.yukseklik,
              "properties": {k: v for k, v in (("focus", a.odak), ("autofocus", 0.0 if a.odak is not None else None))
                             if v is not None}}
    rec = CalibrationRecord(CalibrationRecord.new_id(a.gorunus), a.gorunus, camera, reg, intr, a.mesafe,
                            a.operator, a.alet)
    p = rec.save(a.klasor)
    print(f"a = {reg.a * 1000:.3f} µm/px, b = {reg.b:+.4f} mm, artık std {reg.residual_std_mm * 1000:.1f} µm, "
          f"n = {reg.n} → {p}")
    for w in reg.warnings:
        print("UYARI:", w)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="komut", required=True)
    i = sub.add_parser("ic", help="satranç tahtasıyla iç parametre + bozulma")
    i.add_argument("klasor")
    i.add_argument("--desen", default="9x6", help="iç köşe sayısı SÜTUNxSATIR")
    i.add_argument("--kare", type=float, required=True, help="kare kenarı mm (basılı tahtada ölçülmüş)")
    i.add_argument("--model", default="k1k2p1p2k3", choices=("k1k2p1p2k3", "k1k2"))
    i.add_argument("--cikti", default="kalibrasyon/ic.json")
    p = sub.add_parser("pim", help="pim regresyonu → kalibrasyon kaydı")
    p.add_argument("csv")
    p.add_argument("--gorunus", choices=("SIDE", "ROUND"), required=True)
    p.add_argument("--kamera-id", default=None)
    p.add_argument("--genislik", type=int, required=True)
    p.add_argument("--yukseklik", type=int, required=True)
    p.add_argument("--odak", type=float, default=None, help="sabit odak değeri (otomatik odak kapalı)")
    p.add_argument("--mesafe", type=float, default=None, help="kamera ↔ ölçüm düzlemi mm")
    p.add_argument("--operator", default="")
    p.add_argument("--alet", default="", help="referans pim / mastar ve sertifika bilgisi")
    p.add_argument("--ic", default=None, help="iç kalibrasyon JSON (isteğe bağlı)")
    p.add_argument("--klasor", default="kalibrasyon")
    a = ap.parse_args(argv)
    return cmd_intrinsics(a) if a.komut == "ic" else cmd_pins(a)


if __name__ == "__main__":
    raise SystemExit(main())
