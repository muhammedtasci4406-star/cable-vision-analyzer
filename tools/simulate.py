"""Komut satırından simülasyon.

    python -m tools.simulate --liste                         # hazır sanal kablolar
    python -m tools.simulate --kablo 3 --pdf sim.pdf         # 3 numaralı hazır kablo, PDF rapor
    python -m tools.simulate --hepsi --pdf tum.pdf           # tüm hazır kablolar
    python -m tools.simulate --tarama 60 --json tarama.json  # 60 rastgele kabloyla doğruluk taraması

Tüm çıktılar SİMÜLASYON olarak etiketlenir; gerçek ölçüm doğruluğu değildir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from simulation.cable_model import PRESETS
    from simulation.runner import run_simulation
    from simulation.virtual_camera import CAMERA_PRESETS

    p = argparse.ArgumentParser(description="Sanal kablo + sanal kamera simülasyonu")
    p.add_argument("--liste", action="store_true")
    p.add_argument("--kablo", type=int, action="append", help="hazır kablo numarası (birden çok verilebilir)")
    p.add_argument("--hepsi", action="store_true")
    p.add_argument("--kamera", type=int, default=0, help="kamera ön ayarı numarası")
    p.add_argument("--mesafe", type=float, default=None, help="mm; verilmezse otomatik (kablo kadrajın ~1/3'ü)")
    p.add_argument("--olcek-hatasi", type=float, default=0.0, help="kalibrasyon hatası, %")
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--yolo-yok", action="store_true")
    p.add_argument("--pdf", default=None)
    p.add_argument("--json", default=None)
    p.add_argument("--tarama", type=int, default=0, help="N rastgele kabloyla doğruluk taraması")
    a = p.parse_args(argv)
    names, cams = list(PRESETS), list(CAMERA_PRESETS)
    if a.liste:
        for i, n in enumerate(names):
            print(f"{i:2d}  {n}")
        print("Kameralar:")
        for i, n in enumerate(cams):
            print(f"{i:2d}  {n}")
        return 0
    cam = CAMERA_PRESETS[cams[a.kamera]]
    if a.tarama:
        from simulation.sweep import run_sweep, sweep_table_tr

        res = run_sweep(a.tarama, a.tohum, cam, use_yolo=not a.yolo_yok,
                        progress=lambda k, n: print(f"\r{k}/{n}", end="", flush=True))
        print()
        print(sweep_table_tr(res))
        if a.json:
            Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    idx = range(len(names)) if a.hepsi else (a.kablo or [0])
    reps = []
    for i in idx:
        rep = run_simulation(PRESETS[names[i]], cam, seed=a.tohum + i, distance_mm=a.mesafe,
                             scale_error_pct=a.olcek_hatasi, use_yolo=not a.yolo_yok)
        print(rep.summary_tr(), "\n")
        reps.append(rep)
    if a.pdf:
        from simulation.report import build_simulation_report

        print("PDF:", build_simulation_report(reps, a.pdf))
    if a.json:
        Path(a.json).write_text(json.dumps([r.as_dict() for r in reps], ensure_ascii=False, indent=2,
                                           default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
