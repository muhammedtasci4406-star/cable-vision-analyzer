"""Toplu simülasyon taraması: rastgele N sanal kablo → analiz → büyüklük başına hata istatistiği.

Sonuç **sentetik doğruluktur** (yazılımın kendi sanal dünyasındaki hata). Gerçek kamera doğruluğu değildir.
Ölçülemeyen değerler istatistiğe 0 olarak girmez; ayrı "ölçülemedi" sayısıyla raporlanır.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from simulation.runner import run_simulation
from simulation.virtual_camera import VirtualCamera


def random_validation_spec(rng: np.random.Generator):
    from simulation.yolo_dataset import random_spec

    spec = random_spec(rng)
    if spec.view == "side":
        spec = replace(spec, lighting="both", axis_angle_deg=float(rng.uniform(-8, 8)))
    return spec


def run_sweep(n: int = 40, seed0: int = 0, cam: VirtualCamera | None = None, use_yolo: bool = True,
              progress=None) -> dict:
    cam = cam or VirtualCamera()
    per: dict[str, list] = defaultdict(list)
    failures: list[str] = []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        spec = random_validation_spec(rng)
        try:
            rep = run_simulation(spec, cam, seed=seed0 + i, use_yolo=use_yolo)
        except Exception as exc:     # tek bir sahne taramayı durdurmamalı
            failures.append(f"{i}: {exc}")
            continue
        for r in rep.rows:
            per[r.quantity].append(r)
        if progress:
            progress(i + 1, n)
    stats = {}
    for q, rows in per.items():
        errs = [abs(r.error) for r in rows if r.error is not None]
        pct = [abs(r.error_pct) for r in rows if r.error_pct is not None]
        tgt = [r.within_target for r in rows if r.within_target is not None]
        stats[q] = {"n": len(rows), "n_measured": sum(r.measured is not None for r in rows),
                    "mae": float(np.mean(errs)) if errs else None,
                    "p95_abs_err": float(np.percentile(errs, 95)) if errs else None,
                    "max_abs_err": float(np.max(errs)) if errs else None,
                    "mean_abs_err_pct": float(np.mean(pct)) if pct else None,
                    "within_target": int(sum(tgt)), "target_checked": len(tgt),
                    "unit": rows[0].unit}
    return {"simulation": True, "n_scenes": n, "seed0": seed0, "camera": cam.name, "stats": stats,
            "failures": failures,
            "warning": "Sentetik doğruluk; gerçek kamera ölçüm doğruluğu değildir."}


def sweep_table_tr(res: dict) -> str:
    lines = [f"SİMÜLASYON taraması: {res['n_scenes']} rastgele sanal kablo ({res['camera']}). {res['warning']}",
             f"{'Büyüklük':34s} {'n':>4s} {'ölçülen':>8s} {'OMH':>8s} {'%95':>8s} {'hedefte':>10s}"]
    for q, s in sorted(res["stats"].items()):
        mae = "—" if s["mae"] is None else f"{s['mae']:.3f}"
        p95 = "—" if s["p95_abs_err"] is None else f"{s['p95_abs_err']:.3f}"
        tg = "—" if not s["target_checked"] else f"{s['within_target']}/{s['target_checked']}"
        lines.append(f"{q[:34]:34s} {s['n']:4d} {s['n_measured']:8d} {mae:>8s} {p95:>8s} {tg:>10s}")
    if res["failures"]:
        lines.append(f"Hata veren sahne: {len(res['failures'])}")
    return "\n".join(lines)
