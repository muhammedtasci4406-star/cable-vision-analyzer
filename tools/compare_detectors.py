"""v0.9 yuvarlak nesne dedektörü ile v0.10 YOLO11 segmentasyon modelini AYNI sentetik sahnelerde karşılaştırır.

İki test seti kullanılır (ikisi de eğitimde görülmemiş tohumlar):
  A) v0.9 modelinin kendi üreticisindeki uç kesit sahneleri (v0.9 için "ev sahası"),
  B) v0.10 simülasyon üreticisinin uç kesit sahneleri (sanal kamera etkileriyle).
Ölçüt: dış kılıf kutusu IoU ≥ 0,5 → doğru; aynı sahnedeki diğer yuvarlak/kılıf önerileri → yanlış pozitif.
Damarlar (YOLO'nun "damar" sınıfı) kılıf karşılaştırmasına katılmaz.
Ayrıca B setindeki yan görünüşlerde YOLO "kablo_yan" duyarlılığı (v0.9'da bu sınıf yoktu).

    python -m tools.compare_detectors --n 150

SONUÇLAR SENTETİKTİR. Gerçek kamera başarımı değildir.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def _score(pred_boxes, gt_box) -> tuple[int, int, int]:
    hit = any(_iou(p, gt_box) >= 0.5 for p in pred_boxes)
    fp = sum(_iou(p, gt_box) < 0.5 for p in pred_boxes)
    return int(hit), fp, int(not hit)


def set_a(n: int):
    """v0.9 üreticisinin uç kesit kolu (tohumlar eğitimden ayrı)."""
    from ai.round_detector_net import synthetic_sample

    out, sd = [], 50_000_000
    while len(out) < n:
        rng = np.random.default_rng(sd)
        k = rng.random()
        if 0.62 <= k < 0.9:
            img, boxes = synthetic_sample(sd)
            out.append((img, boxes[0]))
        sd += 1
    return out


def set_b(n: int, view: str):
    from dataclasses import replace

    from simulation.yolo_dataset import random_camera, random_spec
    from simulation.cable_model import compose, render_cable

    out, sd = [], 60_000_000
    while len(out) < n:
        rng = np.random.default_rng(sd)
        cam = random_camera(rng, (640, 480))
        spec = random_spec(rng, view)
        fill = float(rng.uniform(0.15, 0.8) if view == "end" else rng.uniform(0.1, 0.5))
        c = replace(cam, distance_mm=cam.f_px * spec.outer_d_mm / (fill * 480))
        try:
            rc = render_cable(spec, c, sd)
        except ValueError:
            sd += 1
            continue
        img, _ = compose(rc)
        f = c.apply(img, rng)
        if view == "end":
            R = rc.truth["outer_d_px"] / 2
            out.append((f, [320 - R, 240 - R, 2 * R, 2 * R]))
        else:
            out.append((f, None))
        sd += 1
    return out


def evaluate(n: int = 150) -> dict:
    from ai.learned_detector import BUILTIN_MODEL_PATH, LearnedRoundDetector
    from ai.yolo_runtime import YoloCableSegmenter

    old = LearnedRoundDetector(BUILTIN_MODEL_PATH)
    yolo = YoloCableSegmenter()
    if not (old.available and yolo.available):
        raise SystemExit("Modellerden biri yok: " + old.message_tr + " / " + yolo.message_tr)
    res: dict = {"n_per_set": n, "warning": "Sentetik sahneler; gerçek kamera başarımı değildir."}
    for name, data in (("A_v09_uretici_uc_kesit", set_a(n)), ("B_simulasyon_uc_kesit", set_b(n, "end"))):
        tot = {"v0.9": np.zeros(3, int), "YOLO11": np.zeros(3, int)}
        t_old = t_new = 0.0
        for img, gt in data:
            t = time.perf_counter()
            po = [[d.x, d.y, d.w, d.h] for d in old.detect(img)]
            t_old += time.perf_counter() - t
            t = time.perf_counter()
            pn = [list(d.box_xywh) for d in yolo.detect(img, with_masks=False) if d.class_name == "kablo_uc"]
            t_new += time.perf_counter() - t
            tot["v0.9"] += _score(po, gt)
            tot["YOLO11"] += _score(pn, gt)
        res[name] = {}
        for k, (tp, fp, fn) in tot.items():
            res[name][k] = {"dogru": int(tp), "yanlis_pozitif": int(fp), "kacan": int(fn),
                            "duyarlilik": tp / max(tp + fn, 1), "kesinlik": tp / max(tp + fp, 1),
                            "ms_per_frame": 1000 * (t_old if k == "v0.9" else t_new) / len(data)}
    side = set_b(n, "side")
    hits = sum(any(d.class_name == "kablo_yan" for d in yolo.detect(img, with_masks=False)) for img, _ in side)
    res["B_simulasyon_yan_gorunus"] = {"YOLO11_kablo_yan_duyarlilik": hits / len(side),
                                      "v0.9": "sınıf yok (yan görünüş kabloyu negatif sayıyordu)"}
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--json", default=None)
    a = p.parse_args(argv)
    res = evaluate(a.n)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    print(txt)
    if a.json:
        Path(a.json).write_text(txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
