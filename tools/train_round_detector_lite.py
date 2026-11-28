"""Pakette gelen küçük yuvarlak nesne dedektörünü eğitir ve ONNX'e aktarır (v0.9).

Gereksinim: pip install torch onnx   (yalnızca eğitim için; uygulama bunlarsız çalışır)

    python -m tools.train_round_detector_lite                       # sentetik + dataset/round_objects
    python -m tools.train_round_detector_lite --builtin             # yerleşik (yalnızca sentetik) modeli üret

Çıktı: models/round_detector.onnx (+ .json rapor, .pt ağırlık). Uygulama bu dosya varsa onu, yoksa
ai/builtin/round_detector_synthetic.onnx dosyasını kullanır.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import PROJECT_ROOT


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=PROJECT_ROOT / "dataset" / "round_objects")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--builtin", action="store_true", help="yalnızca sentetik; ai/builtin'e yazar")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch kurulu değil: pip install -r requirements-ml.txt")
        return 1
    from ai.round_detector_net import train

    if a.builtin:
        out = a.out or PROJECT_ROOT / "ai" / "builtin" / "round_detector_synthetic.onnx"
        data = None
        init = None
    else:
        out = a.out or PROJECT_ROOT / "models" / "round_detector.onnx"
        data = a.data
        init = PROJECT_ROOT / "ai" / "builtin" / "round_detector_synthetic.pt"
    train(out, data, steps=a.steps, batch=a.batch, workers=a.workers, init_from=init,
          progress=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
