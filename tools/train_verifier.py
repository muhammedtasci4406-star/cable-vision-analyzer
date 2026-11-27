"""AI doğrulayıcıyı eğitir ve dürüstçe değerlendirir.

    python -m tools.train_verifier --sentetik              # yerleşik başlangıç modeli (ai/builtin/)
    python -m tools.train_verifier --veri dataset/round_objects   # sentetik + kullanıcı verisi

Değerlendirme her zaman eğitimde kullanılmayan ayrı sahne/görüntü gruplarıyla yapılır.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.training import train_and_evaluate  # noqa: E402
from ai.verifier import BUILTIN_MODEL, USER_MODEL  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sentetik", action="store_true", help="yalnızca sentetik veriyle yerleşik modeli üret")
    p.add_argument("--veri", type=Path, default=None, help="kullanıcı veri seti klasörü")
    p.add_argument("--sahne", type=int, default=1200, help="sentetik eğitim sahnesi sayısı")
    p.add_argument("--cikti", type=Path, default=None)
    p.add_argument("--is-parcacigi", type=int, default=1, help="sentetik veri üretiminde süreç sayısı")
    p.add_argument("--onbellek-yenile", action="store_true", help="sentetik öznitelikleri yeniden üret ve kaydet")
    a = p.parse_args(argv)
    out = a.cikti or (BUILTIN_MODEL if a.sentetik else USER_MODEL)
    report = train_and_evaluate(out, None if a.sentetik else a.veri, n_scenes=a.sahne,
                                progress=lambda m: print(m, flush=True), use_cache=not a.onbellek_yenile,
                                save_cache=a.onbellek_yenile, workers=a.is_parcacigi)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
