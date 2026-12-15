"""CVA 1.0 Faz 7: performans ölçümü (SENTETİK görüntüler, bu bilgisayar).

Kullanım:
    python -m tools.benchmark_performance                 # tablo yazdırır
    python -m tools.benchmark_performance --n 20 --md results/performans.md --json results/performans.json
Bütçe dışı bir iş varsa çıkış kodu 1'dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.performance import machine_info, run_database_benchmarks, run_image_benchmarks, to_markdown  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="her iş için tekrar sayısı")
    ap.add_argument("--kayit", type=int, default=1000, help="veritabanı testlerinde kayıt sayısı")
    ap.add_argument("--md", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    info = machine_info()
    timings = run_image_benchmarks(a.n) + run_database_benchmarks(a.kayit)
    md = to_markdown(timings, info)
    print(md)
    if a.md:
        a.md.write_text(md, encoding="utf-8")
    if a.json:
        a.json.write_text(json.dumps({"machine": info, "timings": [t.as_dict() for t in timings]},
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(t.within_budget is not False for t in timings) else 1


if __name__ == "__main__":
    sys.exit(main())
