"""Gerçek numune doğrulama raporu.

Kullanım:
    python -m tools.evaluate_validation <klasor> [--test-orani 0.3] [--tohum 0] [--esik 0.80]

<klasor> içinde numuneler.csv, referans_olcumler.csv, goruntuler.csv, sistem_sonuclari.csv
(şablonlar: validation/sablonlar/). Numuneler eğitim/test gruplarına FİZİKSEL NUMUNE
düzeyinde ayrılır; metrikler test grubunda ve tüm veride ayrı raporlanır.
Çıktı: <klasor>/dogrulama_raporu.md ve .json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from validation.dataset import check_no_leakage, load_validation_set, split_by_sample  # noqa: E402
from validation.metrics import evaluate  # noqa: E402


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}".replace(".", ",")
    if isinstance(v, (tuple, list)) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{_fmt(v[0])}; {_fmt(v[1])}]"
    return str(v)


def _section(title: str, m: dict) -> list[str]:
    lines = [f"### {title} (n = {m['n']})"]
    if m.get("note"):
        lines.append(f"_{m['note']}_")
    for k, v in m.items():
        if k not in ("name", "n", "note"):
            lines.append(f"* {k}: {_fmt(v)}")
    return lines + [""]


def build_report(folder: Path, test_fraction: float, seed: int, threshold: float) -> tuple[str, dict]:
    vs = load_validation_set(folder)
    problems = vs.validate()
    train, test = split_by_sample(vs, test_fraction, seed)
    problems += check_no_leakage(vs, train, test)
    data = {"n_samples": len(vs.samples), "n_images": len(vs.images), "n_results": len(vs.results),
            "train_samples": sorted(train), "test_samples": sorted(test), "seed": seed,
            "problems": problems, "test": evaluate(vs, test, threshold), "all": evaluate(vs, None, threshold)}
    md = ["# Gerçek numune doğrulama raporu", "",
          f"Numune: {len(vs.samples)}, görüntü: {len(vs.images)}, sistem sonucu: {len(vs.results)}",
          f"Bölme (numune düzeyinde, tohum {seed}): eğitim {len(train)} numune, test {len(test)} numune.", ""]
    if problems:
        md += ["## Veri sorunları", *[f"* {p}" for p in problems], ""]
    for scope, title in (("test", "Test grubu"), ("all", "Tüm veri (bilgi amaçlı; eğitimde kullanılan numuneleri içerir)")):
        r = data[scope]
        md += [f"## {title}", ""]
        md += _section("Dış çap ölçüm hatası", r["outer_diameter"])
        md += _section("Damar sayısı tespit başarısı", r["core_count"])
        md += _section("Damar çapı ölçüm hatası", r["core_diameter"])
        md += _section("Kablo tipi sınıflandırma başarısı", r["classification"])
        md += _section(f"%{threshold * 100:.0f} eşleşme eşiği (yanlış pozitif dahil)", r["threshold"])
        md += _section("Tekrarlanabilirlik", r["repeatability"])
        md += ["| Eşik | Kapsama | Kesinlik | Yanlış pozitif | Katalog dışı yanlış alarm |", "|---|---|---|---|---|"]
        for t in r["threshold_sweep"]:
            md.append(f"| {_fmt(t.get('threshold'))} | {_fmt(t.get('coverage'))} | {_fmt(t.get('precision'))} | "
                      f"{_fmt(t.get('false_positive_rate'))} | {_fmt(t.get('out_of_catalog_false_alarm_rate'))} |")
        md.append("")
    return "\n".join(md), data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("klasor", type=Path)
    p.add_argument("--test-orani", type=float, default=0.3)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--esik", type=float, default=0.80)
    a = p.parse_args(argv)
    md, data = build_report(a.klasor, a.test_orani, a.tohum, a.esik)
    (a.klasor / "dogrulama_raporu.md").write_text(md, encoding="utf-8")
    (a.klasor / "dogrulama_raporu.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
