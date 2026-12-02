"""Veri seti yapısı, manifest kaydı, numune/oturum bazlı bölme ve kalite kontrolü.

Kullanım:
    python -m tools.dataset_qc dataset --olustur          # klasör yapısını kur (var olana dokunmaz)
    python -m tools.dataset_qc dataset --kaydet           # yeni görüntüleri metadata/images.csv'ye ekle
    python -m tools.dataset_qc dataset --bol 0.3 --tohum 0   # metadata/split.csv üret (numune+oturum)
    python -m tools.dataset_qc dataset                    # kalite kontrolü → metadata/qc_raporu.json/.txt

Çıkış kodu: QC hatası varsa 2 (eğitime uygun değil), değilse 0.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_tools.layout import init_layout  # noqa: E402
from dataset_tools.manifest import read_rows, register_new_images, write_rows  # noqa: E402
from dataset_tools.qc import run_qc, write_report  # noqa: E402
from dataset_tools.split import split_records  # noqa: E402


def make_split(root: Path, test_fraction: float, seed: int, by_session: bool, overwrite: bool) -> Path:
    target = root / "metadata" / "split.csv"
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} var; değiştirmek için --uzerine-yaz (önceki bölmeyle eğitilmiş "
                              "modellerin test seti değişir)")
    rows = [r for r in read_rows(root / "metadata" / "images.csv") if r.get("kaynak") == "GERCEK"]
    samples = {r["numune_id"]: r.get("aile", "") for r in read_rows(root / "metadata" / "numuneler.csv")}
    for r in rows:
        r["aile"] = samples.get(r.get("numune_id", ""), "")
    train, test = split_records(rows, test_fraction, seed, by_session=by_session, stratify_key="aile")
    out = [{"numune_id": s, "bolum": "egitim"} for s in sorted(train)] + \
          [{"numune_id": s, "bolum": "test"} for s in sorted(test)]
    write_rows(target, out, ("numune_id", "bolum"))
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kok", type=Path, help="veri seti klasörü (ör. dataset)")
    ap.add_argument("--olustur", action="store_true")
    ap.add_argument("--kaydet", action="store_true")
    ap.add_argument("--bol", type=float, default=None, metavar="TEST_ORANI")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--oturumsuz", action="store_true", help="bölmede oturumları birleştirme (yalnızca numune)")
    ap.add_argument("--uzerine-yaz", action="store_true")
    ap.add_argument("--min-kenar", type=int, default=480)
    ap.add_argument("--min-ornek", type=int, default=20)
    a = ap.parse_args(argv)
    if a.olustur:
        r = init_layout(a.kok)
        print(f"Yapı hazır: {r['root']} ({len(r['created'])} yeni öğe)")
    if a.kaydet:
        r = register_new_images(a.kok)
        print(f"Manifeste eklenen: {r['added']} (toplam {r['total']}); okunamayan: {len(r['unreadable'])}")
        if r["added"]:
            print("Not: numune_id ve oturum alanlarını metadata/images.csv içinde doldurun.")
    if a.bol is not None:
        try:
            p = make_split(a.kok, a.bol, a.tohum, not a.oturumsuz, a.uzerine_yaz)
        except (FileExistsError, ValueError) as exc:
            print(f"Bölme yapılamadı: {exc}")
            return 1
        print(f"Bölme yazıldı: {p}")
    rep = run_qc(a.kok, min_side_px=a.min_kenar, min_per_class=a.min_ornek)
    j, t = write_report(rep, Path(a.kok) / "metadata")
    print(rep.summary_tr())
    print(f"Rapor: {j}")
    return 0 if rep.ok_for_training else 2


if __name__ == "__main__":
    raise SystemExit(main())
