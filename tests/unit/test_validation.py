"""Gerçek numune doğrulama altyapısı: numune bölmesi, metrikler, %80 eşik analizi, rapor."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tools.evaluate_validation import build_report
from validation.dataset import (
    ValidationDataError,
    check_no_leakage,
    load_validation_set,
    split_by_sample,
)
from validation.metrics import (
    classification_accuracy,
    core_count_accuracy,
    outer_diameter_error,
    repeatability,
    threshold_analysis,
    wilson_interval,
)

TEMPLATES = Path(__file__).resolve().parents[2] / "validation" / "sablonlar"


def _write(folder: Path, name: str, header: str, rows: list[str]) -> None:
    (folder / name).write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8-sig")


@pytest.fixture
def vfolder(tmp_path):
    # 6 numune: 4'ü katalogda (2 aile), 2'si katalog dışı
    _write(tmp_path, "numuneler.csv", "numune_id;katalog_id;aile;uretici;katalogda_var;notlar", [
        "N1;A;N2XY;HES;evet;", "N2;A;N2XY;HES;evet;", "N3;B;N2XRY;HES;evet;", "N4;B;N2XRY;HES;evet;",
        "N5;;NYM;X;hayır;", "N6;;NYM;X;hayır;"])
    refs = []
    for sid, d in (("N1", 20.50), ("N2", 20.60), ("N3", 24.00), ("N4", 24.10), ("N5", 10.0), ("N6", 10.2)):
        for k in (1, 2, 3):
            refs.append(f"{sid};dis_cap;{d + 0.01 * (k - 2):.2f};mikrometre;0,01;{k};t;")
    refs.append("N1;damar_sayisi;4;sayim;;1;t;")
    _write(tmp_path, "referans_olcumler.csv", "numune_id;nicelik;deger;alet;cozunurluk;tekrar;olcen;damar_no", refs)
    imgs, res = [], []
    i = 0
    for sid, d, top, score, fam in (("N1", 20.5, "A", 0.95, "N2XY"), ("N2", 20.6, "A", 0.85, "N2XY"),
                                    ("N3", 24.0, "B", 0.9, "N2XRY"), ("N4", 24.1, "A", 0.82, "N2XY"),
                                    ("N5", 10.0, "A", 0.81, "N2XY"), ("N6", 10.2, "B", 0.3, "N2XRY")):
        for k in range(3):
            i += 1
            imgs.append(f"G{i};{sid};g{i}.png;YAN;O1;")
            res.append(f"G{i};{d + 0.02 * k:.2f};;;{top};{score};{fam}")
    i += 1
    imgs.append(f"G{i};N1;k.png;KESIT;O2;")
    res.append(f"G{i};20,5;4;;A;0,95;N2XY")
    _write(tmp_path, "goruntuler.csv", "goruntu_id;numune_id;dosya;gorunus;oturum;konum", imgs)
    _write(tmp_path, "sistem_sonuclari.csv",
           "goruntu_id;dis_cap_mm;damar_sayisi;damar_caplari_mm;en_iyi_katalog_id;en_iyi_skor;en_iyi_aile", res)
    return tmp_path


def test_templates_load_empty_without_errors(tmp_path):
    for p in TEMPLATES.glob("*.csv"):
        shutil.copy(p, tmp_path / p.name)
    vs = load_validation_set(tmp_path)
    assert not vs.samples and not vs.images      # örnek satırlar yorum (#)


def test_split_is_by_physical_sample_without_leakage(vfolder):
    vs = load_validation_set(vfolder)
    assert vs.validate() == []
    train, test = split_by_sample(vs, 0.5, seed=1)
    assert not (train & test) and train | test == set(vs.samples)
    assert check_no_leakage(vs, train, test) == []
    for im in vs.images.values():                 # bir numunenin tüm görüntüleri aynı grupta
        assert (im.sample_id in test) == all(o.sample_id in test for o in vs.images.values()
                                             if o.sample_id == im.sample_id)
    fams_test = {vs.samples[s].family for s in test}
    assert fams_test == {"N2XY", "N2XRY", "NYM"}  # aileye göre dengeli


def test_duplicate_sample_id_rejected(vfolder):
    with open(vfolder / "numuneler.csv", "a", encoding="utf-8") as fh:
        fh.write("N1;A;N2XY;HES;evet;\n")
    with pytest.raises(ValidationDataError):
        load_validation_set(vfolder)


def test_metrics(vfolder):
    vs = load_validation_set(vfolder)
    od = outer_diameter_error(vs)
    assert od.n == 19 and od.values["max_abs_mm"] == pytest.approx(0.04, abs=1e-6)
    cc = core_count_accuracy(vs)
    assert cc.n == 1 and cc.values["accuracy"] == 1.0
    cl = classification_accuracy(vs)
    assert cl.n == 13 and cl.values["product_accuracy"] == pytest.approx(10 / 13)
    t = threshold_analysis(vs, 0.80)
    # eşik üstü: N1(3+1), N2(3), N3(3), N4(3, yanlış), N5(3, katalog dışı → yanlış) = 16; doğru 10
    assert t.values["alerts"] == 16 and t.values["precision"] == pytest.approx(10 / 16)
    assert t.values["false_positive_rate"] == pytest.approx(6 / 16)
    assert t.values["out_of_catalog_false_alarm_rate"] == pytest.approx(3 / 6)
    r = repeatability(vs)
    assert r.values["system_sr_mm"] == pytest.approx(0.02) and r.values["system_r_mm"] == pytest.approx(0.056)
    assert r.values["reference_sr_mm"] == pytest.approx(0.01)


def test_missing_data_reports_note_not_zero(tmp_path):
    for p in TEMPLATES.glob("*.csv"):
        shutil.copy(p, tmp_path / p.name)
    vs = load_validation_set(tmp_path)
    m = core_count_accuracy(vs)
    assert m.n == 0 and m.note and "accuracy" not in m.values


def test_wilson():
    lo, hi = wilson_interval(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert wilson_interval(0, 0) is None


def test_report_tool(vfolder):
    md, data = build_report(vfolder, 0.5, 0, 0.80)
    assert "Dış çap ölçüm hatası" in md and "%80 eşleşme eşiği" in md and "| Eşik |" in md
    assert data["problems"] == [] and set(data["test_samples"]).isdisjoint(data["train_samples"])
