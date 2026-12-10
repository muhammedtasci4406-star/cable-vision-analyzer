from dataclasses import replace

from catalog.cable_catalog import CatalogEntry, Catalog
from measurement.catalog_check import Candidate
from measurement.multi_cue import Cues, apply_to_check_dict, rank


def _e(i, des, cores, mm2):
    return CatalogEntry(id=i, family="NYM", designation=des, construction=des.split()[-1], description="",
                        standard="", voltage="", category="", outer_diameter_nominal_mm=10.0,
                        outer_diameter_min_mm=9.5, outer_diameter_max_mm=10.5, range_source="", verified=False,
                        core_count=cores, cross_section_mm2=mm2)


A = _e("a", "NYM 3G2,5", 3, 2.5)
B = _e("b", "NYM 3x2,5", 3, 2.5)
C = _e("c", "NYM 4G1,5", 4, 1.5)
D = _e("d", "NYM 3G1,5", 3, 1.5)
CANDS = [Candidate(C, 0, True, 1.0), Candidate(B, 0, True, 0.95), Candidate(D, 0, True, 0.9),
         Candidate(A, 0, True, 0.8)]


def test_no_cues_keeps_diameter_order():
    cues = Cues()
    assert not cues.any
    assert [r.entry.id for r in rank(CANDS, cues)] == ["c", "b", "d", "a"]


def test_section_cues_promote_right_cable():
    analyses = {"section": {"n_cores": 3, "cores": [
        {"color": "kahverengi", "compatible_sections": [2.5]}, {"color": "mavi", "compatible_sections": [2.5, 4]},
        {"color": "yeşil-sarı", "compatible_sections": [2.5]}]}}
    cues = Cues.from_analyses(analyses)
    assert cues.core_count == 3 and cues.has_pe_core is True and cues.compatible_sections == (2.5, 4.0)
    r = rank(CANDS, cues)
    assert r[0].entry.id == "a"                    # 3 damar + yeşil-sarı + 2,5 mm²
    assert "3 damar ✓" in r[0].reasons and "yeşil-sarı ✓" in r[0].reasons
    assert r[-1].entry.id == "c"                   # 4 damar → çok düşük


def test_print_cue_dominates():
    cues = Cues.from_analyses({"print": {"info": {"construction": "3x2,5"}, "matches": [{"id": "b", "level": "TAM"}]}})
    r = rank(CANDS, cues)
    assert r[0].entry.id == "b" and "baskı TAM" in r[0].reasons
    assert "baskıyla eşleşmedi" in r[1].reasons


def test_apply_to_record_dict():
    cat = Catalog("t", "1", "", (A, B, C, D))
    cc = {"candidates": [{"id": c.entry.id, "score": c.score} for c in CANDS]}
    out = apply_to_check_dict(cc, cat, Cues(core_count=3, has_pe_core=False))
    assert out["candidates"][0]["id"] == "b" and out["multi_cue"]["core_count"] == 3
    assert apply_to_check_dict(cc, cat, Cues()) is cc
