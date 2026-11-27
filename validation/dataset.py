"""Gerçek numune doğrulama veri seti: numuneler, referans ölçümler, görüntüler, sistem sonuçları.

Dosyalar (UTF-8, ';' ayraçlı CSV; şablonlar ``validation/sablonlar/``):
* ``numuneler.csv``        — her FİZİKSEL kablo parçası bir satır (numune_id benzersiz)
* ``referans_olcumler.csv`` — kumpas/mikrometre ölçümleri (aynı nicelik için tekrarlar ayrı satır)
* ``goruntuler.csv``       — her görüntü hangi numuneden, hangi görünüşte, hangi oturumda
* ``sistem_sonuclari.csv`` — yazılımın her görüntü için verdiği sonuç

Veri sızıntısını önlemek için eğitim/test bölmesi görüntü değil **numune** düzeyinde yapılır.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

QUANTITIES = ("dis_cap", "damar_cap", "damar_sayisi")


class ValidationDataError(ValueError):
    pass


@dataclass(frozen=True)
class Sample:
    sample_id: str
    true_product_id: str | None        # katalog kaydı; katalogda yoksa boş
    family: str
    manufacturer: str
    in_catalog: bool
    notes: str = ""


@dataclass(frozen=True)
class ReferenceMeasurement:
    sample_id: str
    quantity: str                      # dis_cap / damar_cap / damar_sayisi
    value: float
    instrument: str                    # kumpas / mikrometre / sayim / ...
    resolution: float | None
    repeat: int
    operator: str = ""
    core_index: int | None = None      # damar_cap için hangi damar


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    sample_id: str
    path: str
    view: str                          # YAN / KESIT
    session: str                       # aynı koşullarda çekim grubu (tekrarlanabilirlik)
    position: str = ""


@dataclass(frozen=True)
class SystemResult:
    image_id: str
    outer_diameter_mm: float | None
    core_count: int | None
    core_diameters_mm: tuple[float, ...]
    top_product_id: str | None
    top_score: float | None
    top_family: str | None = None


@dataclass
class ValidationSet:
    samples: dict[str, Sample] = field(default_factory=dict)
    references: list[ReferenceMeasurement] = field(default_factory=list)
    images: dict[str, ImageRecord] = field(default_factory=dict)
    results: dict[str, SystemResult] = field(default_factory=dict)

    def reference_mean(self, sample_id: str, quantity: str, core_index: int | None = None) -> float | None:
        vals = [r.value for r in self.references if r.sample_id == sample_id and r.quantity == quantity
                and (core_index is None or r.core_index == core_index)]
        return sum(vals) / len(vals) if vals else None

    def validate(self) -> list[str]:
        problems = []
        for r in self.references:
            if r.sample_id not in self.samples:
                problems.append(f"Referans ölçüm bilinmeyen numuneye ait: {r.sample_id}")
            if r.quantity not in QUANTITIES:
                problems.append(f"Bilinmeyen nicelik: {r.quantity}")
        for im in self.images.values():
            if im.sample_id not in self.samples:
                problems.append(f"Görüntü {im.image_id} bilinmeyen numuneye ait: {im.sample_id}")
        for res in self.results.values():
            if res.image_id not in self.images:
                problems.append(f"Sonuç bilinmeyen görüntüye ait: {res.image_id}")
        for s in self.samples.values():
            if self.reference_mean(s.sample_id, "dis_cap") is None:
                problems.append(f"Numune {s.sample_id} için dış çap referans ölçümü yok")
        return problems


# ---- CSV okuma ---------------------------------------------------------------

def _rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return list(csv.DictReader(lines, delimiter=";"))


def _f(s: str | None) -> float | None:
    s = (s or "").strip().replace(",", ".")
    return float(s) if s else None


def _b(s: str | None) -> bool:
    return (s or "").strip().lower() in ("evet", "1", "true", "e")


def load_validation_set(folder: str | Path) -> ValidationSet:
    folder = Path(folder)
    vs = ValidationSet()
    for r in _rows(folder / "numuneler.csv"):
        sid = r["numune_id"].strip()
        if sid in vs.samples:
            raise ValidationDataError(f"Yinelenen numune_id: {sid}")
        vs.samples[sid] = Sample(sid, (r.get("katalog_id") or "").strip() or None, r.get("aile", "").strip(),
                                 r.get("uretici", "").strip(), _b(r.get("katalogda_var"))
                                 if r.get("katalogda_var") else bool((r.get("katalog_id") or "").strip()),
                                 r.get("notlar", ""))
    for r in _rows(folder / "referans_olcumler.csv"):
        ci = (r.get("damar_no") or "").strip()
        vs.references.append(ReferenceMeasurement(
            r["numune_id"].strip(), r["nicelik"].strip(), _f(r["deger"]), r.get("alet", "").strip(),
            _f(r.get("cozunurluk")), int(r.get("tekrar") or 1), r.get("olcen", "").strip(),
            int(ci) if ci else None))
    for r in _rows(folder / "goruntuler.csv"):
        iid = r["goruntu_id"].strip()
        vs.images[iid] = ImageRecord(iid, r["numune_id"].strip(), r.get("dosya", "").strip(),
                                     r.get("gorunus", "YAN").strip().upper(), r.get("oturum", "").strip(),
                                     r.get("konum", "").strip())
    for r in _rows(folder / "sistem_sonuclari.csv"):
        cd = tuple(_f(x) for x in (r.get("damar_caplari_mm") or "").split("|") if x.strip())
        cc = (r.get("damar_sayisi") or "").strip()
        vs.results[r["goruntu_id"].strip()] = SystemResult(
            r["goruntu_id"].strip(), _f(r.get("dis_cap_mm")), int(cc) if cc else None, cd,
            (r.get("en_iyi_katalog_id") or "").strip() or None, _f(r.get("en_iyi_skor")),
            (r.get("en_iyi_aile") or "").strip() or None)
    return vs


# ---- numune düzeyinde bölme ---------------------------------------------------

def split_by_sample(vs: ValidationSet, test_fraction: float = 0.3, seed: int = 0,
                    stratify_by_family: bool = True) -> tuple[set[str], set[str]]:
    """Numuneleri eğitim/test gruplarına ayırır. Bir numunenin TÜM görüntüleri aynı gruptadır.

    ``stratify_by_family``: her aileden numunelerin yaklaşık aynı oranı teste ayrılır
    (bir ailenin tek numunesi varsa eğitimde kalır ve raporda belirtilir).
    """
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for s in vs.samples.values():
        groups.setdefault(s.family if stratify_by_family else "_", []).append(s.sample_id)
    train, test = set(), set()
    for _, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = int(round(len(ids) * test_fraction)) if len(ids) > 1 else 0
        test.update(ids[:n_test])
        train.update(ids[n_test:])
    return train, test


def check_no_leakage(vs: ValidationSet, train: set[str], test: set[str]) -> list[str]:
    problems = []
    if train & test:
        problems.append(f"Aynı numune iki grupta: {sorted(train & test)}")
    for im in vs.images.values():
        if im.sample_id not in train and im.sample_id not in test:
            problems.append(f"Görüntü {im.image_id} hiçbir gruba atanmadı")
    return problems
