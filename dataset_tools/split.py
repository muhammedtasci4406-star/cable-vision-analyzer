"""Grup bazlı eğitim/test bölmesi — projedeki TEK bölme uygulaması.

Aynı fiziksel numunenin (ve istenirse aynı çekim oturumunun) bütün görüntüleri aynı gruba düşer;
görüntü düzeyinde rastgele bölme veri sızıntısı yaratır (kullanıcı kuralı, 02.12.2026).

``validation.dataset.split_by_sample`` ve ``ai.training.split_groups`` bu modüle yönlendirilir;
aynı tohumla eski sonuçları birebir üretir (geriye uyum testi: ``tests/unit/test_v11_dataset_tools.py``).
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from pathlib import Path

from dataset_tools.manifest import read_rows, write_rows


def merge_by_session(sample_sessions: Iterable[tuple[str, str]]) -> dict[str, str]:
    """(numune, oturum) çiftlerinden birleşik bölme birimi üretir (union-find).

    Aynı oturumda çekilen numuneler tek birim olur: bölmede birlikte hareket ederler.
    Dönüş: numune → birim adı (birimin alfabetik en küçük numunesi). Oturumu boş olan
    çiftler yalnızca numunenin kendisini temsil eder.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    samples = set()
    for sample, session in sample_sessions:
        samples.add(sample)
        find("N:" + sample)
        if session:
            union("N:" + sample, "O:" + session)
    comp: dict[str, list[str]] = {}
    for s in samples:
        comp.setdefault(find("N:" + s), []).append(s)
    out = {}
    for members in comp.values():
        name = min(members)
        for m in members:
            out[m] = name
    return out


def group_split(group_ids: Iterable[str], test_fraction: float = 0.3, seed: int = 0,
                strata: Mapping[str, str] | None = None) -> tuple[set[str], set[str]]:
    """Grupları eğitim/test kümelerine ayırır.

    ``strata``: grup → katman (ör. kablo ailesi). Her katmandan yaklaşık ``test_fraction`` oranı
    teste ayrılır; tek gruplu katman eğitimde kalır. ``None`` → tek katman.
    """
    if not 0.0 <= test_fraction < 1.0:
        raise ValueError("test_fraction 0 ile 1 arasında olmalı")
    rng = random.Random(seed)
    buckets: dict[str, list[str]] = {}
    for g in set(group_ids):
        buckets.setdefault(strata.get(g, "") if strata is not None else "_", []).append(g)
    train: set[str] = set()
    test: set[str] = set()
    for _, ids in sorted(buckets.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = int(round(len(ids) * test_fraction)) if len(ids) > 1 else 0
        test.update(ids[:n_test])
        train.update(ids[n_test:])
    return train, test


def split_records(records: Iterable[Mapping[str, str]], test_fraction: float = 0.3, seed: int = 0,
                  by_session: bool = True, stratify_key: str | None = None,
                  sample_key: str = "numune_id", session_key: str = "oturum") -> tuple[set[str], set[str]]:
    """Manifest satırlarından numune düzeyinde bölme. Dönüş: (eğitim numuneleri, test numuneleri).

    ``by_session=True``: aynı oturumu paylaşan numuneler birlikte bölünür (daha katı).
    Numunesi boş satırlar bölmeye alınamaz → ``ValueError`` (sızıntıyı önlemek için).
    """
    rows = list(records)
    missing = [r for r in rows if not (r.get(sample_key) or "").strip()]
    if missing:
        raise ValueError(f"{len(missing)} görüntünün {sample_key} alanı boş; numunesiz görüntü bölünemez")
    pairs = [((r[sample_key]).strip(), (r.get(session_key) or "").strip() if by_session else "") for r in rows]
    unit_of = merge_by_session(pairs)
    strata = None
    if stratify_key:
        strata = {}
        for r in rows:
            strata.setdefault(unit_of[r[sample_key].strip()], (r.get(stratify_key) or "").strip())
    tr_u, te_u = group_split(set(unit_of.values()), test_fraction, seed, strata)
    train = {s for s, u in unit_of.items() if u in tr_u}
    test = {s for s, u in unit_of.items() if u in te_u}
    return train, test


def write_split_file(root: Path, test_fraction: float, seed: int, by_session: bool, overwrite: bool) -> Path:
    """Yalnız GERCEK kayıtlardan numune (+oturum) düzeyinde eğitim/test bölmesi yazar: metadata/split.csv."""
    target = Path(root) / "metadata" / "split.csv"
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} var; değiştirmek için --uzerine-yaz (önceki bölmeyle eğitilmiş "
                              "modellerin test seti değişir)")
    rows = [r for r in read_rows(Path(root) / "metadata" / "images.csv") if r.get("kaynak") == "GERCEK"]
    samples = {r["numune_id"]: r.get("aile", "") for r in read_rows(Path(root) / "metadata" / "numuneler.csv")}
    for r in rows:
        r["aile"] = samples.get(r.get("numune_id", ""), "")
    train, test = split_records(rows, test_fraction, seed, by_session=by_session, stratify_key="aile")
    out = [{"numune_id": s, "bolum": "egitim"} for s in sorted(train)] + \
          [{"numune_id": s, "bolum": "test"} for s in sorted(test)]
    write_rows(target, out, ("numune_id", "bolum"))
    return target
