"""Veri seti kalite kontrolü (Aşama 4.2).

Kontroller (kullanıcı listesi): bozuk görüntü, tekrar eden görüntü (birebir + algısal), yanlış etiket,
boş anotasyon, sınıf dağılımı, eğitim/test sızıntısı (numune + oturum + yakın-kopya), çözünürlük,
eksik metadata. Ek: sentetik/harici görüntünün test bölümünde olması (gerçek başarımı geçersiz kılar).

Görüntüler tek tek okunur (RAM'e toplu yüklenmez). Sonuç ``QcReport``; ERROR varsa veri seti eğitime
uygun sayılmaz. Hiçbir dosya değiştirilmez.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dataset_tools.manifest import IMAGE_EXTS, SOURCES, iter_image_files, read_image, read_rows, sha256_file
from dataset_tools.tasks import TASKS, get_task

ERROR, WARN, INFO = "HATA", "UYARI", "BILGI"


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str
    path: str
    message: str


@dataclass
class QcReport:
    root: str
    issues: list[Issue] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, code: str, severity: str, path: str, message: str) -> None:
        self.issues.append(Issue(code, severity, path, message))

    def count(self, severity: str) -> int:
        return sum(1 for i in self.issues if i.severity == severity)

    @property
    def ok_for_training(self) -> bool:
        return self.count(ERROR) == 0

    def by_code(self) -> dict[str, int]:
        return dict(Counter(i.code for i in self.issues))

    def as_dict(self) -> dict:
        return {"root": self.root, "ok_for_training": self.ok_for_training,
                "counts": {s: self.count(s) for s in (ERROR, WARN, INFO)}, "by_code": self.by_code(),
                "stats": self.stats, "issues": [i.__dict__ for i in self.issues]}

    def summary_tr(self, max_lines: int = 60) -> str:
        lines = [f"Veri seti kalite kontrolü: {self.root}",
                 f"Hata {self.count(ERROR)}, uyarı {self.count(WARN)}, bilgi {self.count(INFO)} — "
                 + ("eğitime uygun" if self.ok_for_training else "EĞİTİME UYGUN DEĞİL (önce hataları giderin)")]
        st = self.stats
        if st:
            lines.append(f"Görüntü: {st.get('images', 0)} (kaynak: {st.get('by_source', {})}); "
                         f"numune: {st.get('samples', 0)}, oturum: {st.get('sessions', 0)}")
            for t, dist in st.get("class_distribution", {}).items():
                lines.append(f"Sınıf dağılımı [{t}]: {dist}")
        groups: dict[str, list[Issue]] = defaultdict(list)
        for i in self.issues:
            groups[i.code].append(i)
        order = {ERROR: 0, WARN: 1, INFO: 2}
        shown = 0
        for code, items in sorted(groups.items(), key=lambda kv: (order[kv[1][0].severity], kv[0])):
            lines.append(f"[{items[0].severity}] {code}: {len(items)} adet")
            for i in items[:3]:
                if shown >= max_lines:
                    break
                lines.append(f"    {i.path}: {i.message}")
                shown += 1
            if len(items) > 3:
                lines.append(f"    … ({len(items) - 3} tane daha; tam liste JSON raporunda)")
        return "\n".join(lines)


def dhash(img: np.ndarray, size: int = 8) -> int:
    """Fark (difference) hash: küçük ölçek/sıkıştırma/parlaklık değişiminde kararlı 64 bit özet."""
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).reshape(-1)
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(hashes: list[tuple[str, int]], max_bits: int) -> list[tuple[str, str]]:
    """Algısal özeti en çok ``max_bits`` farklı çiftler (vektörize; binlerce görüntüde saniyeler)."""
    if len(hashes) < 2:
        return []
    h = np.array([v for _, v in hashes], np.uint64)
    out = []
    for i in range(len(h) - 1):
        x = h[i + 1:] ^ h[i]
        if hasattr(np, "bitwise_count"):                     # NumPy ≥ 2.0
            d = np.bitwise_count(x)
        else:                                                # NumPy 1.26
            d = np.array([int(v).bit_count() for v in x])
        for j in np.nonzero(d <= max_bits)[0]:
            out.append((hashes[i][0], hashes[i + 1 + int(j)][0]))
    return out


# ------------------------------------------------------------------ etiket kontrolleri

def check_yolo_label(path: Path, task_name: str) -> list[tuple[str, str, str]]:
    """Tek YOLO etiket dosyası. Dönüş: (kod, önem, mesaj) listesi; boş dosya ayrıca raporlanır."""
    task = get_task(task_name)
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [("ETIKET_OKUNAMADI", ERROR, str(exc))]
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [("BOS_ANOTASYON", WARN, "etiket dosyası boş (negatif örnek mi? bilinçliyse sorun değil)")]
    for n, ln in enumerate(lines, 1):
        parts = ln.split()
        try:
            cid = int(parts[0])
            vals = np.array([float(v) for v in parts[1:]])
        except ValueError:
            out.append(("ETIKET_BICIM", ERROR, f"satır {n}: sayı olmayan değer"))
            continue
        if not 0 <= cid < len(task.classes):
            out.append(("ETIKET_SINIF", ERROR, f"satır {n}: sınıf {cid} görevde yok (0–{len(task.classes) - 1})"))
        if vals.size == 0 or not np.all(np.isfinite(vals)) or vals.min() < 0 or vals.max() > 1:
            out.append(("ETIKET_KOORDINAT", ERROR, f"satır {n}: koordinatlar 0–1 aralığında değil"))
            continue
        if task.kind == "detect":
            if vals.size != 4:
                out.append(("ETIKET_BICIM", ERROR, f"satır {n}: tespit satırı 5 değer olmalı"))
            elif vals[2] <= 0 or vals[3] <= 0:
                out.append(("ETIKET_ALAN", ERROR, f"satır {n}: kutu alanı sıfır"))
        elif task.kind == "segment":
            if vals.size < 6 or vals.size % 2:
                out.append(("ETIKET_BICIM", ERROR, f"satır {n}: poligon en az 3 nokta (6 değer) ve çift sayı olmalı"))
            else:
                p = vals.reshape(-1, 2)
                area = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
                if area < 1e-6:
                    out.append(("ETIKET_ALAN", ERROR, f"satır {n}: poligon alanı ~0"))
    return out


def _label_classes(path: Path) -> list[int]:
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                out.append(int(ln.split()[0]))
            except ValueError:
                pass
    return out


# ------------------------------------------------------------------ ana kontrol

def run_qc(root: str | Path, min_side_px: int = 480, near_dup_bits: int = 4, min_per_class: int = 20,
           split_file: str | Path | None = None) -> QcReport:
    root = Path(root)
    rep = QcReport(str(root))
    if not root.exists():
        rep.add("KLASOR_YOK", ERROR, str(root), "veri seti klasörü yok (python -m tools.dataset_init)")
        return rep
    rows = read_rows(root / "metadata" / "images.csv")
    by_file = {}
    for r in rows:
        if r.get("dosya") in by_file:
            rep.add("MANIFEST_TEKRAR", ERROR, r["dosya"], "manifestte iki kez kayıtlı")
        by_file[r.get("dosya", "")] = r
    ids = Counter(r.get("goruntu_id", "") for r in rows)
    for gid, n in ids.items():
        if gid and n > 1:
            rep.add("MANIFEST_TEKRAR", ERROR, gid, f"goruntu_id {n} kez kullanılmış")

    files = iter_image_files(root)
    rel_files = {p.relative_to(root).as_posix(): p for p in files}
    if not rel_files:
        rep.add("VERI_YOK", ERROR, str(root), "hiç görüntü yok: boş veri seti eğitime uygun sayılmaz")

    # --- 8. eksik metadata
    for rel in rel_files:
        if rel not in by_file:
            rep.add("METADATA_YOK", ERROR, rel, "metadata/images.csv'de kaydı yok (tools.dataset_qc --kaydet)")
    for rel, r in by_file.items():
        if rel and rel not in rel_files:
            rep.add("DOSYA_YOK", ERROR, rel, "manifestte var, diskte yok")
        src = r.get("kaynak", "")
        if src not in SOURCES:
            rep.add("KAYNAK_GECERSIZ", ERROR, rel, f"kaynak '{src}' geçersiz ({'/'.join(SOURCES)})")
        if src == "GERCEK":
            if not r.get("numune_id"):
                rep.add("NUMUNE_YOK", ERROR, rel, "gerçek görüntüde numune_id zorunlu (sızıntısız bölme için)")
            if not r.get("oturum"):
                rep.add("OTURUM_YOK", WARN, rel, "oturum boş: aynı çekim oturumu bölmede birlikte tutulamaz")
        if src == "HARICI" and (not r.get("lisans") or not r.get("kaynak_url")):
            rep.add("LISANS_YOK", ERROR, rel, "harici görüntüde lisans ve kaynak_url zorunlu")
        if r.get("gorev") and r["gorev"] not in TASKS:
            rep.add("GOREV_GECERSIZ", ERROR, rel, f"görev '{r['gorev']}' tanımlı değil")
        elif r.get("gorev") and TASKS[r["gorev"]].kind == "classify" and r.get("etiket"):
            if TASKS[r["gorev"]].class_id(r["etiket"]) is None:
                rep.add("ETIKET_SINIF", ERROR, rel, f"etiket '{r['etiket']}' {r['gorev']} görevinde yok")

    # --- 1. bozuk, 2. tekrar, 7. çözünürlük (tek tek okunur)
    sha_seen: dict[str, str] = {}
    hashes: list[tuple[str, int]] = []
    exact_pairs: list[tuple[str, str]] = []
    sizes = Counter()
    for rel, p in rel_files.items():
        if p.stat().st_size == 0:
            rep.add("BOZUK_GORUNTU", ERROR, rel, "dosya boş (0 bayt)")
            continue
        img = read_image(p)
        if img is None:
            rep.add("BOZUK_GORUNTU", ERROR, rel, "görüntü çözülemedi")
            continue
        h, w = img.shape[:2]
        sizes[f"{w}x{h}"] += 1
        if min(h, w) < min_side_px:
            rep.add("DUSUK_COZUNURLUK", WARN, rel, f"{w}×{h}: kısa kenar < {min_side_px} px")
        r = by_file.get(rel)
        if r and r.get("genislik") and r.get("yukseklik") and (r["genislik"], r["yukseklik"]) != (str(w), str(h)):
            rep.add("BOYUT_UYUSMAZ", WARN, rel, f"manifest {r['genislik']}×{r['yukseklik']}, dosya {w}×{h}")
        sha = sha256_file(p)
        if r and r.get("sha256") and r["sha256"] != sha:
            rep.add("SHA_UYUSMAZ", WARN, rel, "dosya manifest kaydından sonra değişmiş")
        if sha in sha_seen:
            rep.add("TEKRAR_BIREBIR", ERROR, rel, f"{sha_seen[sha]} ile birebir aynı")
            exact_pairs.append((sha_seen[sha], rel))
        else:
            sha_seen[sha] = rel
            hashes.append((rel, dhash(img)))
        del img
    near_pairs = near_duplicate_pairs(hashes, near_dup_bits)
    for a, b in near_pairs:
        rep.add("TEKRAR_YAKIN", INFO, a, f"{b} ile çok benzer (algısal özet farkı ≤ {near_dup_bits} bit)")

    # --- 3/4. etiketler (annotated/labels/<görev>/)
    lab_root = root / "annotated" / "labels"
    img_dir = root / "annotated" / "images"
    ann_stems = {p.stem for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS} if img_dir.exists() else set()
    dist: dict[str, dict[str, int]] = {}
    if lab_root.exists():
        for tdir in sorted(d for d in lab_root.iterdir() if d.is_dir()):
            if tdir.name not in TASKS:
                rep.add("GOREV_GECERSIZ", ERROR, tdir.relative_to(root).as_posix(), "tanımsız görev klasörü")
                continue
            task = get_task(tdir.name)
            cnt = Counter()
            stems = set()
            for lab in sorted(tdir.glob("*.txt")):
                if lab.name == "classes.txt":
                    continue
                stems.add(lab.stem)
                relp = lab.relative_to(root).as_posix()
                for code, sev, msg in check_yolo_label(lab, task.name):
                    rep.add(code, sev, relp, msg)
                for c in _label_classes(lab):
                    if 0 <= c < len(task.classes):
                        cnt[task.classes[c]] += 1
                if lab.stem not in ann_stems:
                    rep.add("GORUNTU_YOK", ERROR, relp, "etiketin görüntüsü annotated/images içinde yok")
            for s in sorted(ann_stems - stems):
                rep.add("ETIKET_YOK", WARN, f"annotated/images/{s}", f"{task.name} etiketi yok")
            dist[task.name] = {c: cnt.get(c, 0) for c in task.classes}
    # sınıflandırma dağılımı (manifestten)
    cls_cnt: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("gorev") in TASKS and TASKS[r["gorev"]].kind == "classify" and r.get("etiket"):
            cls_cnt[r["gorev"]][r["etiket"]] += 1
    for t, c in cls_cnt.items():
        dist[t] = {k: c.get(k, 0) for k in TASKS[t].classes}

    # --- 5. sınıf dağılımı
    for t, d in dist.items():
        present = {k: v for k, v in d.items() if v > 0}
        for k, v in present.items():
            if v < min_per_class:
                rep.add("AZ_ORNEK", WARN, t, f"{k}: {v} örnek (< {min_per_class})")
        if len(present) >= 2 and max(present.values()) > 10 * min(present.values()):
            rep.add("DENGESIZ", WARN, t, f"en çok/en az sınıf oranı > 10: {present}")
        missing = [k for k, v in d.items() if v == 0]
        if missing and present:
            rep.add("SINIF_ORNEKSIZ", INFO, t, f"örneği olmayan sınıflar: {', '.join(missing)}")

    # --- 6. sızıntı
    split_path = Path(split_file) if split_file else root / "metadata" / "split.csv"
    split = {r.get("numune_id", "").strip(): r.get("bolum", "").strip().lower() for r in read_rows(split_path)}
    if split:
        sess_parts: dict[str, set[str]] = defaultdict(set)
        part_of_file = {}
        for rel, r in by_file.items():
            sid = r.get("numune_id", "")
            part = split.get(sid)
            if r.get("kaynak") == "GERCEK" and sid and part is None:
                rep.add("BOLUMSUZ_NUMUNE", WARN, rel, f"numune {sid} split.csv'de yok")
            if part:
                part_of_file[rel] = part
                if r.get("oturum"):
                    sess_parts[r["oturum"]].add(part)
                if part == "test" and r.get("kaynak") in ("SENTETIK", "HARICI"):
                    rep.add("TESTTE_GERCEK_DISI", ERROR, rel,
                            f"{r['kaynak']} görüntü test bölümünde: gerçek başarım ölçümü geçersiz olur")
        for sess, parts in sess_parts.items():
            if len(parts) > 1:
                rep.add("SIZINTI_OTURUM", WARN, sess, f"aynı oturum birden çok bölümde: {sorted(parts)}")
        for a, b in near_pairs + exact_pairs:
            pa, pb = part_of_file.get(a), part_of_file.get(b)
            if pa and pb and pa != pb:
                rep.add("SIZINTI_YAKIN_KOPYA", ERROR, a, f"{b} ile neredeyse aynı ama farklı bölümde ({pa}/{pb})")
    else:
        rep.add("BOLME_YOK", INFO, "metadata/split.csv", "bölme dosyası yok; sızıntı kontrolü yalnızca bölme sonrası yapılır")

    rep.stats = {
        "images": len(rel_files), "manifest_rows": len(rows),
        "by_source": dict(Counter(r.get("kaynak", "") for r in rows)),
        "samples": len({r.get("numune_id") for r in rows if r.get("numune_id")}),
        "sessions": len({r.get("oturum") for r in rows if r.get("oturum")}),
        "resolutions": dict(sizes.most_common(10)), "class_distribution": dist,
        "exact_duplicates": sum(1 for i in rep.issues if i.code == "TEKRAR_BIREBIR"),
        "near_duplicate_pairs": len(near_pairs),
    }
    return rep


def write_report(rep: QcReport, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    j = out / "qc_raporu.json"
    t = out / "qc_raporu.txt"
    j.write_text(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    t.write_text(rep.summary_tr(max_lines=10_000) + "\n\nTüm satırlar:\n" + "\n".join(
        f"[{i.severity}] {i.code} {i.path}: {i.message}" for i in rep.issues), encoding="utf-8")
    return j, t
