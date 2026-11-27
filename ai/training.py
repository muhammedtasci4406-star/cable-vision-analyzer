"""AI doğrulayıcı için veri hazırlama, eğitim ve değerlendirme (Qt'den bağımsız).

Kullanıcı veri seti (uygulamadaki "Etiketle ve veri setine ekle" ile oluşur)::

    dataset/round_objects/
        images/<ad>.png
        labels/<ad>.txt     YOLO biçimi: "0 cx cy w h" (normalize) — onaylanmış nesneler
        labels/<ad>.json    {"sample_id": "...", "session": "...", "rejected": [[x,y,w,h], ...]}

Değerlendirme kuralları:
* Sentetik test sahneleri eğitim sahnelerinden farklı tohumlardan üretilir.
* Kullanıcı görüntüleri **numune** (sample_id) düzeyinde bölünür; numune bilgisi yoksa
  görüntü düzeyinde bölünür ve raporda "sızıntı riski" uyarısı yazılır.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ai.verifier import (
    FEATURE_NAMES,
    PROJECT_ROOT,
    VerifierModel,
    build_synthetic_dataset,
    candidates_with_features,
    classification_metrics,
    label_candidates,
    scene_level_eval,
    train_mlp,
)

REAL_RING = PROJECT_ROOT / "tests" / "data" / "yuzuk_kucuk.png"
TEST_SEED_OFFSET = 1_000_000
SYNTH_CACHE = Path(__file__).resolve().parent / "builtin" / "synthetic_features.npz"


def load_user_dataset(folder: str | Path):
    """Kullanıcı görüntülerinden (aday öznitelikleri, etiketler, grup) üretir."""
    folder = Path(folder)
    X, Y, groups, n_images = [], [], [], 0
    for img_path in sorted((folder / "images").glob("*.png")):
        lab = folder / "labels" / f"{img_path.stem}.txt"
        if not lab.exists():
            continue
        data = np.fromfile(str(img_path), np.uint8)
        gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape
        gts = []
        for line in lab.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = map(float, parts)
                gts.append((cx * w, cy * h, max(bw * w, bh * h) / 2))
        meta_path = folder / "labels" / f"{img_path.stem}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        group = meta.get("sample_id") or f"goruntu:{img_path.stem}"
        pairs = candidates_with_features(gray)
        if not pairs:
            continue
        n_images += 1
        objs = [p[0] for p in pairs]
        X += [p[1] for p in pairs]
        Y += list(label_candidates(objs, gts))
        groups += [group] * len(pairs)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(groups), n_images


def split_groups(groups: np.ndarray, test_fraction: float = 0.3, seed: int = 0) -> np.ndarray:
    """Grup (numune) düzeyinde test maskesi."""
    uniq = sorted(set(groups.tolist()))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    n_test = int(round(len(uniq) * test_fraction)) if len(uniq) > 1 else 0
    test = set(uniq[:n_test])
    return np.array([g in test for g in groups.tolist()], bool)


def real_ring_check(model: VerifierModel, threshold: float = 0.5) -> dict:
    """Kullanıcının gerçek yüzük karesi (tek gerçek örnek): AI açıkken yüzük hâlâ
    bulunuyor mu ve dış çapı değişiyor mu? (elle ölçülen ≈ 87 px)"""
    from image_processing.round_detector import detect_round_objects

    if not REAL_RING.exists():
        return {"note": "gerçek yüzük karesi yok"}
    gray = cv2.imread(str(REAL_RING), cv2.IMREAD_GRAYSCALE)
    base = detect_round_objects(gray)
    ai = detect_round_objects(gray, verifier=model, verifier_threshold=threshold)
    return {"classic_found": len(base), "classic_diameter_px": base[0].outer_d.value if base else None,
            "ai_found": len(ai), "ai_diameter_px": ai[0].outer_d.value if ai else None,
            "ai_score": ai[0].ai_score if ai else None, "reference_diameter_px": 87.0}


def load_synthetic_cache():
    if not SYNTH_CACHE.exists():
        return None
    try:
        d = np.load(SYNTH_CACHE, allow_pickle=False)
        if tuple(json.loads(str(d["features"]))) != FEATURE_NAMES:
            return None
        return d["Xs"], d["Ys"], d["Xt"], d["Yt"], [int(x) for x in d["test_seeds"]]
    except (OSError, KeyError, ValueError):
        return None


def train_and_evaluate(out_path: str | Path, user_dir: str | Path | None = None, n_scenes: int = 1200,
                       n_test_scenes: int = 300, seed: int = 0,
                       progress: Callable[[str], None] | None = None, use_cache: bool = True,
                       save_cache: bool = False, workers: int = 1, scene_eval: int = 150) -> dict:
    say = progress or (lambda m: None)
    test_seeds = list(range(TEST_SEED_OFFSET + seed, TEST_SEED_OFFSET + seed + n_test_scenes))
    cached = load_synthetic_cache() if use_cache else None
    if cached is not None:
        say("Hazır sentetik öznitelikler kullanılıyor (ai/builtin/synthetic_features.npz).")
        Xs, Ys, Xt, Yt, test_seeds = cached
    else:
        say(f"Sentetik eğitim verisi üretiliyor ({n_scenes} sahne)…")
        Xs, Ys, _ = build_synthetic_dataset(range(seed, seed + n_scenes),
                                            progress=lambda i, n: say(f"  sahne {i}/{n}"), workers=workers)
        say(f"Sentetik test verisi üretiliyor ({n_test_scenes} ayrı sahne)…")
        Xt, Yt, _ = build_synthetic_dataset(test_seeds, workers=workers)
        if save_cache:
            np.savez_compressed(SYNTH_CACHE, Xs=Xs, Ys=Ys, Xt=Xt, Yt=Yt, test_seeds=np.asarray(test_seeds),
                                features=np.array(json.dumps(list(FEATURE_NAMES))))

    report: dict = {"synthetic": {"train_candidates": int(len(Ys)), "train_positive": int(Ys.sum()),
                                  "test_candidates": int(len(Yt)), "test_positive": int(Yt.sum())}}
    X, Y, W = Xs, Ys, np.ones(len(Ys), np.float32)
    Xu_test = Yu_test = None
    if user_dir is not None and Path(user_dir).exists():
        say("Kullanıcı veri seti okunuyor…")
        Xu, Yu, Gu, n_img = load_user_dataset(user_dir)
        info = {"images": n_img, "candidates": int(len(Yu)), "positive": int(Yu.sum()),
                "groups": len(set(Gu.tolist()))}
        if len(Yu):
            test_mask = split_groups(Gu, 0.3, seed)
            if all(str(g).startswith("goruntu:") for g in Gu.tolist()):
                info["warning"] = ("Görüntülerde numune bilgisi yok; bölme görüntü düzeyinde yapıldı. "
                                   "Aynı kablonun görüntüleri hem eğitimde hem testte olabilir (sızıntı riski).")
            X = np.vstack([X, Xu[~test_mask]])
            Y = np.concatenate([Y, Yu[~test_mask]])
            W = np.concatenate([W, np.full(int((~test_mask).sum()), 3.0, np.float32)])  # gerçek veri ağır basar
            Xu_test, Yu_test = Xu[test_mask], Yu[test_mask]
            info.update({"train_groups": len(set(Gu[~test_mask].tolist())),
                         "test_groups": len(set(Gu[test_mask].tolist()))})
        report["user"] = info

    say(f"Model eğitiliyor ({len(Y)} aday)…")
    model = train_mlp(X, Y, seed=seed, sample_weight=W,
                      meta={"source": "sentetik" + ("+kullanıcı" if "user" in report else "")})
    say("Değerlendiriliyor…")
    report["synthetic"]["candidate_metrics"] = classification_metrics(model.predict(Xt), Yt)
    if scene_eval:
        report["synthetic"]["scene_level"] = scene_level_eval(model, test_seeds[:scene_eval])
    if Xu_test is not None and len(Yu_test):
        report["user"]["test_metrics"] = classification_metrics(model.predict(Xu_test), Yu_test)
    elif "user" in report:
        report["user"]["test_metrics"] = None
        report["user"].setdefault("warning", "Test için yeterli numune grubu yok (en az 2 numune gerekir).")
    report["real_ring"] = real_ring_check(model)
    model.meta["report"] = _jsonable(report)
    model.save(out_path)
    report["model_path"] = str(out_path)
    say(f"Model kaydedildi: {out_path}")
    return _jsonable(report)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ---------------------------------------------------------------------------
# Uygulamadaki etiketleme akışı
# ---------------------------------------------------------------------------

def propose_labels(gray: np.ndarray, model: VerifierModel | None = None, threshold: float = 0.5,
                   max_objects: int = 12) -> list[dict]:
    """Etiketleme için aday listesi: klasik dedektörün bütün adayları (AI filtresiz) ve AI skoru.

    ``accept`` yalnızca öneridir; kullanıcı her adayı onaylar veya reddeder."""
    from image_processing.round_detector import detect_round_objects, gradient_magnitude

    grad = gradient_magnitude(gray)
    out = []
    for o in detect_round_objects(gray, max_objects=max_objects, grad=grad):
        score = model.score(gray, grad, o) if model is not None else None
        (cx, cy), r = o.outer.center, o.outer.major / 2
        out.append({"bbox_xywh": [cx - r, cy - r, 2 * r, 2 * r], "center": [cx, cy], "diameter_px": o.outer.major,
                    "inner": o.inner is not None, "ai_score": score, "sources": list(o.sources),
                    "accept": bool(score is None or score >= threshold)})
    return out


def save_labeled_sample(dataset_dir: str | Path, image: np.ndarray, accepted: list[list[float]],
                        rejected: list[list[float]], stem: str, sample_id: str | None = None,
                        session: str | None = None) -> tuple[Path, Path]:
    """Onaylı kutular YOLO .txt, reddedilenler ve numune bilgisi .json olarak yazılır."""
    from ai.learned_detector import save_yolo_sample

    img_path, lab_path = save_yolo_sample(dataset_dir, image, accepted, stem)
    meta = {"sample_id": sample_id, "session": session, "rejected": [list(map(float, b)) for b in rejected],
            "n_accepted": len(accepted)}
    lab_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return img_path, lab_path


def dataset_summary(dataset_dir: str | Path) -> dict:
    d = Path(dataset_dir)
    imgs = sorted((d / "images").glob("*.png")) if (d / "images").exists() else []
    n_obj, groups, no_group = 0, set(), 0
    for p in imgs:
        lab = d / "labels" / f"{p.stem}.txt"
        if lab.exists():
            n_obj += sum(1 for ln in lab.read_text(encoding="utf-8").splitlines() if ln.strip())
        meta = d / "labels" / f"{p.stem}.json"
        sid = None
        if meta.exists():
            try:
                sid = json.loads(meta.read_text(encoding="utf-8")).get("sample_id")
            except ValueError:
                pass
        if sid:
            groups.add(sid)
        else:
            no_group += 1
    return {"images": len(imgs), "objects": n_obj, "samples": len(groups), "images_without_sample": no_group}
