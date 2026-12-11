"""Öğrenen nesne doğrulayıcı (AI): klasik dedektörün bulduğu her adayın gerçek bir
yuvarlak nesne (kablo kesiti, halka, yüzük, pim) olma olasılığını tahmin eder.

Neden bu tasarım:
* Ek paket gerektirmez (yalnızca NumPy); Windows'ta uygulama içinden saniyeler içinde
  eğitilir. YOLO/ONNX yolu (``ai/learned_detector.py``) isteğe bağlı olarak durur.
* AI çapı **ölçmez**: yalnızca "bu bir nesne mi, yoksa yazı/gölge/parlama/doku mu"
  kararını verir. Çap her zaman klasik alt-piksel kenar ölçümünden gelir.
* Çıktı bir **sınıflandırma skorudur** (0–1); ölçüm belirsizliğiyle karıştırılmaz.

Model: 2 gizli katmanlı küçük çok katmanlı algılayıcı (MLP), Adam ile ikili çapraz
entropi. Girdi: aday başına ``FEATURE_NAMES`` (kenar desteği, kenar düzgünlüğü,
eliptiklik, iç/dış kontrast, açısal tutarlılık, kaynak yöntem sayısı …).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from image_processing.round_detector import (
    Candidate,
    RoundObject,
    generate_candidates,
    gradient_magnitude,
    measure_candidate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from config import DATA_ROOT  # noqa: E402  (v0.17: kurulu sürümde yazılabilir klasör)
BUILTIN_MODEL = Path(__file__).resolve().parent / "builtin" / "round_verifier_synthetic.npz"
USER_MODEL = DATA_ROOT / "models" / "round_verifier_user.npz"

FEATURE_NAMES = (
    "outer_support", "outer_resid_rel", "outer_strength_rel", "ellipse_ratio", "log_radius_rel",
    "has_inner", "inner_support", "inner_ratio", "n_sources", "src_hough", "src_contour", "src_otsu",
    "contrast_rel", "contrast_sign_consistency", "edge_angular_cv", "edge_coverage_quadrants",
    "inside_std_rel", "outside_std_rel", "points_per_circumference",
)


# ---------------------------------------------------------------------------
# Öznitelikler
# ---------------------------------------------------------------------------

def _ring_samples(gray: np.ndarray, cx, cy, a, b, ang_deg, scale: float, n: int = 72) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ca, sa = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    x = a * scale * np.cos(t)
    y = b * scale * np.sin(t)
    mx = (cx + x * ca - y * sa).astype(np.float32)[None, :]
    my = (cy + x * sa + y * ca).astype(np.float32)[None, :]
    return cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def object_features(gray: np.ndarray, grad: np.ndarray, o: RoundObject) -> np.ndarray:
    h, w = gray.shape
    f = o.outer
    r = max(f.major / 2, 1.0)
    cx, cy = f.center
    a, b = f.axes if f.axes != (0.0, 0.0) else (f.major, f.minor)
    a, b = a / 2, b / 2
    g_med = float(np.median(grad)) + 1.0
    g_scale = float(np.percentile(grad, 99)) + 1.0
    inside = _ring_samples(gray, cx, cy, a, b, f.angle_deg, 0.85)
    outside = _ring_samples(gray, cx, cy, a, b, f.angle_deg, 1.15)
    diff = inside - outside
    img_std = float(gray.std()) + 1.0
    contrast = float(np.median(diff))
    sign_cons = float(np.mean(np.sign(diff) == np.sign(contrast))) if contrast != 0 else 0.0
    edge = _ring_samples(grad, cx, cy, a, b, f.angle_deg, 1.0)
    edge_cv = float(edge.std() / (edge.mean() + 1e-3))
    quads = [float(np.mean(edge[k * 18:(k + 1) * 18] > 2 * g_med)) for k in range(4)]
    srcs = "+".join(o.sources)
    feat = [
        f.support,
        f.residual_std / r,
        f.mean_strength / g_scale,
        f.minor / f.major if f.major else 1.0,
        math.log(r / min(h, w)),
        1.0 if o.inner is not None else 0.0,
        o.inner.support if o.inner is not None else 0.0,
        (o.inner.major / f.major) if o.inner is not None else 0.0,
        float(len(srcs.split("+"))),
        1.0 if "HOUGH" in srcs else 0.0,
        1.0 if "KONTUR" in srcs else 0.0,
        1.0 if "ESIK" in srcs else 0.0,
        abs(contrast) / img_std,
        sign_cons,
        edge_cv,
        min(quads),
        float(inside.std()) / img_std,
        float(outside.std()) / img_std,
        len(f.points) / (2 * math.pi * r),
    ]
    return np.asarray(feat, np.float32)


def candidates_with_features(gray: np.ndarray, extra: list[Candidate] | None = None):
    """Tüm ölçülebilen adaylar (bastırma öncesi) ve öznitelikleri."""
    grad = gradient_magnitude(gray)
    out = []
    for i, c in enumerate(generate_candidates(gray, extra)):
        o = measure_candidate(grad, c, i)
        if o is not None:
            out.append((o, object_features(gray, grad, o)))
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class VerifierModel:
    weights: list[np.ndarray]
    mean: np.ndarray
    std: np.ndarray
    meta: dict = field(default_factory=dict)

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(X).astype(np.float32) - self.mean) / self.std
        W1, b1, W2, b2, W3, b3 = self.weights
        h1 = np.maximum(z @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return 1.0 / (1.0 + np.exp(-np.clip((h2 @ W3 + b3)[:, 0], -40, 40)))

    def score(self, gray: np.ndarray, grad: np.ndarray, o: RoundObject) -> float:
        return float(self.predict(object_features(gray, grad, o)[None, :])[0])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, std=self.std, *self.weights,
                 meta=np.array(json.dumps(self.meta, ensure_ascii=False)))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "VerifierModel":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        if tuple(meta.get("features", ())) != FEATURE_NAMES:
            raise ValueError("Model öznitelikleri bu sürümle uyumsuz; modeli yeniden eğitin")
        ws = [d[f"arr_{i}"] for i in range(6)]
        return cls(ws, d["mean"], d["std"], meta)


def train_mlp(X: np.ndarray, y: np.ndarray, hidden=(32, 16), epochs: int = 300, lr: float = 3e-3,
              l2: float = 1e-4, seed: int = 0, sample_weight: np.ndarray | None = None,
              meta: dict | None = None) -> VerifierModel:
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    mean = X.mean(0)
    std = X.std(0) + 1e-6
    Z = (X - mean) / std
    sizes = (Z.shape[1], *hidden, 1)
    W = []
    for i in range(3):
        W.append((rng.normal(0, math.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1]))).astype(np.float32))
        W.append(np.zeros(sizes[i + 1], np.float32))
    # sınıf dengesi
    pos = max(y.sum(), 1.0)
    neg = max(len(y) - y.sum(), 1.0)
    sw = np.where(y > 0.5, len(y) / (2 * pos), len(y) / (2 * neg)).astype(np.float32)
    if sample_weight is not None:
        sw = sw * sample_weight.astype(np.float32)
    m = [np.zeros_like(p) for p in W]
    v = [np.zeros_like(p) for p in W]
    b1, b2, t = 0.9, 0.999, 0
    n = len(Z)
    bs = min(256, n)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for k in range(0, n, bs):
            j = idx[k:k + bs]
            x, yt, wt = Z[j], y[j], sw[j]
            a1 = x @ W[0] + W[1]
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W[2] + W[3]
            h2 = np.maximum(a2, 0)
            p = 1 / (1 + np.exp(-np.clip((h2 @ W[4] + W[5])[:, 0], -40, 40)))
            g = ((p - yt) * wt / len(j))[:, None]
            grads = [None] * 6
            grads[4] = h2.T @ g
            grads[5] = g.sum(0)
            d2 = (g @ W[4].T) * (a2 > 0)
            grads[2] = h1.T @ d2
            grads[3] = d2.sum(0)
            d1 = (d2 @ W[2].T) * (a1 > 0)
            grads[0] = x.T @ d1
            grads[1] = d1.sum(0)
            t += 1
            for i in range(6):
                gi = grads[i] + (l2 * W[i] if i % 2 == 0 else 0)
                m[i] = b1 * m[i] + (1 - b1) * gi
                v[i] = b2 * v[i] + (1 - b2) * gi * gi
                W[i] -= lr * (m[i] / (1 - b1 ** t)) / (np.sqrt(v[i] / (1 - b2 ** t)) + 1e-8)
    meta = dict(meta or {})
    meta.update({"features": list(FEATURE_NAMES), "hidden": list(hidden), "epochs": epochs,
                 "trained_at": _dt.datetime.now().isoformat(timespec="seconds"), "n_train": int(n),
                 "n_pos": int(y.sum())})
    return VerifierModel(W, mean, std, meta)


# ---------------------------------------------------------------------------
# Etiketleme (aday ↔ gerçek nesne eşleştirme)
# ---------------------------------------------------------------------------

def label_candidates(objs: list[RoundObject], gts: list[tuple[float, float, float]],
                     center_tol: float = 0.2, radius_tol: float = 0.15) -> np.ndarray:
    """Aday pozitif: merkezi ve dış yarıçapı bir gerçek nesneyle uyuşuyor.
    Halkanın iç kenarı, damar, gölge vb. negatif sayılır."""
    y = np.zeros(len(objs), np.float32)
    for i, o in enumerate(objs):
        for gx, gy, gr in gts:
            if math.hypot(o.center[0] - gx, o.center[1] - gy) < center_tol * gr and \
                    abs(o.radius - gr) < radius_tol * gr:
                y[i] = 1.0
                break
    return y


def _scene_rows(sd: int):
    from ai.synthetic_scenes import random_scene

    img, gts = random_scene(int(sd))
    pairs = candidates_with_features(img)
    if not pairs:
        return [], [], []
    objs = [p[0] for p in pairs]
    y = label_candidates(objs, [(g.cx, g.cy, g.r) for g in gts])
    return [p[1] for p in pairs], list(y), [int(sd)] * len(pairs)


def build_synthetic_dataset(seeds, progress=None, workers: int = 1):
    X, Y, G = [], [], []
    seeds = list(seeds)
    if workers > 1:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            rows = pool.map(_scene_rows, seeds, chunksize=8)
    else:
        rows = []
        for n, sd in enumerate(seeds):
            rows.append(_scene_rows(sd))
            if progress is not None and n % 20 == 0:
                progress(n, len(seeds))
    for x, y, g in rows:
        X += x
        Y += y
        G += g
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(G)


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------

def classification_metrics(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    pred = p >= threshold
    tp = int(np.sum(pred & (y > 0.5)))
    fp = int(np.sum(pred & (y < 0.5)))
    fn = int(np.sum(~pred & (y > 0.5)))
    tn = int(np.sum(~pred & (y < 0.5)))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    # ROC AUC (sıralama tabanlı)
    pos, neg = p[y > 0.5], p[y < 0.5]
    auc = None
    if len(pos) and len(neg):
        ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
        auc = float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "auc": auc, "n": int(len(y))}


def scene_level_eval(model: "VerifierModel | None", seeds, threshold: float = 0.5) -> dict:
    """Sahne düzeyinde: dedektörün (AI'lı / AI'sız) nesne kesinliği ve duyarlılığı."""
    from ai.synthetic_scenes import random_scene
    from image_processing.round_detector import detect_round_objects

    res = {}
    for name, verifier in (("klasik", None), ("klasik+AI", model)):
        tp = fp = fn = 0
        for sd in seeds:
            img, gts = random_scene(int(sd))
            objs = detect_round_objects(img, verifier=verifier, verifier_threshold=threshold) \
                if verifier is not None else detect_round_objects(img)
            gl = [(g.cx, g.cy, g.r) for g in gts]
            y = label_candidates(objs, gl)
            tp_s = int(y.sum())
            tp += tp_s
            fp += len(objs) - tp_s
            fn += max(0, len(gl) - tp_s)
        res[name] = {"tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / (tp + fp) if tp + fp else None,
                     "recall": tp / (tp + fn) if tp + fn else None}
    return res


def load_active_model(user_model: str | Path | None = None) -> tuple["VerifierModel | None", str]:
    """Kullanıcı modeli varsa o, yoksa yerleşik (sentetik) model."""
    user_model = Path(user_model) if user_model else USER_MODEL
    for path, label in ((user_model, "kullanıcı verisiyle eğitilmiş"), (BUILTIN_MODEL, "yerleşik, sentetik veriyle eğitilmiş")):
        if path.exists():
            try:
                return VerifierModel.load(path), f"{label} ({path.name})"
            except (OSError, ValueError, KeyError) as exc:
                return None, f"Model okunamadı: {path.name} ({exc})"
    return None, "Doğrulayıcı model yok"
