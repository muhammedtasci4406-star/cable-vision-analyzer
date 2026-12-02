"""Model değerlendirme metrikleri (yalnızca NumPy).

Sınıflandırma: karışıklık matrisi, sınıf başına precision/recall/F1, makro ortalamalar, accuracy;
"karar verilmedi" (UNKNOWN / reddedilen) tahminler ayrı sayılır — accuracy'e doğru sayılmaz, kapsama
(coverage) ayrıca raporlanır.
Segmentasyon: sınıf başına IoU ve Dice (piksel maskeleri).
Regresyon/ölçüm: MAE, RMSE, ortalama sapma (bias), en büyük mutlak hata.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Satır = gerçek, sütun = tahmin. Sınıf listesinde olmayan tahmin (ör. UNKNOWN) son sütundadır."""
    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    cm = np.zeros((n, n + 1), np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        if t not in idx:
            raise ValueError(f"Gerçek etiket sınıf listesinde yok: {t}")
        cm[idx[t], idx.get(p, n)] += 1
    return cm


def _safe_div(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def classification_report(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred, classes)
    n = len(classes)
    per = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        f1 = None if p is None or r is None or (p + r) == 0 else 2 * p * r / (p + r)
        per[c] = {"precision": p, "recall": r, "f1": f1, "support": int(cm[i, :].sum())}
    total = int(cm.sum())
    decided = int(cm[:, :n].sum())
    correct = int(np.trace(cm[:, :n]))
    present = [c for c in classes if per[c]["support"] > 0]

    def macro(k):
        vals = [per[c][k] for c in present if per[c][k] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "classes": list(classes), "confusion_matrix": cm.tolist(), "confusion_columns": list(classes) + ["KARARSIZ"],
        "per_class": per, "accuracy": _safe_div(correct, total),
        "accuracy_on_decided": _safe_div(correct, decided), "coverage": _safe_div(decided, total),
        "macro_precision": macro("precision"), "macro_recall": macro("recall"), "macro_f1": macro("f1"),
        "n": total,
    }


def iou_dice(gt: np.ndarray, pred: np.ndarray, classes: Sequence[int]) -> dict:
    """Etiket maskeleri (aynı boyut, tamsayı sınıf). Gerçekte ve tahminde hiç olmayan sınıf: None."""
    if gt.shape != pred.shape:
        raise ValueError(f"Maske boyutları farklı: {gt.shape} vs {pred.shape}")
    out = {}
    for c in classes:
        g, p = gt == c, pred == c
        inter = int(np.logical_and(g, p).sum())
        union = int(np.logical_or(g, p).sum())
        s = int(g.sum() + p.sum())
        out[int(c)] = {"iou": _safe_div(inter, union), "dice": _safe_div(2 * inter, s)}
    vals = [v["iou"] for v in out.values() if v["iou"] is not None]
    dv = [v["dice"] for v in out.values() if v["dice"] is not None]
    return {"per_class": out, "mean_iou": float(np.mean(vals)) if vals else None,
            "mean_dice": float(np.mean(dv)) if dv else None}


def regression_report(y_true: Sequence[float], y_pred: Sequence[float]) -> dict:
    """Ölçülemeyen (None/NaN) tahminler hataya katılmaz, ayrıca sayılır (0 olarak yazılmaz)."""
    t = np.asarray(y_true, np.float64)
    p = np.array([np.nan if v is None else v for v in y_pred], np.float64)
    if t.shape != p.shape:
        raise ValueError("Gerçek ve tahmin sayısı farklı")
    ok = np.isfinite(t) & np.isfinite(p)
    e = p[ok] - t[ok]
    n = int(ok.sum())
    return {"n": n, "n_missing": int(len(t) - n),
            "mae": float(np.mean(np.abs(e))) if n else None,
            "rmse": float(math.sqrt(np.mean(e ** 2))) if n else None,
            "bias": float(np.mean(e)) if n else None,
            "max_abs_error": float(np.max(np.abs(e))) if n else None}
