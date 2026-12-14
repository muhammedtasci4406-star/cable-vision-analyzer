"""Sentetik kalibrasyon görüntüleri: düzlemsel bir tahtanın iğne deliği + mercek bozulmalı kamerada görünüşü.

Testler ve kalibrasyon yazılımının doğrulanması içindir; GERÇEK kamera doğruluğu göstermez. Qt içe aktarmaz.
"""

from __future__ import annotations

import cv2
import numpy as np


def render_plane_view(texture: np.ndarray, px_per_mm: float, margin_mm: float, K: np.ndarray, D: np.ndarray,
                      rvec, tvec, size: tuple[int, int] = (1280, 720), background: int = 128,
                      supersample: int = 4) -> np.ndarray:
    """``texture`` (tahta görüntüsü; piksel (u, v) ↔ mm (u/px_per_mm − margin, v/px_per_mm − margin)) z = 0
    düzleminde; kamera pozu (rvec, tvec, mm). Ters eşlemeyle (her kamera pikseli için ışın–düzlem kesişimi)
    çizilir; mercek bozulması ``D`` uygulanır. ``supersample`` kat çözünürlükte çizilip alan ortalamasıyla
    küçültülür (keskin kenarların piksel içi konumu gri düzeye yansır; aksi halde köşeler piksele kilitlenir)."""
    if supersample > 1:
        ss = int(supersample)
        Ks = np.array(K, np.float64).copy()
        Ks[0, 0] *= ss
        Ks[1, 1] *= ss
        Ks[0, 2] = (Ks[0, 2] + 0.5) * ss - 0.5
        Ks[1, 2] = (Ks[1, 2] + 0.5) * ss - 0.5
        big = render_plane_view(texture, px_per_mm, margin_mm, Ks, D, rvec, tvec, (size[0] * ss, size[1] * ss),
                                background, supersample=1)
        return cv2.resize(big, size, interpolation=cv2.INTER_AREA)
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K, D).reshape(-1, 2)
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
    t = np.asarray(tvec, np.float64).reshape(3)
    Rt = R.T
    c = -Rt @ t
    dirs = (Rt @ np.column_stack([und, np.ones(len(und))]).T).T
    lam = -c[2] / dirs[:, 2]
    P = c + dirs * lam[:, None]
    # doku pikseli i, [i, i+1) aralığını kaplar → merkezi (i + 0,5) / px_per_mm; remap piksel merkezini i'de alır
    u = ((P[:, 0] + margin_mm) * px_per_mm - 0.5).reshape(h, w).astype(np.float32)
    v = ((P[:, 1] + margin_mm) * px_per_mm - 0.5).reshape(h, w).astype(np.float32)
    out = cv2.remap(texture, u, v, cv2.INTER_LINEAR,   # remap INTER_AREA desteklemez (en yakın komşuya düşer)
                    borderMode=cv2.BORDER_CONSTANT, borderValue=background)
    return out


def project(points_mm: np.ndarray, K: np.ndarray, D: np.ndarray, rvec, tvec) -> np.ndarray:
    p = np.asarray(points_mm, np.float64).reshape(-1, 2)
    obj = np.column_stack([p, np.zeros(len(p))])
    img, _ = cv2.projectPoints(obj, np.asarray(rvec, np.float64), np.asarray(tvec, np.float64), K, D)
    return img.reshape(-1, 2)
