"""Etiketli sentetik sahneler: AI doğrulayıcının başlangıç (ön) eğitimi ve testi için.

Her sahne gerçek değeri bilinen yuvarlak nesneler ve yanıltıcı nesneler içerir:

* yuvarlak (pozitif): dolu kesit (açık/koyu), halka/yüzük (açısal parlaklık, parlama,
  gölge), damarlı kablo kesiti (dış kılıf + içte 2–5 damar), hafif eğik (elips)
* yanıltıcı (negatif): yazı, dikdörtgen/etiket, çizgi, yarım yay ("C"), uzun elips,
  altıgen, gölge lekesi, parlama, kâğıt dokusu, ışık gradyanı

Bu veri GERÇEK kamera görüntüsü değildir. Sentetik veriyle eğitilen model gerçek
görüntülerde daha kötü çalışabilir; uygulamadaki veri toplama + yeniden eğitim akışı
bu yüzden vardır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GroundTruth:
    cx: float
    cy: float
    r: float          # dış yarıçap (büyük eksen / 2), px
    kind: str


def _paper(rng, h, w):
    base = rng.uniform(70, 220)
    img = np.full((h, w), base, np.float32)
    # ışık gradyanı
    gx, gy = rng.uniform(-0.15, 0.15, 2) * base
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img += gx * (xx / w - 0.5) + gy * (yy / h - 0.5)
    # doku
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), rng.uniform(1, 4))
    img += tex * rng.uniform(2, 10)
    return img, base


def _contrast(rng, base):
    """Zemine göre belirgin ama bazen düşük kontrastlı bir gri düzey."""
    delta = rng.uniform(25, 110) * rng.choice([-1, 1])
    v = base + delta
    if v < 5 or v > 250:
        v = base - delta
    return float(np.clip(v, 5, 250))


def _draw_shadow(img, rng, center, axes, angle):
    sh = np.zeros_like(img)
    off = rng.uniform(0.05, 0.25) * max(axes)
    c = (int(center[0] + off), int(center[1] + off))
    cv2.ellipse(sh, c, (int(axes[0]), int(axes[1])), angle, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), max(2.0, 0.15 * max(axes)))
    img *= 1 - rng.uniform(0.2, 0.5) * sh


def _positive(img, rng, base, cx, cy, r, s):
    kind = rng.choice(["disc", "ring", "ring", "cores", "disc_dark"])
    tilt = rng.uniform(0.9, 1.0)
    angle = rng.uniform(0, 180)
    axes = (r * s, r * s * tilt)
    c = (int(cx * s), int(cy * s))
    if rng.random() < 0.6:
        _draw_shadow(img, rng, c, axes, angle)
    a = (int(axes[0]), int(axes[1]))
    if kind in ("disc", "disc_dark"):
        v = _contrast(rng, base)
        cv2.ellipse(img, c, a, angle, 0, 360, v, -1, cv2.LINE_AA)
    elif kind == "ring":
        ratio = rng.uniform(0.6, 0.9)
        band = max(2, int(a[0] * (1 - ratio)))
        mid = (a[0] - band // 2, a[1] - band // 2)
        phase = rng.uniform(0, 360)
        amp = rng.uniform(30, 90)
        for k in range(36):
            a0 = k * 10
            lv = float(np.clip(base + amp * math.cos(math.radians(a0 - phase)) + rng.normal(0, 8), 5, 250))
            cv2.ellipse(img, c, mid, angle, a0, a0 + 11, lv, band, cv2.LINE_AA)
        if rng.random() < 0.5:   # parlama
            g = rng.uniform(0, 2 * math.pi)
            p = (int(c[0] + mid[0] * math.cos(g)), int(c[1] + mid[1] * math.sin(g)))
            cv2.circle(img, p, max(2, band // 3), 250.0, -1, cv2.LINE_AA)
    else:  # damarlı kesit
        sheath = _contrast(rng, base)
        cv2.ellipse(img, c, a, angle, 0, 360, sheath, -1, cv2.LINE_AA)
        n = int(rng.integers(2, 6))
        rc = a[0] * rng.uniform(0.25, 0.38)
        for k in range(n):
            g = 2 * math.pi * k / n + rng.uniform(0, 0.3)
            p = (int(c[0] + 0.45 * a[0] * math.cos(g)), int(c[1] + 0.45 * a[1] * math.sin(g)))
            cv2.circle(img, p, int(rc), float(rng.uniform(20, 240)), -1, cv2.LINE_AA)
            cv2.circle(img, p, int(rc * 0.6), float(rng.uniform(150, 230)), -1, cv2.LINE_AA)
    return GroundTruth(cx, cy, r, kind)


def _distractor(img, rng, base, w, h, s):
    kind = rng.choice(["text", "rect", "line", "arc", "long_ellipse", "hexagon", "blob_shadow", "glare"])
    v = _contrast(rng, base)
    x, y = rng.uniform(0.05, 0.95) * w * s, rng.uniform(0.05, 0.95) * h * s
    size = rng.uniform(15, 0.25 * min(w, h)) * s
    if kind == "text":
        txt = rng.choice(["SAHTE KAMERA", "N2XY 4x16", "0,6/1 kV", "OO8", "HES", "TS IEC 60502", "Q0O"])
        m = np.zeros(img.shape, np.uint8)     # putText yalnızca 8 bit görüntüye çizer
        cv2.putText(m, txt, (int(x * 0.5), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size / (30 * s) + 0.4 * s,
                    255, max(1, int(rng.uniform(1, 3) * s)), cv2.LINE_AA)
        a = m.astype(np.float32) / 255.0
        img *= 1 - a
        img += a * v
    elif kind == "rect":
        cv2.rectangle(img, (int(x), int(y)), (int(x + size), int(y + size * rng.uniform(0.3, 1.2))), v, -1)
    elif kind == "line":
        a = rng.uniform(0, math.pi)
        cv2.line(img, (int(x), int(y)), (int(x + size * 2 * math.cos(a)), int(y + size * 2 * math.sin(a))), v,
                 max(2, int(rng.uniform(2, 12) * s)), cv2.LINE_AA)
    elif kind == "arc":
        a0 = rng.uniform(0, 360)
        cv2.ellipse(img, (int(x), int(y)), (int(size / 2), int(size / 2)), 0, a0, a0 + rng.uniform(90, 200), v,
                    max(2, int(rng.uniform(2, 8) * s)), cv2.LINE_AA)
    elif kind == "long_ellipse":
        cv2.ellipse(img, (int(x), int(y)), (int(size / 2), int(size / 2 * rng.uniform(0.2, 0.6))),
                    rng.uniform(0, 180), 0, 360, v, -1, cv2.LINE_AA)
    elif kind == "hexagon":
        pts = np.array([[x + size / 2 * math.cos(math.pi / 3 * k), y + size / 2 * math.sin(math.pi / 3 * k)]
                        for k in range(6)], np.int32)
        cv2.fillPoly(img, [pts], v, cv2.LINE_AA)
    elif kind == "blob_shadow":
        _draw_shadow(img, rng, (int(x), int(y)), (size / 2, size / 2 * rng.uniform(0.5, 1)), rng.uniform(0, 180))
    else:
        cv2.circle(img, (int(x), int(y)), max(2, int(size / 8)), 250.0, -1, cv2.LINE_AA)


def random_scene(seed: int, width: int = 640, height: int = 480, supersample: int = 2,
                 max_objects: int = 3) -> tuple[np.ndarray, list[GroundTruth]]:
    rng = np.random.default_rng(seed)
    s = supersample
    img, base = _paper(rng, height * s, width * s)
    gts: list[GroundTruth] = []
    for _ in range(int(rng.integers(1, 5))):
        _distractor(img, rng, base, width, height, s)
    for _ in range(int(rng.integers(0, max_objects + 1))):
        r = rng.uniform(18, 0.3 * min(width, height))
        for _try in range(20):
            cx, cy = rng.uniform(r + 5, width - r - 5), rng.uniform(r + 5, height - r - 5)
            if all(math.hypot(cx - g.cx, cy - g.cy) > r + g.r + 10 for g in gts):
                gts.append(_positive(img, rng, base, cx, cy, r, s))
                break
    out = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.6))
    out += rng.normal(0, rng.uniform(1, 5), out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:   # JPEG sıkıştırma izi (USB kameralar MJPEG gönderir)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out, gts
