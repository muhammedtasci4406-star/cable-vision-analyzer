"""Ölçüm çekirdeği önce / sonra karşılaştırması (CVA 1.0).

Bilinen geometriyle (alt-piksel doğrulukta, süper örneklemeyle) üretilen sentetik görüntülerde v0.17 yöntemi
(%50 eşik + Kåsa çember) ile yeni çekirdek (ESF kenar + geometrik LM çember + RANSAC + eğrilik düzeltmesi)
karşılaştırılır. Hata = ölçülen − gerçek (px). **Sentetik görüntüdür; gerçek kamera doğruluğu değildir.**

Kullanım:
    python -m tools.benchmark_measurement_core              # tablo (Markdown) yazdırır
    python -m tools.benchmark_measurement_core --tohum 10   # her senaryoda 10 tekrar
    python -m tools.benchmark_measurement_core --md rapor.md
"""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cross_section.analysis as xs  # noqa: E402
import image_processing.live_diameter as ld  # noqa: E402
from image_processing.live_diameter import Roi, analyze_frame  # noqa: E402

# ---------------------------------------------------------------- sentetik görüntüler


def _supersample(fn, h: int, w: int, ss: int = 8) -> np.ndarray:
    yy, xx = np.mgrid[0:h * ss, 0:w * ss]
    xx = (xx + 0.5) / ss - 0.5
    yy = (yy + 0.5) / ss - 0.5
    return fn(xx, yy).astype(np.float64).reshape(h, ss, w, ss).mean(axis=(1, 3))


def _finish(img: np.ndarray, sigma: float, noise: float, ramp: float, seed: int) -> np.ndarray:
    if sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    if ramp:
        img = img + ramp * (np.arange(w)[None, :] - w / 2) / w
    img = img + np.random.default_rng(seed).normal(0.0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_disk(r: float, sigma: float, noise: float = 1.5, ramp: float = 0.0, seed: int = 0,
                fg: float = 40.0, bg: float = 215.0) -> tuple[np.ndarray, float]:
    """Arka ışıkta koyu uç kesit (disk). Dönüş: (BGR görüntü, gerçek çap px)."""
    size = int(2 * r * 1.6 + 60)
    c = size / 2 + 0.37
    m = _supersample(lambda x, y: (x - c) ** 2 + (y - c + 0.21) ** 2 <= r * r, size, size)
    img = _finish(bg + (fg - bg) * m, sigma, noise, ramp, seed)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 2 * r


def render_band(d: float, sigma: float, noise: float = 1.5, ramp: float = 0.0, seed: int = 0,
                angle_deg: float = 3.0, fg: float = 40.0, bg: float = 215.0) -> tuple[np.ndarray, float]:
    """Arka ışıkta yan görünüş (çerçeveyi geçen bant). Dönüş: (BGR, gerçek çap px)."""
    h, w = int(d * 3 + 80), int(d * 5 + 120)
    t = math.radians(angle_deg)
    nx, ny = -math.sin(t), math.cos(t)
    cx, cy = w / 2 + 0.31, h / 2 + 0.17
    m = _supersample(lambda x, y: np.abs((x - cx) * nx + (y - cy) * ny) <= d / 2, h, w)
    img = _finish(bg + (fg - bg) * m, sigma, noise, ramp, seed)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), d


def render_section(core_r: float, cond_ratio: float, sigma: float, noise: float = 1.5, seed: int = 0
                   ) -> tuple[np.ndarray, float, float, float]:
    """3 damarlı kesit: açık zemin, gri kılıf, renkli (gri tonlu) yalıtım, parlak iletken.

    Dönüş: (BGR, dış çap px, damar çapı px, iletken çapı px)."""
    R_c = core_r * (1 + 2 / math.sqrt(3)) * 1.04            # 3 damarı saran iç boşluk
    R_out = R_c + max(4.0, 0.25 * core_r)
    size = int(2 * R_out * 1.5 + 60)
    c = size / 2 + 0.37
    rc = core_r * 2 / math.sqrt(3) * 1.04
    centres = [(c + rc * math.cos(a), c + 0.21 + rc * math.sin(a)) for a in (math.pi / 2, math.pi / 2 + 2.094,
                                                                            math.pi / 2 + 4.189)]
    cond_r = cond_ratio * core_r

    def scene(x, y):
        v = np.full(x.shape, 225.0)
        v = np.where((x - c) ** 2 + (y - c - 0.21) ** 2 <= R_out ** 2, 70.0, v)       # kılıf
        v = np.where((x - c) ** 2 + (y - c - 0.21) ** 2 <= R_c ** 2, 120.0, v)        # dolgu
        for (px, py), lev in zip(centres, (35.0, 95.0, 150.0)):
            v = np.where((x - px) ** 2 + (y - py) ** 2 <= core_r ** 2, lev, v)          # yalıtım
            v = np.where((x - px) ** 2 + (y - py) ** 2 <= cond_r ** 2, 245.0, v)        # iletken
        return v

    img = _finish(_supersample(scene, size, size, ss=6), sigma, noise, 0.0, seed)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 2 * R_out, 2 * core_r, 2 * cond_r


# ---------------------------------------------------------------- yöntem seçimi


@contextmanager
def method(new: bool):
    """new=False → v0.17 davranışı (ESF yok, Kåsa, eğrilik düzeltmesi yok)."""
    old_flag, old_ref = ld.USE_ESF_EDGES, xs._refine_circle
    ld.USE_ESF_EDGES = new
    if not new:
        xs._refine_circle = lambda *a, **k: None
    try:
        yield
    finally:
        ld.USE_ESF_EDGES, xs._refine_circle = old_flag, old_ref


def _live_diameter(img: np.ndarray) -> float | None:
    h, w = img.shape[:2]
    res = analyze_frame(img, Roi(0, 0, w, h))
    return res.diameter_px.value if res.diameter_px is not None else None


# ---------------------------------------------------------------- senaryolar


@dataclass(frozen=True)
class Row:
    scenario: str
    quantity: str
    truth_px: float
    old_err: float | None
    old_std: float | None
    new_err: float | None
    new_std: float | None

    def md(self) -> str:
        def f(v, s):
            return "—" if v is None else f"{v:+.3f} ± {s:.3f}"
        rel = "" if self.new_err is None or self.old_err is None else \
            f"{100 * self.old_err / self.truth_px:+.2f}% → {100 * self.new_err / self.truth_px:+.2f}%"
        return f"| {self.scenario} | {self.quantity} | {self.truth_px:.1f} | {f(self.old_err, self.old_std)} | " \
               f"{f(self.new_err, self.new_std)} | {rel} |"


def _agg(vals: list[float | None]) -> tuple[float | None, float | None]:
    v = [x for x in vals if x is not None]
    if len(v) < max(1, len(vals) // 2):
        return None, None
    return float(np.mean(v)), float(np.std(v))


LIVE_ROUND = (
    ("Uç kesit R=40 px, σ=1", dict(r=40.3, sigma=1.0)),
    ("Uç kesit R=40 px, σ=4 (bulanık webcam)", dict(r=40.3, sigma=4.0)),
    ("Uç kesit R=15 px, σ=3 (küçük)", dict(r=15.3, sigma=3.0)),
    ("Uç kesit R=40 px, σ=3, ışık eğimi", dict(r=40.3, sigma=3.0, ramp=60.0)),
    ("Uç kesit R=40 px, σ=3, gürültü 6", dict(r=40.3, sigma=3.0, noise=6.0)),
)
LIVE_SIDE = (
    ("Yan görünüş D=60 px, σ=1.5", dict(d=60.4, sigma=1.5)),
    ("Yan görünüş D=60 px, σ=4", dict(d=60.4, sigma=4.0)),
    ("Yan görünüş D=60 px, σ=3, ışık eğimi", dict(d=60.4, sigma=3.0, ramp=80.0)),
)
SECTION = (
    ("Kesit damar R=30 px, σ=2", dict(core_r=30.2, cond_ratio=0.6, sigma=2.0)),
    ("Kesit damar R=30 px, σ=4", dict(core_r=30.2, cond_ratio=0.6, sigma=4.0)),
)


def run(seeds: int = 5) -> list[Row]:
    rows: list[Row] = []
    for name, kw in LIVE_ROUND:
        errs = {False: [], True: []}
        truth = 0.0
        for sd in range(seeds):
            img, truth = render_disk(seed=sd, **kw)
            for new in (False, True):
                with method(new):
                    d = _live_diameter(img)
                errs[new].append(None if d is None else d - truth)
        rows.append(Row(name, "dış çap", truth, *_agg(errs[False]), *_agg(errs[True])))
    for name, kw in LIVE_SIDE:
        errs = {False: [], True: []}
        for sd in range(seeds):
            img, truth = render_band(seed=sd, **kw)
            for new in (False, True):
                with method(new):
                    d = _live_diameter(img)
                errs[new].append(None if d is None else d - truth)
        rows.append(Row(name, "dış çap", truth, *_agg(errs[False]), *_agg(errs[True])))
    for name, kw in SECTION:
        e = {(q, new): [] for q in ("dış çap", "damar çapı", "iletken çapı") for new in (False, True)}
        truths = {}
        for sd in range(seeds):
            img, t_od, t_core, t_cond = render_section(seed=sd, **kw)
            truths = {"dış çap": t_od, "damar çapı": t_core, "iletken çapı": t_cond}
            for new in (False, True):
                with method(new):
                    res = xs.analyze_cross_section(img, expected_cores=3)
                od = res.outer_diameter_px if res.outer_diameter is not None else None
                e[("dış çap", new)].append(None if od is None else od - t_od)
                for c in res.cores:
                    if c.core_diameter.value is not None and c.core_diameter.method != xs.ESTIMATED_CORE_METHOD:
                        e[("damar çapı", new)].append(c.core_diameter.value - t_core)
                    if c.conductor_diameter.value is not None:
                        e[("iletken çapı", new)].append(c.conductor_diameter.value - t_cond)
        for q in ("dış çap", "damar çapı", "iletken çapı"):
            rows.append(Row(name, q, truths[q], *_agg(e[(q, False)]), *_agg(e[(q, True)])))
    return rows


def to_markdown(rows: list[Row], seeds: int) -> str:
    head = ["| Senaryo | Büyüklük | Gerçek (px) | v0.17: hata (px) | Yeni çekirdek: hata (px) | Bağıl hata |",
            "|---|---|---:|---:|---:|---|"]
    return "\n".join(
        [f"Sentetik karşılaştırma ({seeds} tekrar/senaryo; hata = ölçülen − gerçek, ortalama ± std). "
         "Gerçek kamera doğruluğu DEĞİLDİR.", "", *head, *(r.md() for r in rows)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tohum", type=int, default=5, help="senaryo başına tekrar")
    ap.add_argument("--md", type=Path, default=None, help="Markdown çıktısı")
    a = ap.parse_args(argv)
    text = to_markdown(run(a.tohum), a.tohum)
    print(text)
    if a.md:
        a.md.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
