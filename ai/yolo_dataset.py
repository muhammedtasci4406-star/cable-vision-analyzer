"""YOLO (Ultralytics) eğitim verisi: simülasyon modülünden rastgele sentetik sahneler.

İki veri seti üretilir:

1. **Segmentasyon** (``yolo11n-seg``): sınıflar ``kablo_yan`` (yan görünüşte kablo gövdesi),
   ``kablo_uc`` (uç kesitte dış kılıf), ``damar`` (kesitteki tek damar). Etiket = çokgen.
2. **Sargı sınıflandırma** (``yolo11n-cls``): yan görünüşte, kablo ekseni yatay olacak şekilde
   düzleştirilmiş yüzey yaması; sınıflar ``PLAIN`` + ``WindingClass`` değerleri.

Tüm görüntüler **sentetiktir**. Bu verilerle eğitilen modelin başarımı gerçek kamera başarımı
değildir; gerçek başarım için kullanıcının etiketlediği gerçek kareler gerekir.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from simulation.cable_model import JACKET_COLORS, WIRE_MATERIALS, CableSpec, compose, render_cable, transform_polygons
from simulation.virtual_camera import VirtualCamera

SEG_CLASSES = ["kablo_yan", "kablo_uc", "damar"]
CLS_CLASSES = ["PLAIN", "SPIRAL", "PARALLEL_AXIAL", "PARALLEL_RING", "CROSS_WOUND", "BRAIDED"]
_KIND_OF_CLASS = {"PLAIN": "plain", "SPIRAL": "spiral", "PARALLEL_AXIAL": "axial", "PARALLEL_RING": "ring",
                  "CROSS_WOUND": "cross", "BRAIDED": "braid"}


def random_camera(rng: np.random.Generator, size=(640, 480)) -> VirtualCamera:
    w, h = size
    return VirtualCamera(width=w, height=h, focal_mm=3.6, pixel_um=3.0 * 1280 / w,
                         blur_sigma_px=float(rng.choice([rng.uniform(0.3, 1.5), rng.uniform(1.5, 4.0)], p=[0.7, 0.3])),
                         k1=float(rng.uniform(-0.06, 0.02)), vignette=float(rng.uniform(0, 0.35)),
                         exposure=float(rng.uniform(0.75, 1.2)), read_noise=float(rng.uniform(0.5, 5)),
                         shot_noise=float(rng.uniform(0, 1.2)),
                         jpeg_quality=int(rng.integers(55, 96)) if rng.random() < 0.8 else None)


def random_spec(rng: np.random.Generator, view: str | None = None, winding: str | None = None,
                lighting: str | None = None) -> CableSpec:
    view = view or ("side" if rng.random() < 0.55 else "end")
    D = float(np.exp(rng.uniform(np.log(2.0), np.log(30.0))))
    if view == "side":
        winding = winding or str(rng.choice(["plain", "plain", "spiral", "axial", "ring", "cross", "braid"]))
        lighting = lighting or ("back" if rng.random() < 0.25 else "front")
        if winding in ("spiral", "cross", "braid"):
            a = float(rng.uniform(15, 60))
        else:
            a = {"axial": 0.0, "ring": 90.0}.get(winding, 30.0)
        n = int(rng.integers(12, 60))
        return CableSpec("rastgele", "side", D, lighting=lighting, winding=winding, winding_angle_deg=a, n_wires=n,
                         wire_fraction=float(rng.uniform(0.6, 0.92)),
                         wire_material=str(rng.choice(["bakir", "kalay", "celik"] if winding != "plain"
                                                      else list(WIRE_MATERIALS))),
                         jacket_color=str(rng.choice(list(JACKET_COLORS))),
                         axis_angle_deg=float(rng.uniform(-45, 45) if rng.random() < 0.8 else rng.uniform(-90, 90)))
    nc = int(rng.choice([0, 0, 1, 2, 3, 3, 4, 5]))
    jacket = str(rng.choice(list(JACKET_COLORS)))
    if nc == 0:
        inner = D * float(rng.uniform(0.3, 0.8)) if rng.random() < 0.6 else None
        return CableSpec("rastgele", "end", D, n_cores=0, inner_d_mm=inner, jacket_color=jacket)
    # damarlar kılıfın iç yatağına (0,84·R) sığacak biçimde: rc·(1 + 1/sin(π/n)) ≤ 0,42·D
    if nc > 1:
        cd = 0.84 * D / (1 + 1 / math.sin(math.pi / nc)) * float(rng.uniform(0.85, 0.98))
    else:
        cd = D * float(rng.uniform(0.4, 0.7))
    return CableSpec("rastgele", "end", D, n_cores=nc, core_d_mm=cd, conductor_d_mm=cd * float(rng.uniform(0.45, 0.75)),
                     jacket_color=jacket)


def _distractors(bg: np.ndarray, rng: np.random.Generator, n: int) -> None:
    h, w = bg.shape[:2]
    for _ in range(n):
        col = rng.uniform(20, 240, 3).tolist()
        k = rng.integers(0, 4)
        if k == 0:
            x, y = rng.integers(0, w), rng.integers(0, h)
            cv2.rectangle(bg, (int(x), int(y)), (int(x + rng.integers(10, w // 3)), int(y + rng.integers(10, h // 3))),
                          col, -1, cv2.LINE_AA)
        elif k == 1:
            m = np.zeros((h, w), np.uint8)   # OpenCV 5: putText yalnızca 8 bit
            cv2.putText(m, "".join(rng.choice(list("ABC123XYZ0O-/"), 6)), (int(rng.integers(0, w - 80)),
                        int(rng.integers(20, h))), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.5, 1.5)), 255, 2)
            bg[m > 0] = col
        elif k == 2:   # ince çizgi (kalem, masa kenarı)
            cv2.line(bg, (int(rng.integers(0, w)), int(rng.integers(0, h))), (int(rng.integers(0, w)), int(rng.integers(0, h))),
                     col, int(rng.integers(1, 4)), cv2.LINE_AA)
        else:          # küçük yuvarlak leke / vida başı (kablo DEĞİL)
            cv2.circle(bg, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(3, 14)), col, -1,
                       cv2.LINE_AA)


def _clip_poly(poly: np.ndarray, w: int, h: int) -> np.ndarray | None:
    rect = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    area, inter = cv2.intersectConvexConvex(poly.astype(np.float32), rect)
    if inter is None or area < 25:
        return None
    return inter.reshape(-1, 2)


def seg_sample(seed: int, size=(640, 480)) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    """Bir segmentasyon örneği: (BGR uint8, [(sınıf, çokgen px), ...])."""
    rng = np.random.default_rng(seed)
    cam = random_camera(rng, size)
    w, h = size
    if rng.random() < 0.06:          # kablosuz sahne (yanlış pozitifleri azaltmak için)
        spec = random_spec(rng, "side")
        rc = render_cable(spec, replace(cam, distance_mm=300.0), seed)
        bg = rc.background.copy()
        _distractors(bg, rng, int(rng.integers(2, 8)))
        return cam.apply(bg, rng), []
    for _ in range(10):
        spec = random_spec(rng)
        fill = float(rng.uniform(0.08, 0.55) if spec.view == "side" else rng.uniform(0.12, 0.92))
        z = cam.f_px * spec.outer_d_mm / (fill * h)
        if z <= spec.outer_d_mm:
            continue
        c = replace(cam, distance_mm=z)
        try:
            rc = render_cable(spec, c, seed)
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("örnek üretilemedi")
    _distractors(rc.background, rng, int(rng.integers(0, 5)))
    if spec.view == "side":
        dx, dy, rot = 0.0, float(rng.uniform(-0.3, 0.3) * h), 0.0
    else:
        R = spec.outer_d_mm * c.px_per_mm / 2
        mx, my = max(0.0, w / 2 - R * 0.6), max(0.0, h / 2 - R * 0.6)
        dx, dy, rot = float(rng.uniform(-mx, mx)), float(rng.uniform(-my, my)), float(rng.uniform(0, 360))
    img, M = compose(rc, dx, dy, rot)
    polys = transform_polygons(rc.polygons, M)
    frame = c.apply(img, rng)
    if rng.random() < 0.15:     # canlı analizde gri ROI de verilebilir
        frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    labels: list[tuple[int, np.ndarray]] = []
    for name, lst in polys.items():
        for p in lst:
            q = _clip_poly(p, w, h)
            if q is not None:
                labels.append((SEG_CLASSES.index(name), q))
    return frame, labels


def write_seg_dataset(root: str | Path, n_train: int, n_val: int, seed0: int = 0, size=(640, 480),
                      workers: int = 1, progress=None) -> Path:
    root = Path(root)
    jobs = [("train", seed0 + i) for i in range(n_train)] + [("val", seed0 + 10_000_000 + i) for i in range(n_val)]
    for sp in ("train", "val"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    args = [(str(root), sp, sd, size) for sp, sd in jobs]
    if workers > 1:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            for k, _ in enumerate(pool.imap_unordered(_write_one_seg, args, chunksize=8)):
                if progress and k % 100 == 0:
                    progress(k, len(args))
    else:
        for k, a in enumerate(args):
            _write_one_seg(a)
            if progress and k % 100 == 0:
                progress(k, len(args))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(SEG_CLASSES)), encoding="utf-8")
    return yaml


def _write_one_seg(a):
    root, sp, sd, size = a
    img, labels = seg_sample(sd, size)
    w, h = size
    name = f"sim_{sd:08d}"
    cv2.imwrite(str(Path(root) / "images" / sp / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = []
    for c, p in labels:
        pts = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in np.clip(p, 0, [w - 1, h - 1]))
        lines.append(f"{c} {pts}")
    (Path(root) / "labels" / sp / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
    return name


# ---------------------------------------------------------------------------
# Sargı sınıflandırma yaması
# ---------------------------------------------------------------------------

def straighten_patch(frame: np.ndarray, center: tuple[float, float], axis_deg: float, d_px: float,
                     out: int = 224, length_factor: float = 1.6) -> np.ndarray:
    """Kablo eksenini yatay yapıp çapın ``0.9``'u yüksekliğinde, ``length_factor·D`` uzunluğunda
    yamayı keser ve ``out×out`` boyutuna getirir (sınıflandırıcı girişi)."""
    L = d_px * length_factor
    H = d_px * 0.9
    M = cv2.getRotationMatrix2D(center, axis_deg, 1.0)
    M[0, 2] += L / 2 - center[0]
    M[1, 2] += H / 2 - center[1]
    patch = cv2.warpAffine(frame, M, (max(8, int(L)), max(8, int(H))), flags=cv2.INTER_AREA,
                           borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA)


def cls_sample(seed: int, label: str, size=(640, 480)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cam = random_camera(rng, size)
    for _ in range(10):
        spec = random_spec(rng, "side", _KIND_OF_CLASS[label], "front")
        fill = float(rng.uniform(0.15, 0.6))
        c = replace(cam, distance_mm=cam.f_px * spec.outer_d_mm / (fill * size[1]))
        try:
            rc = render_cable(spec, c, seed)
            break
        except ValueError:
            continue
    img, M = compose(rc)
    frame = c.apply(img, rng)
    d = rc.truth["outer_d_px"] * float(rng.uniform(0.92, 1.08))           # konum/çap tahmini hatası
    cx = size[0] / 2 + float(rng.uniform(-0.1, 0.1)) * d
    cy = size[1] / 2 + float(rng.uniform(-0.08, 0.08)) * d
    ang = spec.axis_angle_deg + float(rng.uniform(-3, 3))
    return straighten_patch(frame, (cx, cy), ang, d)


def write_cls_dataset(root: str | Path, n_per_class_train: int, n_per_class_val: int, seed0: int = 0,
                      workers: int = 1) -> Path:
    root = Path(root)
    jobs = []
    for ci, lab in enumerate(CLS_CLASSES):
        for sp, n, off in (("train", n_per_class_train, 0), ("val", n_per_class_val, 5_000_000)):
            (root / sp / lab).mkdir(parents=True, exist_ok=True)
            jobs += [(str(root), sp, lab, seed0 + off + ci * 100_000 + i) for i in range(n)]
    if workers > 1:
        from multiprocessing import Pool

        with Pool(workers) as pool:
            list(pool.imap_unordered(_write_one_cls, jobs, chunksize=8))
    else:
        for j in jobs:
            _write_one_cls(j)
    return root


def _write_one_cls(a):
    root, sp, lab, sd = a
    img = cls_sample(sd, lab)
    cv2.imwrite(str(Path(root) / sp / lab / f"sim_{sd:08d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
