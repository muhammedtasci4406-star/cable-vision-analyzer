"""Küçük, tek sınıflı yuvarlak nesne dedektörü: eğitim ve ONNX'e aktarma (v0.9).

Neden YOLOv8 değil: ultralytics + önceden eğitilmiş ağırlıklar indirilemeyen/CPU'lu ortamlarda
eğitim saatler sürer ve 6 MB'lık model gerekir. Bu görev tek sınıflı ve basittir (görüntüde
"yuvarlak nesne nerede?"); ~0,3 M parametreli bir ağ yeterlidir, CPU'da dakikalar içinde eğitilir
ve OpenCV ``dnn`` ile ek paket olmadan çalışır.

Çıktı biçimi YOLOv8 ile aynıdır: (1, 5, N) = [cx, cy, w, h, skor] (giriş pikseli, kare yeniden
boyutlama, letterbox yok). Böylece ``ai.learned_detector.LearnedRoundDetector`` ve ileride
ultralytics ile eğitilecek bir YOLO modeli aynı kodla çalışır.

Görev ayrımı değişmedi: model yalnızca **aday önerir**; çap klasik alt-piksel kenar ölçümüyle
hesaplanır ve ölçülemeyen öneri atılır.

Eğitim verisi:
* sentetik sahneler (``ai.synthetic_scenes`` + ``cross_section.synthetic.render_realistic_section``),
  her seferinde yeniden üretilir (aşırı öğrenme yok);
* varsa kullanıcının etiketlediği gerçek kareler (``dataset/round_objects``, YOLO biçimi) — eğitim
  karışımının ``real_fraction`` kadarı bunlardan seçilir.

Bu modül ``torch`` gerektirir (yalnızca eğitim için). Uygulamanın çalışması için gerekmez.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

INPUT_SIZE = 320
LEVELS = ((8, 20.0), (16, 44.0), (32, 96.0), (64, 210.0))     # (adım, çapa boyutu px) INPUT_SIZE'da
FORMAT_VERSION = 1


# --------------------------------------------------------------------------- veri

def _box_from_gt(g) -> list[float]:
    return [g.cx - g.r, g.cy - g.r, 2 * g.r, 2 * g.r]


def synthetic_sample(seed: int) -> tuple[np.ndarray, list[list[float]]]:
    """(BGR görüntü, [x, y, w, h] kutular) — orijinal boyutta."""
    rng = np.random.default_rng(seed)
    kind = rng.random()
    if kind < 0.62:
        from ai.synthetic_scenes import random_scene

        w, h = (640, 480) if rng.random() < 0.6 else (640, 360)
        g, gts = random_scene(seed, width=w, height=h, max_objects=3, supersample=1)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32)
        img *= rng.uniform(0.8, 1.2, 3)               # renk tonu
        img = np.clip(img, 0, 255).astype(np.uint8)
        return img, [_box_from_gt(x) for x in gts]
    if kind < 0.9:
        from cross_section.synthetic import render_realistic_section

        W, H = 640, 360
        n = int(rng.choice([1, 2, 3, 3, 4, 5]))
        od = float(rng.uniform(40, 330))
        off = (float(rng.uniform(-(W / 2 - od / 2 - 2), W / 2 - od / 2 - 2)),
               float(rng.uniform(-(H / 2 - od / 2 - 2), H / 2 - od / 2 - 2)))
        bg = tuple(float(v) for v in rng.uniform(40, 220, 3))
        jacket = tuple(float(v) for v in (rng.uniform(20, 230, 1).repeat(3) + rng.uniform(-10, 10, 3)))
        img, t = render_realistic_section(
            n_cores=n, outer_d=od, width=W, height=H, core_ratio=float(rng.uniform(0.22, 0.36)),
            colors=str(rng.choice(["3G", "3x"])), jacket=jacket, background=bg,
            blur_sigma=float(rng.uniform(0.5, 3.0)), noise=float(rng.uniform(2, 6)), seed=int(seed % 100000),
            center_offset=off, solid_conductor=bool(rng.random() < 0.5), envelope_shadow=float(rng.choice([0, 0.5])))
        return img, [[t.cx - od / 2, t.cy - od / 2, od, od]]
    # yan görünüş kablo (negatif: yuvarlak değil) + bazen küçük yuvarlak
    W, H = 640, 360
    img = np.zeros((H, W, 3), np.float32)
    img[:] = rng.uniform(40, 220, 3)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), rng.uniform(1, 6))
    img += tex[..., None] * rng.uniform(3, 20)
    width = rng.uniform(20, 150)
    a = math.radians(rng.uniform(-40, 40))
    c = np.array([W / 2 + rng.uniform(-100, 100), H / 2 + rng.uniform(-60, 60)])
    u = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-u[1], u[0]])
    pts = np.array([c - 900 * u + width / 2 * nrm, c + 900 * u + width / 2 * nrm,
                    c + 900 * u - width / 2 * nrm, c - 900 * u - width / 2 * nrm], np.int32)
    cv2.fillPoly(img, [pts], rng.uniform(10, 240, 3).tolist(), cv2.LINE_AA)
    boxes = []
    if rng.random() < 0.4:
        r = rng.uniform(12, 60)
        cx, cy = rng.uniform(r, W - r), rng.uniform(r, H - r)
        cv2.circle(img, (int(cx), int(cy)), int(r), rng.uniform(10, 240, 3).tolist(), -1, cv2.LINE_AA)
        boxes.append([cx - r, cy - r, 2 * r, 2 * r])
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 2.5)) + rng.normal(0, rng.uniform(1, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), boxes


def load_user_dataset(dataset_dir: str | Path) -> list[tuple[Path, Path]]:
    d = Path(dataset_dir)
    out = []
    if not (d / "images").exists():
        return out
    for p in sorted((d / "images").glob("*.png")):
        lab = d / "labels" / f"{p.stem}.txt"
        if lab.exists():
            out.append((p, lab))
    return out


def read_user_sample(img_path: Path, lab_path: Path) -> tuple[np.ndarray, list[list[float]]]:
    from core.image_io import load_image

    img = load_image(img_path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    boxes = []
    for ln in lab_path.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) == 5:
            cx, cy, bw, bh = (float(v) for v in p[1:])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])
    return img, boxes


def to_input(img_bgr: np.ndarray, boxes: list[list[float]], size: int = INPUT_SIZE):
    """Kare yeniden boyutlama (OpenCV blobFromImage ile aynı) → RGB float [0,1], kutular ölçeklenir."""
    h, w = img_bgr.shape[:2]
    sx, sy = size / w, size / h
    x = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 255.0
    b = [[bx * sx, by * sy, bw * sx, bh * sy] for bx, by, bw, bh in boxes]
    return np.ascontiguousarray(x.transpose(2, 0, 1)), b


def augment(img: np.ndarray, boxes: list[list[float]], rng: np.random.Generator):
    h, w = img.shape[:2]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        boxes = [[w - x - bw, y, bw, bh] for x, y, bw, bh in boxes]
    if rng.random() < 0.3:
        img = img[::-1]
        boxes = [[x, h - y - bh, bw, bh] for x, y, bw, bh in boxes]
    if rng.random() < 0.5:   # parlaklık/kontrast
        a, b = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:   # JPEG
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 95))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(img), boxes


# --------------------------------------------------------------------------- ağ

def build_model():
    import torch
    from torch import nn

    def cbr(ci, co, s=1, k=3):
        return nn.Sequential(nn.Conv2d(ci, co, k, s, k // 2, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    class RoundNet(nn.Module):
        def __init__(self, size: int = INPUT_SIZE):
            super().__init__()
            self.stem = nn.Sequential(cbr(3, 16, 2), cbr(16, 24, 2), cbr(24, 24))          # /4
            self.b8 = nn.Sequential(cbr(24, 48, 2), cbr(48, 48))                             # /8
            self.b16 = nn.Sequential(cbr(48, 64, 2), cbr(64, 64))                            # /16
            self.b32 = nn.Sequential(cbr(64, 96, 2), cbr(96, 96))                            # /32
            self.b64 = nn.Sequential(cbr(96, 128, 2), cbr(128, 128))                         # /64
            self.heads = nn.ModuleList([nn.Conv2d(c, 5, 1) for c in (48, 64, 96, 128)])
            for hd in self.heads:
                nn.init.constant_(hd.bias, 0.0)
                with torch.no_grad():
                    hd.bias[0] = -4.0
            grids, strides, anchors = [], [], []
            for stride, anchor in LEVELS:
                n = size // stride
                gy, gx = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
                grids.append(torch.stack([gx, gy], 0).reshape(2, -1).float())
                strides.append(torch.full((1, n * n), float(stride)))
                anchors.append(torch.full((1, n * n), float(anchor)))
            self.register_buffer("grid", torch.cat(grids, 1))       # (2, N)
            self.register_buffer("stride", torch.cat(strides, 1))   # (1, N)
            self.register_buffer("anchor", torch.cat(anchors, 1))   # (1, N)

        def raw(self, x):
            x = self.stem(x)
            f8 = self.b8(x)
            f16 = self.b16(f8)
            f32 = self.b32(f16)
            f64 = self.b64(f32)
            outs = [h(f).flatten(2) for h, f in zip(self.heads, (f8, f16, f32, f64))]
            return torch.cat(outs, 2)          # (B, 5, N): obj, dx, dy, tw, th

        def decode(self, r):
            s = torch.sigmoid(r)
            xy = (s[:, 1:3] * 2.0 - 0.5 + self.grid) * self.stride
            wh2 = s[:, 3:5] * 2.0
            wh = wh2 * wh2 * self.anchor
            return torch.cat([xy, wh, s[:, 0:1]], 1)                 # (B, 5, N) YOLO biçimi

        def forward(self, x):
            return self.decode(self.raw(x))

    return RoundNet()


def build_targets(boxes_batch, n_total: int, size: int = INPUT_SIZE):
    """Her kutu, boyutuna en yakın çapalı seviyede merkez hücre + en yakın 2 komşu hücreye atanır."""
    obj = np.zeros((len(boxes_batch), n_total), np.float32)
    tgt = np.zeros((len(boxes_batch), 4, n_total), np.float32)     # cx, cy, w, h (px)
    pos = np.zeros((len(boxes_batch), n_total), bool)
    offsets, o = [], 0
    for stride, _ in LEVELS:
        offsets.append(o)
        o += (size // stride) ** 2
    for b, boxes in enumerate(boxes_batch):
        for x, y, w, h in boxes:
            if w < 4 or h < 4:
                continue
            cx, cy, s = x + w / 2, y + h / 2, max(w, h)
            li = int(np.argmin([abs(math.log(s / a)) for _, a in LEVELS]))
            cand = {li}
            r = s / LEVELS[li][1]
            if r > 1.6 and li + 1 < len(LEVELS):
                cand.add(li + 1)
            if r < 0.62 and li > 0:
                cand.add(li - 1)
            for lv in cand:
                stride, _ = LEVELS[lv]
                n = size // stride
                gx, gy = cx / stride, cy / stride
                ix, iy = int(min(n - 1, max(0, gx))), int(min(n - 1, max(0, gy)))
                cells = [(ix, iy)]
                fx, fy = gx - ix, gy - iy
                cells.append((ix - 1 if fx < 0.5 else ix + 1, iy))
                cells.append((ix, iy - 1 if fy < 0.5 else iy + 1))
                for cx_i, cy_i in cells:
                    if 0 <= cx_i < n and 0 <= cy_i < n:
                        k = offsets[lv] + cy_i * n + cx_i
                        obj[b, k] = 1.0
                        pos[b, k] = True
                        tgt[b, :, k] = (cx, cy, w, h)
    return obj, tgt, pos


def _loss(model, raw, obj_t, tgt_t, pos_t):
    import torch
    import torch.nn.functional as F

    pred = model.decode(raw)
    l_obj = F.binary_cross_entropy_with_logits(raw[:, 0], obj_t, pos_weight=torch.tensor(3.0))
    if pos_t.any():
        p = pred[:, :4].permute(0, 2, 1)[pos_t]           # (P, 4)
        t = tgt_t.permute(0, 2, 1)[pos_t]
        stride = model.stride.expand(pos_t.shape[0], -1)[pos_t]
        l_xy = (torch.abs(p[:, :2] - t[:, :2]) / stride[:, None]).mean()
        l_wh = torch.abs(torch.log(p[:, 2:4].clamp(min=1e-3)) - torch.log(t[:, 2:4])).mean()
        return l_obj * 5.0 + l_xy + l_wh, (float(l_obj.detach()), float(l_xy.detach()), float(l_wh.detach()))
    return l_obj * 5.0, (float(l_obj.detach()), 0.0, 0.0)


# --------------------------------------------------------------------------- eğitim

def _make_batch(seeds, user_items, real_fraction, rng):
    xs, bs = [], []
    for sd in seeds:
        if user_items and rng.random() < real_fraction:
            img, boxes = read_user_sample(*user_items[int(rng.integers(len(user_items)))])
        else:
            img, boxes = synthetic_sample(int(sd))
        img, boxes = augment(img, boxes, rng)
        x, b = to_input(img, boxes)
        xs.append(x)
        bs.append(b)
    return np.stack(xs), bs


def _identity(b):
    return b


class _BatchStream:
    """Sonsuz eğitim yığını üreteci (torch IterableDataset; ``workers`` > 0 ise paralel süreçlerde)."""

    def __init__(self, seed_base, batch, user_items, real_fraction):
        self.seed_base, self.batch, self.user_items, self.real_fraction = seed_base, batch, user_items, real_fraction

    def __iter__(self):
        import torch

        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        rng = np.random.default_rng(self.seed_base + 7919 * wid)
        k = wid
        while True:
            seeds = self.seed_base + k * self.batch + np.arange(self.batch)
            x, boxes = _make_batch(seeds, self.user_items, self.real_fraction, rng)
            yield x, boxes
            k += nw


def train(out_onnx: str | Path, dataset_dir: str | Path | None = None, steps: int = 3000, batch: int = 24,
          lr: float = 3e-3, real_fraction: float = 0.35, seed: int = 0, init_from: str | Path | None = None,
          progress: Callable[[str], None] | None = None, eval_scenes: int = 150, workers: int = 0,
          should_stop: Callable[[], bool] | None = None) -> dict:
    """Modeli eğitir, ONNX'e aktarır, değerlendirme raporunu .json olarak yanına yazar."""
    import torch

    say = progress or (lambda s: None)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    rng = np.random.default_rng(seed)
    model = build_model()
    if init_from is not None and Path(init_from).exists():
        model.load_state_dict(torch.load(init_from, map_location="cpu"))
        say(f"Başlangıç ağırlıkları: {Path(init_from).name}")
    user_items = load_user_dataset(dataset_dir) if dataset_dir else []
    if user_items:
        say(f"Kullanıcı veri seti: {len(user_items)} etiketli gerçek kare (karışımın %{real_fraction * 100:.0f}'i)")
    else:
        say("Kullanıcı veri seti yok: yalnızca SENTETİK veriyle eğitiliyor")
    n_total = model.grid.shape[1]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    model.train()
    t0 = time.time()
    seed_base = 10_000_000 + seed * 1_000_000      # değerlendirme sahneleri 0..eval_scenes, çakışmaz
    stream = _BatchStream(seed_base, batch, user_items, real_fraction)
    if workers > 0:
        ds = type("_Stream", (torch.utils.data.IterableDataset,), {"__iter__": lambda self: iter(stream)})()
        loader = iter(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers,
                                                  collate_fn=_identity, prefetch_factor=2))
    else:
        loader = iter(stream)
    for step in range(steps):
        if should_stop is not None and should_stop():
            say("Eğitim durduruldu")
            break
        x, boxes = next(loader)
        x = np.asarray(x)
        obj, tgt, pos = build_targets(boxes, n_total)
        raw = model.raw(torch.from_numpy(x))
        loss, parts = _loss(model, raw, torch.from_numpy(obj), torch.from_numpy(tgt), torch.from_numpy(pos))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            say(f"adım {step + 1}/{steps}  kayıp {float(loss):.3f} (nesne {parts[0]:.3f}, konum {parts[1]:.3f}, "
                f"boyut {parts[2]:.3f})  {time.time() - t0:.0f} s")
    model.eval()
    out_onnx = Path(out_onnx)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_onnx.with_suffix(".pt"))
    export_onnx(model, out_onnx)
    say(f"ONNX yazıldı: {out_onnx}")
    rep = evaluate_onnx(out_onnx, n_scenes=eval_scenes, user_items=user_items)
    meta = {"format_version": FORMAT_VERSION, "input_size": INPUT_SIZE, "trained_at": datetime.now().isoformat(),
            "steps": steps, "batch": batch, "real_images": len(user_items), "real_fraction": real_fraction if user_items else 0.0,
            "training_data": "sentetik + kullanıcı" if user_items else "yalnızca sentetik",
            "train_seconds": round(time.time() - t0, 1), "report": rep}
    out_onnx.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    say(_report_text(rep))
    return meta


def export_onnx(model, path: Path) -> None:
    import torch

    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(model, dummy, str(path), input_names=["images"], output_names=["output0"], opset_version=12,
                      do_constant_folding=True, dynamo=False)


# --------------------------------------------------------------------------- değerlendirme

def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def match_counts(dets, gts, iou_thr: float = 0.5) -> tuple[int, int, int]:
    used, tp = set(), 0
    for d in sorted(dets, key=lambda d: -d[4]):
        best, bi = 0.0, -1
        for i, g in enumerate(gts):
            if i not in used:
                v = _iou(d[:4], g)
                if v > best:
                    best, bi = v, i
        if best >= iou_thr:
            used.add(bi)
            tp += 1
    return tp, len(dets) - tp, len(gts) - tp


def evaluate_onnx(path: str | Path, n_scenes: int = 150, user_items=None, conf: float = 0.35) -> dict:
    """Eğitimde KULLANILMAYAN sentetik sahnelerde (tohum 0..n) kesinlik/duyarlılık (IoU ≥ 0,5)."""
    from ai.learned_detector import LearnedRoundDetector

    det = LearnedRoundDetector(path, input_size=INPUT_SIZE, conf_threshold=conf)   # .json henüz yazılmamış olabilir
    out = {}
    tp = fp = fn = 0
    for sd in range(n_scenes):
        img, gts = synthetic_sample(sd)
        d = [[x.x, x.y, x.w, x.h, x.score] for x in det.detect(img)]
        a, b, c = match_counts(d, gts)
        tp, fp, fn = tp + a, fp + b, fn + c
    out["synthetic"] = {"scenes": n_scenes, "tp": tp, "fp": fp, "fn": fn,
                        "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}
    if user_items:
        tp = fp = fn = 0
        for ip, lp in user_items:
            img, gts = read_user_sample(ip, lp)
            d = [[x.x, x.y, x.w, x.h, x.score] for x in det.detect(img)]
            a, b, c = match_counts(d, gts)
            tp, fp, fn = tp + a, fp + b, fn + c
        out["user_train_images"] = {"images": len(user_items), "tp": tp, "fp": fp, "fn": fn,
                                    "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                                    "note": "Eğitimde kullanılan görüntüler: bağımsız doğrulama DEĞİLDİR."}
    return out


def _report_text(rep: dict) -> str:
    s = rep.get("synthetic", {})
    t = (f"Sentetik test ({s.get('scenes')} sahne, eğitimde yok): kesinlik %{s.get('precision', 0) * 100:.0f}, "
         f"duyarlılık %{s.get('recall', 0) * 100:.0f}")
    u = rep.get("user_train_images")
    if u:
        t += (f"; kendi karelerinizde (eğitimde kullanıldı, bağımsız değil) kesinlik %{u['precision'] * 100:.0f}, "
              f"duyarlılık %{u['recall'] * 100:.0f}")
    return t
