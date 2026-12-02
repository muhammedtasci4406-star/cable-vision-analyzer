"""CVAT (CVAT for images 1.1 XML) ve COCO JSON etiketlerini YOLO biçimine dönüştürme.

* Poligon → YOLO segmentasyon satırı (``sınıf x1 y1 x2 y2 …``, 0–1 normalize).
* Kutu → YOLO tespit satırı (``sınıf cx cy w h``). Segmentasyon görevinde kutu maske sayılmaz → atlanır
  ve raporlanır.
* Elips (CVAT ``<ellipse>``; yuvarlak kablo ucu için kullanışlı) → 64 köşeli poligon.
* Etiket (``<tag>``) → görüntü düzeyi sınıf (sınıflandırma görevleri).
* İsteğe bağlı: anlamsal maske PNG'si (piksel değeri = sınıf id + 1, 0 = arka plan).

Göreve ait olmayan etiketler sessizce atılmaz; ``ConversionReport.skipped`` içinde sayılır.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from dataset_tools.tasks import TaskDef, get_task


@dataclass
class Shape:
    label: str
    kind: str                                  # polygon | box
    points: np.ndarray                         # (N, 2) piksel; kutu için 2 köşe


@dataclass
class ImageAnn:
    name: str
    width: int
    height: int
    shapes: list[Shape] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class ConversionReport:
    images: int = 0
    labels_written: int = 0
    objects: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)      # "etiket (neden)" → sayı
    empty_images: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"images": self.images, "labels_written": self.labels_written, "objects": dict(self.objects),
                "skipped": dict(self.skipped), "empty_images": self.empty_images, "warnings": self.warnings}


def _pts(text: str) -> np.ndarray:
    return np.array([[float(v) for v in p.split(",")] for p in text.strip().split(";") if p], np.float64)


def ellipse_polygon(cx: float, cy: float, rx: float, ry: float, rot_deg: float = 0.0, n: int = 64) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    x, y = rx * np.cos(t), ry * np.sin(t)
    return np.stack([cx + c * x - s * y, cy + s * x + c * y], axis=1)


def parse_cvat_xml(path: str | Path) -> list[ImageAnn]:
    root = ET.parse(str(path)).getroot()
    out = []
    for im in root.iter("image"):
        ann = ImageAnn(im.get("name", ""), int(float(im.get("width", 0))), int(float(im.get("height", 0))))
        for el in im:
            label = el.get("label", "")
            if el.tag in ("polygon", "polyline") and el.get("points"):
                if el.tag == "polyline":
                    ann.shapes.append(Shape(label, "polyline", _pts(el.get("points"))))
                else:
                    ann.shapes.append(Shape(label, "polygon", _pts(el.get("points"))))
            elif el.tag == "box":
                ann.shapes.append(Shape(label, "box", np.array(
                    [[float(el.get("xtl")), float(el.get("ytl"))], [float(el.get("xbr")), float(el.get("ybr"))]])))
            elif el.tag == "ellipse":
                ann.shapes.append(Shape(label, "polygon", ellipse_polygon(
                    float(el.get("cx")), float(el.get("cy")), float(el.get("rx")), float(el.get("ry")),
                    float(el.get("rotation", 0) or 0))))
            elif el.tag == "tag":
                ann.tags.append(label)
        out.append(ann)
    return out


def parse_coco(path: str | Path) -> tuple[list[ImageAnn], list[str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data.get("categories", [])}
    imgs = {i["id"]: ImageAnn(i["file_name"], int(i["width"]), int(i["height"])) for i in data.get("images", [])}
    warnings = []
    for a in data.get("annotations", []):
        im = imgs.get(a.get("image_id"))
        if im is None:
            warnings.append(f"Görüntüsü olmayan anotasyon: id={a.get('id')}")
            continue
        label = cats.get(a.get("category_id"), f"kategori_{a.get('category_id')}")
        seg = a.get("segmentation")
        if isinstance(seg, list) and seg:
            for poly in seg:
                pts = np.asarray(poly, np.float64).reshape(-1, 2)
                im.shapes.append(Shape(label, "polygon", pts))
        elif isinstance(seg, dict):
            warnings.append(f"{im.name}: RLE maske desteklenmiyor (anotasyon {a.get('id')}); poligon olarak dışa aktarın")
            if a.get("bbox"):
                x, y, w, h = a["bbox"]
                im.shapes.append(Shape(label, "box", np.array([[x, y], [x + w, y + h]], np.float64)))
        elif a.get("bbox"):
            x, y, w, h = a["bbox"]
            im.shapes.append(Shape(label, "box", np.array([[x, y], [x + w, y + h]], np.float64)))
    return list(imgs.values()), warnings


def _norm(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    q = pts / np.array([w, h], np.float64)
    return np.clip(q, 0.0, 1.0)


def yolo_lines(ann: ImageAnn, task: TaskDef, report: ConversionReport) -> list[str]:
    lines = []
    w, h = ann.width, ann.height
    if w <= 0 or h <= 0:
        report.warnings.append(f"{ann.name}: görüntü boyutu yok, atlandı")
        return lines
    for sh in ann.shapes:
        cid = task.class_id(sh.label)
        if cid is None:
            report.skipped[f"{sh.label} (görevde yok)"] += 1
            continue
        if task.kind == "segment":
            if sh.kind != "polygon" or len(sh.points) < 3:
                report.skipped[f"{sh.label} ({sh.kind}: maske değil)"] += 1
                continue
            q = _norm(sh.points, w, h)
            lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in q.reshape(-1)))
        elif task.kind == "detect":
            if sh.kind == "polyline":
                report.skipped[f"{sh.label} (polyline)"] += 1
                continue
            x0, y0 = sh.points.min(axis=0)
            x1, y1 = sh.points.max(axis=0)
            q = _norm(np.array([[x0, y0], [x1, y1]]), w, h)
            bw, bh = q[1] - q[0]
            if bw <= 0 or bh <= 0:
                report.skipped[f"{sh.label} (sıfır alan)"] += 1
                continue
            cx, cy = (q[0] + q[1]) / 2
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        else:
            report.skipped[f"{sh.label} (görev {task.kind}: şekil kullanılmaz)"] += 1
            continue
        report.objects[task.classes[cid]] += 1
    return lines


def render_mask(ann: ImageAnn, task: TaskDef) -> np.ndarray:
    """Anlamsal maske: 0 arka plan, sınıf id + 1. Sınıf sırasına göre çizilir (sonraki öncekinin üstüne)."""
    m = np.zeros((ann.height, ann.width), np.uint8)
    shapes = [s for s in ann.shapes if s.kind == "polygon" and task.class_id(s.label) is not None]
    for sh in sorted(shapes, key=lambda s: task.class_id(s.label)):
        cv2.fillPoly(m, [np.round(sh.points).astype(np.int32)], int(task.class_id(sh.label)) + 1)
    return m


def convert(anns: list[ImageAnn], task_name: str, labels_dir: str | Path, masks_dir: str | Path | None = None,
            overwrite: bool = False) -> ConversionReport:
    """YOLO etiketleri ``labels_dir/<ad>.txt`` (+ ``masks_dir/<ad>.png``).

    ``dataset/`` düzeninde: ``annotated/labels/<görev>/`` ve ``annotated/masks/<görev>/``; görüntüler
    ``annotated/images/``. Sınıflandırma görevinde ``labels_dir/labels.csv`` (dosya;etiket) yazılır.
    Var olan etiket dosyası ``overwrite=False`` iken değiştirilmez (``FileExistsError``).
    """
    task = get_task(task_name)
    out = Path(labels_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = ConversionReport()
    if task.kind == "classify":
        rows = []
        for ann in anns:
            rep.images += 1
            ids = {task.class_id(t) for t in ann.tags} - {None}
            for t in ann.tags:
                if task.class_id(t) is None:
                    rep.skipped[f"{t} (görevde yok)"] += 1
            if not ids:
                rep.empty_images.append(ann.name)
                continue
            if len(ids) > 1:
                rep.warnings.append(f"{ann.name}: birden çok sınıf etiketi, atlandı")
                continue
            cls = task.classes[ids.pop()]
            rows.append(f"{ann.name};{cls}")
            rep.objects[cls] += 1
        target = out / "labels.csv"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} var (overwrite=True ile üzerine yazılır)")
        target.write_text("dosya;etiket\n" + "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        rep.labels_written = len(rows)
        return rep
    mdir = Path(masks_dir) if masks_dir is not None else None
    if mdir is not None:
        mdir.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(task.classes) + "\n", encoding="utf-8")
    for ann in anns:
        rep.images += 1
        stem = Path(ann.name).stem
        target = out / f"{stem}.txt"
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} var (overwrite=True ile üzerine yazılır)")
        lines = yolo_lines(ann, task, rep)
        if not lines:
            rep.empty_images.append(ann.name)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        rep.labels_written += 1
        if mdir is not None and ann.width > 0 and ann.height > 0:
            cv2.imencode(".png", render_mask(ann, task))[1].tofile(str(mdir / f"{stem}.png"))
    return rep
