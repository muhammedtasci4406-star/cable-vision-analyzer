"""YOLO11 (Ultralytics) modellerinin uygulama içinde çalıştırılması — torch/ultralytics GEREKMEZ.

* ``YoloCableSegmenter``: ``yolo11n-seg`` → kablo yan görünüşü / uç kesit / damar maskeleri.
* ``YoloWindingClassifier``: ``yolo11n-cls`` → düzleştirilmiş yüzey yamasında sargı türü.

Görev ayrımı (şartname Bölüm 7–8): YOLO yalnızca **nerede** ve **ne** olduğunu önerir. mm değeri
her zaman klasik alt-piksel kenar ölçümünden gelir. Sınıflandırıcı skoru kalibre edilmemiş model
skorudur (``UNCALIBRATED_MODEL_SCORE``), olasılık değildir.

Çalıştırma motoru: ``onnxruntime`` kuruluysa o (daha hızlı), değilse OpenCV ``dnn``.
v0.11: onnxruntime'da CUDA sağlayıcısı varsa (``onnxruntime-gpu`` + NVIDIA sürücüsü) önce o denenir,
olmazsa CPU'ya düşülür. ``CVA_ONNX_DEVICE`` ortam değişkeni ``cpu`` / ``cuda`` / ``auto`` (varsayılan).
Model yanında sınıf listesini taşıyan ``.json`` yoksa model YÜKLENMEZ: Ultralytics sınıfları alfabetik
sıralar; varsayılan listeyle eşlemek etiketleri sessizce karıştırabilirdi.
Model önceliği: ``models/<ad>.onnx`` (kullanıcının gerçek karelerle eğittiği) → ``ai/builtin/<ad>_synthetic.onnx``
(pakette gelen, YALNIZCA sentetik veriyle eğitilmiş).
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import DATA_ROOT, PROJECT_ROOT
from image_processing.round_detector import Candidate

log = logging.getLogger(__name__)

SEG_NAME = "yolo_cable_seg"
CLS_NAME = "yolo_winding_cls"
USER_DIR = DATA_ROOT / "models"
BUILTIN_DIR = PROJECT_ROOT / "ai" / "builtin"
DEFAULT_SEG_CLASSES = ["kablo_yan", "kablo_uc", "damar"]
DEFAULT_CLS_CLASSES = ["PLAIN", "SPIRAL", "PARALLEL_AXIAL", "PARALLEL_RING", "CROSS_WOUND", "BRAIDED"]


def model_paths(name: str) -> tuple[Path, Path]:
    return USER_DIR / f"{name}.onnx", BUILTIN_DIR / f"{name}_synthetic.onnx"


def _require_classes(meta: dict, path: Path) -> list[str]:
    classes = meta.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) for c in classes):
        raise ModelMetaError(f"{path.with_suffix('.json').name} yok veya 'classes' listesi içermiyor; "
                             "sınıf sırası bilinmeden model kullanılamaz")
    return list(classes)


def _read_meta(p: Path) -> dict:
    m = p.with_suffix(".json")
    if m.exists():
        try:
            return json.loads(m.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


class ModelMetaError(ValueError):
    """Model dosyasının yanındaki meta (.json) eksik veya modelle uyumsuz."""


def select_providers(available: list[str], device: str | None = None) -> list[str]:
    """onnxruntime sağlayıcı listesi. CUDA yalnızca kuruluysa ve istenmişse önce gelir; CPU her zaman yedektir."""
    device = (device or os.environ.get("CVA_ONNX_DEVICE", "auto")).strip().lower()
    out = []
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        out.append("CUDAExecutionProvider")
    elif device == "cuda":
        log.warning("CUDA istendi ama onnxruntime'da CUDAExecutionProvider yok; CPU kullanılacak")
    out.append("CPUExecutionProvider")
    return out


class _OnnxModel:
    """onnxruntime veya OpenCV dnn ile tek girişli ONNX modeli."""

    def __init__(self, path: Path, prefer: str = "auto", device: str | None = None) -> None:
        self.path = path
        self.engine = None
        self.device = "CPU"
        self._sess = self._net = None
        self._lock = threading.Lock()
        if prefer in ("auto", "ort"):
            try:
                from core.startup_check import onnxruntime_blocked

                blocked = onnxruntime_blocked()
                if blocked:
                    raise RuntimeError(f"onnxruntime engellendi: {blocked}")
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.intra_op_num_threads = 2          # kamera ve arayüz iş parçacıklarına yer bırak
                providers = select_providers(ort.get_available_providers(), device)
                try:
                    self._sess = ort.InferenceSession(str(path), so, providers=providers)
                except Exception as exc:
                    if providers[0] == "CPUExecutionProvider":
                        raise
                    log.warning("CUDA oturumu açılamadı (%s); CPU'ya düşülüyor", exc)
                    self._sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
                self._in = self._sess.get_inputs()[0].name
                self.device = "CUDA" if self._sess.get_providers()[0] == "CUDAExecutionProvider" else "CPU"
                self.engine = f"onnxruntime-{self.device}"
            except Exception as exc:  # paket yok veya model okunamadı
                log.info("onnxruntime kullanılamadı (%s); OpenCV dnn deneniyor", exc)
        if self.engine is None:
            self._net = cv2.dnn.readNetFromONNX(str(path))
            self.engine = "opencv-dnn"

    def run(self, blob: np.ndarray) -> list[np.ndarray]:
        with self._lock:
            if self._sess is not None:
                return list(self._sess.run(None, {self._in: blob}))
            self._net.setInput(blob)
            names = self._net.getUnconnectedOutLayersNames()
            outs = self._net.forward(names)
            return [np.asarray(o) for o in outs]


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img.shape[:2]
    r = size / max(h, w)
    nw, nh = int(round(w * r)), int(round(h * r))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) / 2, (size - nh) / 2
    x0, y0 = int(round(px - 0.1)), int(round(py - 0.1))
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (x0, y0)


@dataclass
class SegDetection:
    class_id: int
    class_name: str
    score: float
    box_xywh: tuple[float, float, float, float]     # tam kare px
    polygon: np.ndarray | None                      # en büyük dış kontur (N×2, tam kare px)
    mask_area_px: float = 0.0

    def as_dict(self) -> dict:
        return {"class_id": self.class_id, "class_name": self.class_name, "score": self.score,
                "box_xywh": list(self.box_xywh), "mask_area_px": self.mask_area_px,
                "polygon_n": 0 if self.polygon is None else int(len(self.polygon))}

    def side_geometry(self) -> tuple[tuple[float, float], float, float] | None:
        """Yan görünüş maskesinden (merkez, eksen açısı °, yaklaşık çap px). Ölçüm değil: konum önerisi."""
        if self.polygon is None or len(self.polygon) < 3:
            return None
        (cx, cy), (a, b), ang = cv2.minAreaRect(self.polygon.astype(np.float32))
        if a < b:            # uzun kenar eksen
            ang += 90.0
            a, b = b, a
        # minAreaRect açısı görüntü koordinatında; kablo ekseni uzun kenar doğrultusu
        ang = ((ang + 90) % 180) - 90
        # kırpılmış bantlarda kısa kenar ≈ çap (eksene dik)
        return (float(cx), float(cy)), float(ang), float(b)


class YoloCableSegmenter:
    def __init__(self, model_path: str | Path | None = None, conf: float = 0.35, iou: float = 0.5,
                 prefer: str = "auto") -> None:
        user, builtin = model_paths(SEG_NAME)
        self.model_path = Path(model_path) if model_path else (user if user.exists() else builtin)
        self.meta = _read_meta(self.model_path)
        self.classes = list(self.meta.get("classes", DEFAULT_SEG_CLASSES))
        self.imgsz = int(self.meta.get("imgsz", 480))
        self.conf, self.iou = conf, iou
        self._m: _OnnxModel | None = None
        self.message_tr = f"YOLO segmentasyon modeli yok: {self.model_path.name}"
        if self.model_path.exists():
            try:
                self.classes = _require_classes(self.meta, self.model_path)
                self._m = _OnnxModel(self.model_path, prefer)
                synth = self.meta.get("training_data", "yalnızca sentetik") == "yalnızca sentetik"
                self.message_tr = (f"YOLO11 segmentasyon: {self.model_path.name} ({self._m.engine}, {self.imgsz}px)"
                                   + (". YALNIZCA SENTETİK veriyle eğitildi; gerçek başarım ölçülmedi." if synth else ""))
            except Exception as exc:
                self.message_tr = f"YOLO modeli yüklenemedi: {exc}"
                log.error("YOLO seg yüklenemedi: %s", exc)

    @property
    def available(self) -> bool:
        return self._m is not None

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def detect(self, image: np.ndarray, with_masks: bool = True) -> list[SegDetection]:
        if self._m is None:
            return []
        img = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        lb, r, (px, py) = letterbox(img, self.imgsz)
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, swapRB=True)
        outs = self._m.run(blob)
        det, protos = outs[0], None
        for o in outs:
            if o.ndim == 4:
                protos = o[0]
            elif o.ndim == 3:
                det = o
        return decode_seg(det, protos, len(self.classes), self.classes, r, px, py, w, h, self.conf, self.iou,
                          with_masks)

    def candidates(self, gray: np.ndarray) -> list[Candidate]:
        """Klasik yuvarlak nesne dedektörüne aday çemberler (uç kesit ve damarlar)."""
        out = []
        for d in self.detect(gray, with_masks=False):
            if d.class_name in ("kablo_uc", "damar"):
                x, y, bw, bh = d.box_xywh
                out.append(Candidate(x + bw / 2, y + bh / 2, max(bw, bh) / 2, "YOLO", d.score))
        return out


def decode_seg(det, protos, nc, names, r, px, py, w, h, conf, iou, with_masks=True) -> list[SegDetection]:
    a = np.asarray(det, np.float32)[0]
    ch = 4 + nc + (protos.shape[0] if protos is not None else 0)
    if a.shape[0] == ch and a.shape[1] != ch or (a.shape[1] != ch and a.shape[0] < a.shape[1]):
        a = a.T                                      # (N, 4+nc+nm)
    boxes, scores_all = a[:, :4], a[:, 4:4 + nc]
    coefs = a[:, 4 + nc:]
    cls = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(a)), cls]
    keep = scores >= conf
    if not keep.any():
        return []
    boxes, scores, cls, coefs = boxes[keep], scores[keep], cls[keep], coefs[keep]
    xywh = np.column_stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]])
    # sınıf başına NMS (kesitte damar kutuları kılıf kutusunun içinde kalır)
    idx_all: list[int] = []
    for c in np.unique(cls):
        ii = np.where(cls == c)[0]
        k = cv2.dnn.NMSBoxes(xywh[ii].tolist(), scores[ii].tolist(), conf, iou)
        idx_all += [int(ii[j]) for j in np.array(k).reshape(-1)] if len(k) else []
    idx_all.sort(key=lambda i: -scores[i])
    res = []
    mh = mw = None
    if protos is not None and with_masks:
        nm, mh, mw = protos.shape
        P = protos.reshape(nm, -1)
    for i in idx_all:
        bx, by, bw, bh = xywh[i]
        fb = ((bx - px) / r, (by - py) / r, bw / r, bh / r)
        fb = (max(0.0, fb[0]), max(0.0, fb[1]), min(fb[2], w - max(0.0, fb[0])), min(fb[3], h - max(0.0, fb[1])))
        poly, area = None, 0.0
        if protos is not None and with_masks:
            m = 1 / (1 + np.exp(-(coefs[i] @ P)))
            m = m.reshape(mh, mw)
            # proto ızgarası letterbox girişinin 1/4 çözünürlüğündedir
            inp = mh * 4
            k = inp / mh
            x0, y0, x1, y1 = bx / k, by / k, (bx + bw) / k, (by + bh) / k
            crop = np.zeros_like(m)
            crop[max(0, int(y0)):max(0, int(math.ceil(y1))), max(0, int(x0)):max(0, int(math.ceil(x1)))] = 1
            m = m * crop
            # proto → letterbox girişi → tam kare
            ml = cv2.resize(m, (inp, inp), interpolation=cv2.INTER_LINEAR)
            nh, nw = int(round(h * r)), int(round(w * r))
            ml = ml[py:py + nh, px:px + nw]
            mf = cv2.resize(ml, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
            cs, _ = cv2.findContours(mf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cs:
                c = max(cs, key=cv2.contourArea)
                area = float(cv2.contourArea(c))
                poly = c.reshape(-1, 2).astype(np.float32)
        res.append(SegDetection(int(cls[i]), names[int(cls[i])] if int(cls[i]) < len(names) else str(cls[i]),
                                float(scores[i]), tuple(map(float, fb)), poly, area))
    return res


class YoloWindingClassifier:
    def __init__(self, model_path: str | Path | None = None, prefer: str = "auto") -> None:
        user, builtin = model_paths(CLS_NAME)
        self.model_path = Path(model_path) if model_path else (user if user.exists() else builtin)
        self.meta = _read_meta(self.model_path)
        self.classes = list(self.meta.get("classes", DEFAULT_CLS_CLASSES))
        self.imgsz = int(self.meta.get("imgsz", 224))
        self._m: _OnnxModel | None = None
        self.message_tr = f"YOLO sargı sınıflandırıcı modeli yok: {self.model_path.name}"
        if self.model_path.exists():
            try:
                self.classes = _require_classes(self.meta, self.model_path)
                self._m = _OnnxModel(self.model_path, prefer)
                self.message_tr = (f"YOLO11 sargı sınıflandırıcı: {self.model_path.name} ({self._m.engine}). "
                                   "Skor kalibre edilmemiş model skorudur.")
            except Exception as exc:
                self.message_tr = f"YOLO sınıflandırıcı yüklenemedi: {exc}"
                log.error("YOLO cls yüklenemedi: %s", exc)

    @property
    def available(self) -> bool:
        return self._m is not None

    @property
    def model_name(self) -> str:
        return self.model_path.name

    def classify_patch(self, patch: np.ndarray) -> tuple[str, float, list[tuple[str, float]]] | None:
        if self._m is None:
            return None
        img = patch if patch.ndim == 3 else cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)
        p = np.asarray(self._m.run(blob)[0], np.float32).reshape(-1)
        if p.size != len(self.classes):
            raise ModelMetaError(f"Model {p.size} sınıf çıkarıyor, meta {len(self.classes)} sınıf diyor "
                                 f"({self.model_path.name})")
        if not (0.98 < p.sum() < 1.02 and (p >= 0).all()):
            e = np.exp(p - p.max())
            p = e / e.sum()
        order = np.argsort(-p)
        top = [(self.classes[i], float(p[i])) for i in order[:3]]
        return top[0][0], top[0][1], top

    def classify(self, frame: np.ndarray, geometry: tuple[tuple[float, float], float, float] | None = None):
        """``geometry`` = (merkez, eksen açısı, çap px). Verilmezse YOLO segmentasyonundan bulunur."""
        if self._m is None:
            return None
        if geometry is None:
            seg = get_cable_segmenter()
            if seg.available:
                for d in seg.detect(frame):
                    if d.class_name == "kablo_yan":
                        geometry = d.side_geometry()
                        break
        if geometry is None:
            return None
        from ai.yolo_dataset import straighten_patch

        (cx, cy), ang, d = geometry
        return self.classify_patch(straighten_patch(frame, (cx, cy), ang, d, out=self.imgsz))


_SEG: YoloCableSegmenter | None = None
_CLS: YoloWindingClassifier | None = None
_G_LOCK = threading.Lock()


def get_cable_segmenter(reload: bool = False) -> YoloCableSegmenter:
    global _SEG
    with _G_LOCK:
        if _SEG is None or reload:
            _SEG = YoloCableSegmenter()
        return _SEG


def get_winding_classifier(reload: bool = False) -> YoloWindingClassifier:
    global _CLS
    with _G_LOCK:
        if _CLS is None or reload:
            _CLS = YoloWindingClassifier()
        return _CLS


class CombinedProposer:
    """Canlı analizde klasik dedektöre aday öneren AI kaynağı (v0.10).

    YOLO11 segmentasyon modeli (kablo uç kesiti ve damarlar) + v0.9 tek sınıflı yuvarlak nesne
    dedektörü (yüzük, pim gibi kablo dışı yuvarlak nesneler için). İkisinin adayları birleştirilir;
    adaylar yalnızca öneridir, klasik kenar ölçümü doğrulayamadığı adayı atar.
    """

    def __init__(self) -> None:
        self.yolo = get_cable_segmenter()
        try:
            from ai.learned_detector import LearnedRoundDetector

            self.legacy = LearnedRoundDetector()
        except Exception as exc:  # pragma: no cover
            log.warning("v0.9 dedektörü yüklenemedi: %s", exc)
            self.legacy = None
        parts = []
        if self.yolo.available:
            parts.append(self.yolo.message_tr)
        if self.legacy is not None and self.legacy.available:
            parts.append("Yardımcı: " + self.legacy.message_tr)
        self.message_tr = " | ".join(parts) if parts else (self.yolo.message_tr + "; "
                                                           + (self.legacy.message_tr if self.legacy else ""))

    @property
    def available(self) -> bool:
        return self.yolo.available or (self.legacy is not None and self.legacy.available)

    def candidates(self, gray: np.ndarray) -> list[Candidate]:
        out: list[Candidate] = []
        if self.yolo.available:
            try:
                out += self.yolo.candidates(gray)
            except Exception as exc:
                log.error("YOLO aday hatası: %s", exc)
        if self.legacy is not None and self.legacy.available:
            out += self.legacy.candidates(gray)
        return out


def winding_assist(frame: np.ndarray, min_score: float = 0.6) -> dict:
    """Sargı analizine YOLO yardımı: kablo konumu (maske) + sargı türü önerisi.

    Dönüş: ``{"geometry": ((cx, cy), açı°, çap px) | None, "detection_score": float | None,
    "cls": (sınıf, skor, ilk3) | None, "decision": ClassificationResult | None (eşik + fark kuralı,
    ``winding.decision``), "note_tr": str}``. Modeller yoksa alanlar None kalır.
    """
    out: dict = {"geometry": None, "detection_score": None, "cls": None, "decision": None, "note_tr": ""}
    seg = get_cable_segmenter()
    if seg.available:
        try:
            for d in seg.detect(frame):
                if d.class_name == "kablo_yan" and d.score >= min_score:
                    out["geometry"] = d.side_geometry()
                    out["detection_score"] = d.score
                    break
        except Exception as exc:
            log.error("YOLO segmentasyon hatası: %s", exc)
    clf = get_winding_classifier()
    if clf.available and out["geometry"] is not None:
        try:
            out["cls"] = clf.classify(frame, out["geometry"])
        except Exception as exc:
            log.error("YOLO sınıflandırma hatası: %s", exc)
    if out["cls"] is not None:
        from core.types import WindingClass
        from winding.decision import decide

        lab, sc, top = out["cls"]
        out["decision"] = decide(top, method="YOLO11-cls")
        if out["decision"].label is WindingClass.UNKNOWN:
            out["note_tr"] = (f"YOLO11 kararsız (ilk öneri {CLASS_LABEL_TR.get(lab, lab)}, skor {sc:.2f}): "
                              "sınıf BELİRSİZ bırakıldı")
        else:
            out["note_tr"] = (f"YOLO11 sargı türü önerisi: {CLASS_LABEL_TR.get(lab, lab)} (model skoru {sc:.2f}; "
                              "kalibre edilmemiş, olasılık değil; model yalnızca sentetik veriyle eğitildi)")
    return out


CLASS_LABEL_TR = {"PLAIN": "Sargı görünmüyor (düz kılıf)", "SPIRAL": "Spiral", "PARALLEL_AXIAL": "Paralel (eksenel)",
                  "PARALLEL_RING": "Paralel (halka)", "CROSS_WOUND": "Çapraz sarım", "BRAIDED": "Örgü",
                  "TWISTED_PAIR": "Bükümlü çift", "CONCENTRIC": "Konsantrik teller", "FOIL_SHIELD": "Folyo ekran"}
