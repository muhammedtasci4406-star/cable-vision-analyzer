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
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ai.onnx_backend import OnnxModel, _OnnxModel, letterbox, select_providers
from ai.yolo_postprocess import SegDetection, decode_seg
from config import DATA_ROOT, PROJECT_ROOT
from image_processing.round_detector import Candidate

log = logging.getLogger(__name__)

# v0.20 (Faz 3): çalıştırma katmanı ai.onnx_backend, sonuç işleme ai.yolo_postprocess modülüne ayrıldı;
# eski içe aktarma adları burada korunur.
__all__ = ["OnnxModel", "_OnnxModel", "letterbox", "select_providers", "SegDetection", "decode_seg",
           "YoloCableSegmenter", "YoloWindingClassifier", "CombinedProposer", "get_cable_segmenter",
           "get_winding_classifier", "winding_assist", "model_paths", "ModelMetaError", "CLASS_LABEL_TR",
           "SEG_NAME", "CLS_NAME"]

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


class YoloCableSegmenter:
    def __init__(self, model_path: str | Path | None = None, conf: float = 0.35, iou: float = 0.5,
                 prefer: str = "auto", device: str | None = None, enabled: bool = True) -> None:
        user, builtin = model_paths(SEG_NAME)
        self.model_path = Path(model_path) if model_path else (user if user.exists() else builtin)
        self.meta = _read_meta(self.model_path)
        self.classes = list(self.meta.get("classes", DEFAULT_SEG_CLASSES))
        self.imgsz = int(self.meta.get("imgsz", 480))
        self.conf, self.iou = conf, iou
        self._m: _OnnxModel | None = None
        self.message_tr = f"YOLO segmentasyon modeli yok: {self.model_path.name}"
        self.last_ms: float | None = None
        if not enabled:
            self.message_tr = "YOLO segmentasyon kapalı (model ataması)"
        elif self.model_path.exists():
            try:
                self.classes = _require_classes(self.meta, self.model_path)
                self._m = _OnnxModel(self.model_path, prefer, device)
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

    @property
    def device(self) -> str | None:
        return None if self._m is None else self._m.device

    def detect(self, image: np.ndarray, with_masks: bool = True,
               classes: tuple[str, ...] | None = None) -> list[SegDetection]:
        """``classes`` verilirse yalnız o sınıfların sonuçları döner (profil sınıf ayrımı, ``ai.assignment``)."""
        if self._m is None:
            return []
        t0 = time.perf_counter()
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
        res = decode_seg(det, protos, len(self.classes), self.classes, r, px, py, w, h, self.conf, self.iou,
                         with_masks)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return res if classes is None else [d for d in res if d.class_name in classes]

    def candidates(self, gray: np.ndarray) -> list[Candidate]:
        """Klasik yuvarlak nesne dedektörüne aday çemberler: uç kesit profilinin sınıfları (kablo_uc, damar)."""
        from ai.assignment import PROFILES

        out = []
        for d in self.detect(gray, with_masks=False, classes=PROFILES["KESIT"].seg_classes):
            x, y, bw, bh = d.box_xywh
            out.append(Candidate(x + bw / 2, y + bh / 2, max(bw, bh) / 2, "YOLO", d.score))
        return out


class YoloWindingClassifier:
    def __init__(self, model_path: str | Path | None = None, prefer: str = "auto", device: str | None = None,
                 enabled: bool = True) -> None:
        user, builtin = model_paths(CLS_NAME)
        self.model_path = Path(model_path) if model_path else (user if user.exists() else builtin)
        self.meta = _read_meta(self.model_path)
        self.classes = list(self.meta.get("classes", DEFAULT_CLS_CLASSES))
        self.imgsz = int(self.meta.get("imgsz", 224))
        self._m: _OnnxModel | None = None
        self.message_tr = f"YOLO sargı sınıflandırıcı modeli yok: {self.model_path.name}"
        if not enabled:
            self.message_tr = "YOLO sargı sınıflandırıcı kapalı (model ataması)"
        elif self.model_path.exists():
            try:
                self.classes = _require_classes(self.meta, self.model_path)
                self._m = _OnnxModel(self.model_path, prefer, device)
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
            seg = get_cable_segmenter(profile="DIS_YUZEY")
            if seg.available:
                for d in seg.detect(frame, classes=("kablo_yan",)):
                    geometry = d.side_geometry()
                    break
        if geometry is None:
            return None
        from ai.patches import straighten_patch

        (cx, cy), ang, d = geometry
        return self.classify_patch(straighten_patch(frame, (cx, cy), ang, d, out=self.imgsz))


# Önbellek: (dosya, cihaz, açık mı) → model. ``None`` atamak önbelleği temizler (testler bunu kullanır).
_SEG: dict | None = None
_CLS: dict | None = None
_G_LOCK = threading.Lock()


def _resolve(profile: str, task: str) -> tuple[Path | None, str | None]:
    from ai.assignment import active

    a = active()
    return a.resolve(profile, task), a.onnx_device


def get_cable_segmenter(reload: bool = False, profile: str = "DIS_YUZEY") -> YoloCableSegmenter:
    """Profilin model atamasına göre segmentasyon modeli (``ai.assignment``)."""
    global _SEG
    path, device = _resolve(profile, "seg")
    key = (str(path), device)
    with _G_LOCK:
        if _SEG is None or reload:
            _SEG = {}
        if key not in _SEG:
            _SEG[key] = YoloCableSegmenter(model_path=path, device=device, enabled=path is not None)
        return _SEG[key]


def get_winding_classifier(reload: bool = False) -> YoloWindingClassifier:
    global _CLS
    path, device = _resolve("DIS_YUZEY", "winding_cls")
    key = (str(path), device)
    with _G_LOCK:
        if _CLS is None or reload:
            _CLS = {}
        if key not in _CLS:
            _CLS[key] = YoloWindingClassifier(model_path=path, device=device, enabled=path is not None)
        return _CLS[key]


class CombinedProposer:
    """Canlı analizde klasik dedektöre aday öneren AI kaynağı (v0.10).

    YOLO11 segmentasyon modeli (kablo uç kesiti ve damarlar) + v0.9 tek sınıflı yuvarlak nesne
    dedektörü (yüzük, pim gibi kablo dışı yuvarlak nesneler için). İkisinin adayları birleştirilir;
    adaylar yalnızca öneridir, klasik kenar ölçümü doğrulayamadığı adayı atar.
    """

    def __init__(self) -> None:
        self.yolo = get_cable_segmenter(profile="KESIT")
        self.last_ms: float | None = None
        rd_path, _dev = _resolve("KESIT", "round_detector")
        self.legacy = None
        if rd_path is None:
            log.info("Yuvarlak nesne dedektörü model atamasıyla kapalı")
        else:
            try:
                from ai.learned_detector import LearnedRoundDetector

                self.legacy = LearnedRoundDetector(model_path=rd_path)
            except Exception as exc:  # pragma: no cover
                log.warning("v0.9 dedektörü yüklenemedi: %s", exc)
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
        t0 = time.perf_counter()
        out: list[Candidate] = []
        if self.yolo.available:
            try:
                out += self.yolo.candidates(gray)
            except Exception as exc:
                log.error("YOLO aday hatası: %s", exc)
        if self.legacy is not None and self.legacy.available:
            out += self.legacy.candidates(gray)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out


def winding_assist(frame: np.ndarray, min_score: float = 0.6) -> dict:
    """Sargı analizine YOLO yardımı: kablo konumu (maske) + sargı türü önerisi.

    Dönüş: ``{"geometry": ((cx, cy), açı°, çap px) | None, "detection_score": float | None,
    "cls": (sınıf, skor, ilk3) | None, "decision": ClassificationResult | None (eşik + fark kuralı,
    ``winding.decision``), "note_tr": str}``. Modeller yoksa alanlar None kalır.
    """
    out: dict = {"geometry": None, "detection_score": None, "cls": None, "decision": None, "note_tr": ""}
    from ai.assignment import PROFILES

    seg = get_cable_segmenter(profile="DIS_YUZEY")
    if seg.available:
        try:
            for d in seg.detect(frame, classes=PROFILES["DIS_YUZEY"].seg_classes):
                if d.score >= min_score:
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
