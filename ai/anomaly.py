"""PatchCore-lite: yalnızca NORMAL (kusursuz) görüntülerle eğitilen yama tabanlı anomali tespiti.

Yöntem (Roth ve ark., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022 — sadeleştirilmiş):
1. Bir öznitelik çıkarıcı her görüntüden yama öznitelik ızgarası (Hf × Wf × C) üretir.
2. Normal görüntülerin tüm yama öznitelikleri bir bellek bankasında toplanır; açgözlü k-merkez
   seçimiyle (coreset) küçültülür.
3. Yeni görüntüde her yamanın bankadaki en yakın komşusuna uzaklığı = yama anomali skoru;
   görüntü skoru = en büyük yama skoru. Isı haritası görüntü boyutuna büyütülüp yumuşatılır.

Bu modül ÇIKTI OLARAK YALNIZCA "anormal bölge" verir: kusur türü (çizik, ezik, kabarcık …) adlandırmaz.
Kusur türü ayrı bir sınıflandırma görevidir (``dataset_tools.tasks`` defect_cls) ve etiketli veri ister.

Eşik: normal doğrulama görüntülerinin skorlarından (ör. en büyüğü veya %99 yüzdeliği) seçilir
(``calibrate_threshold``). Eşik yoksa karar verilmez (``is_anomalous=None``), yalnızca ısı haritası verilir.

Öznitelik çıkarıcılar:
* ``HandcraftedExtractor``: yalnızca OpenCV/NumPy (gri düzey, gradyan, Gabor enerjileri, yerel sapma).
  torch gerektirmez; doku düzenli yüzeylerde (sargı, örgü, kılıf) temel çizgi olarak kullanılabilir.
* ``TorchvisionExtractor``: ResNet/WideResNet ara katmanları (PatchCore'un önerdiği layer2+layer3).
  Anlamlı sonuç için ImageNet ön-eğitimli ağırlık gerekir (``pretrained=True`` indirir veya yerel .pth);
  rastgele başlangıçlı ağ yalnızca test içindir.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from core.status import MeasurementStatus

log = logging.getLogger(__name__)

FORMAT_VERSION = 1


class FeatureExtractor(Protocol):
    name: str

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        """BGR görüntüler → (N, Hf, Wf, C) float32."""

    def describe(self) -> dict[str, Any]:
        ...


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


@dataclass
class HandcraftedExtractor:
    """Her ``stride`` piksellik hücre için ``patch`` boyutlu pencerede ortalama alınmış filtre yanıtları."""

    imgsz: int = 256
    stride: int = 8
    patch: int = 16
    orientations: int = 4
    wavelengths: tuple[float, ...] = (6.0, 12.0)
    name: str = "handcrafted"

    def _kernels(self) -> list[np.ndarray]:
        ks = []
        for lam in self.wavelengths:
            for k in range(self.orientations):
                th = math.pi * k / self.orientations
                ks.append(cv2.getGaborKernel((0, 0), sigma=0.56 * lam, theta=th, lambd=lam, gamma=0.6, psi=0,
                                             ktype=cv2.CV_32F))
        return ks

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        ks = self._kernels()
        out = []
        n_cells = self.imgsz // self.stride
        for im in images:
            g = cv2.resize(_gray(im), (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
            mu = cv2.blur(g, (self.patch, self.patch))
            var = np.maximum(cv2.blur(g * g, (self.patch, self.patch)) - mu * mu, 0)
            maps = [g, np.abs(gx), np.abs(gy), np.hypot(gx, gy), np.sqrt(var)]
            maps += [np.abs(cv2.filter2D(g - mu, cv2.CV_32F, k)) for k in ks]
            feats = [cv2.resize(cv2.blur(m, (self.patch, self.patch)), (n_cells, n_cells), interpolation=cv2.INTER_AREA)
                     for m in maps]
            out.append(np.stack(feats, -1))
        return np.asarray(out, np.float32)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "imgsz": self.imgsz, "stride": self.stride, "patch": self.patch,
                "orientations": self.orientations, "wavelengths": list(self.wavelengths)}


class TorchvisionExtractor:
    """torchvision ResNet ara katman öznitelikleri (layer2 + layer3, 3×3 yerel ortalama). torch gerektirir."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, arch: str = "wide_resnet50_2", layers: tuple[str, ...] = ("layer2", "layer3"),
                 pretrained: bool | str = True, imgsz: int = 224, device: str = "auto") -> None:
        import torch
        import torchvision.models as tvm

        from training.config import resolve_device

        if arch not in ("resnet18", "resnet50", "wide_resnet50_2"):
            raise ValueError("arch: resnet18 | resnet50 | wide_resnet50_2")
        weights = None
        if pretrained is True:
            weights = {"resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1, "resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2,
                       "wide_resnet50_2": tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V2}[arch]
        net = getattr(tvm, arch)(weights=weights)
        if isinstance(pretrained, str):
            net.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True), strict=False)
        self.torch, self.device = torch, resolve_device(device)
        self.net = net.eval().to(self.device)
        self.arch, self.layers, self.imgsz = arch, tuple(layers), imgsz
        self.pretrained = "rastgele (yalnızca test)" if pretrained is False else (
            "ImageNet (torchvision)" if pretrained is True else f"yerel: {pretrained}")
        self.name = f"torchvision-{arch}"
        self._feats: dict[str, Any] = {}
        for ln in self.layers:
            getattr(self.net, ln).register_forward_hook(lambda _m, _i, o, ln=ln: self._feats.__setitem__(ln, o))

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        from training.classifier import to_tensor_batch

        x = torch.from_numpy(to_tensor_batch(images, self.imgsz)).to(self.device)
        mean = torch.tensor(self.MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.STD, device=self.device).view(1, 3, 1, 1)
        with torch.no_grad():
            self.net((x - mean) / std)
            maps = [self._feats[ln] for ln in self.layers]
            size = maps[0].shape[-2:]
            maps = [torch.nn.functional.avg_pool2d(m, 3, 1, 1) for m in maps]
            maps = [m if m.shape[-2:] == size else
                    torch.nn.functional.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps]
            f = torch.cat(maps, 1).permute(0, 2, 3, 1).contiguous()
        return f.cpu().numpy().astype(np.float32)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "arch": self.arch, "layers": list(self.layers), "imgsz": self.imgsz,
                "pretrained": self.pretrained}


def greedy_coreset(x: np.ndarray, n: int, seed: int = 0, proj_dim: int = 128) -> np.ndarray:
    """Açgözlü k-merkez seçimi (rastgele izdüşümlü uzaklıkla). Dönüş: seçilen indeksler."""
    m = len(x)
    if n >= m:
        return np.arange(m)
    rng = np.random.default_rng(seed)
    z = x
    if x.shape[1] > proj_dim:
        z = x @ (rng.normal(size=(x.shape[1], proj_dim)).astype(np.float32) / math.sqrt(proj_dim))
    sel = [int(rng.integers(m))]
    d = np.sum((z - z[sel[0]]) ** 2, axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.sum((z - z[i]) ** 2, axis=1))
    return np.array(sel)


def nn_distance(q: np.ndarray, bank: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Her sorgu vektörünün bankadaki en yakın komşusuna Öklid uzaklığı."""
    bn = np.sum(bank * bank, axis=1)
    out = np.empty(len(q), np.float32)
    for i in range(0, len(q), chunk):
        a = q[i:i + chunk]
        d2 = np.sum(a * a, axis=1)[:, None] - 2 * a @ bank.T + bn[None, :]
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0))
    return out


@dataclass(frozen=True)
class AnomalyResult:
    status: MeasurementStatus
    image_score: float
    threshold: float | None
    is_anomalous: bool | None              # None: eşik yok → karar verilmedi
    heatmap: np.ndarray                    # (H, W) float32, görüntü boyutunda yama skoru
    regions: tuple[tuple[int, int, int, int, float], ...] = ()   # (x, y, w, h, tepe skor) — "anormal bölge"
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status.value, "image_score": self.image_score, "threshold": self.threshold,
                "is_anomalous": self.is_anomalous,
                "regions": [{"bbox_xywh": list(r[:4]), "peak_score": r[4], "label": "anormal bölge"}
                            for r in self.regions],
                "notes": list(self.notes)}


@dataclass
class PatchCoreLite:
    extractor: Any
    coreset_ratio: float = 0.1
    max_bank: int = 20000
    seed: int = 0
    bank: np.ndarray | None = None
    norm_mean: np.ndarray | None = None
    norm_std: np.ndarray | None = None
    threshold: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def fitted(self) -> bool:
        return self.bank is not None

    def _features(self, images: list[np.ndarray]) -> np.ndarray:
        f = self.extractor(images)
        if self.norm_mean is not None:
            f = (f - self.norm_mean) / self.norm_std
        return f

    def fit(self, normal_images: list[np.ndarray], sources: dict[str, int] | None = None) -> "PatchCoreLite":
        if len(normal_images) < 2:
            raise ValueError("En az 2 normal görüntü gerekli")
        f = self.extractor(normal_images)
        c = f.shape[-1]
        flat = f.reshape(-1, c)
        self.norm_mean = flat.mean(0).astype(np.float32)
        self.norm_std = (flat.std(0) + 1e-6).astype(np.float32)
        flat = (flat - self.norm_mean) / self.norm_std
        n = int(min(self.max_bank, max(1, round(len(flat) * self.coreset_ratio))))
        self.bank = flat[greedy_coreset(flat, n, self.seed)].astype(np.float32)
        self.meta = {"n_train_images": len(normal_images), "grid": list(f.shape[1:3]), "n_features": c,
                     "bank_size": len(self.bank), "coreset_ratio": self.coreset_ratio,
                     "extractor": self.extractor.describe(), "train_sources": dict(sources or {})}
        self.threshold = None
        return self

    def _patch_scores(self, image: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Model eğitilmedi (fit)")
        f = self._features([image])[0]
        h, w, c = f.shape
        return nn_distance(f.reshape(-1, c), self.bank).reshape(h, w)

    def image_score(self, image: np.ndarray) -> float:
        return float(self._patch_scores(image).max())

    def calibrate_threshold(self, normal_val_images: list[np.ndarray], quantile: float = 1.0,
                            margin: float = 1.05) -> float:
        """Eğitimde KULLANILMAMIŞ normal görüntülerin skorlarından eşik: yüzdelik × pay."""
        if not normal_val_images:
            raise ValueError("Eşik için normal doğrulama görüntüsü gerekli")
        s = np.array([self.image_score(im) for im in normal_val_images])
        self.threshold = float(np.quantile(s, quantile) * margin)
        self.meta.update(threshold_from={"n_val": len(s), "quantile": quantile, "margin": margin,
                                         "val_scores_max": float(s.max()), "val_scores_mean": float(s.mean())})
        return self.threshold

    def predict(self, image: np.ndarray, blur_sigma: float = 4.0) -> AnomalyResult:
        ps = self._patch_scores(image)
        h, w = image.shape[:2]
        heat = cv2.resize(ps, (w, h), interpolation=cv2.INTER_LINEAR)
        if blur_sigma > 0:
            heat = cv2.GaussianBlur(heat, (0, 0), blur_sigma * max(h, w) / 256)
        score = float(ps.max())
        notes = ["Yalnızca anormal bölge gösterilir; kusur türü belirlenmez."]
        if self.extractor.describe().get("pretrained", "").startswith("rastgele"):
            notes.append("Öznitelik çıkarıcı ön-eğitimsiz (rastgele): sonuçlar yalnızca test amaçlıdır.")
        if self.threshold is None:
            return AnomalyResult(MeasurementStatus.LOW_CONFIDENCE, score, None, None, heat.astype(np.float32),
                                 notes=tuple(notes + ["Eşik kalibre edilmedi: anormal/normal kararı verilmedi"]))
        anomalous = score > self.threshold
        regions = []
        if anomalous:
            m = (heat > self.threshold).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, n):
                x, y, bw, bh, area = stats[i]
                if area >= 4:
                    regions.append((int(x), int(y), int(bw), int(bh), float(heat[y:y + bh, x:x + bw].max())))
            regions.sort(key=lambda r: -r[4])
        n_train = self.meta.get("n_train_images", 0)
        status = MeasurementStatus.LOW_CONFIDENCE
        notes.append(f"Normal model {n_train} görüntüyle kuruldu; gerçek kusurlu örneklerle doğrulanmadı")
        return AnomalyResult(status, score, self.threshold, anomalous, heat.astype(np.float32), tuple(regions),
                             tuple(notes))

    # --- kayıt -----------------------------------------------------------------
    def save(self, folder: str | Path) -> Path:
        if not self.fitted:
            raise RuntimeError("Eğitilmemiş model kaydedilemez")
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "bank.npz", bank=self.bank, mean=self.norm_mean, std=self.norm_std)
        meta = dict(self.meta, format_version=FORMAT_VERSION, threshold=self.threshold, seed=self.seed,
                    method="PatchCore-lite (yama kNN, coreset)", output="anormal bölge (kusur türü yok)")
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return d

    @classmethod
    def load(cls, folder: str | Path, extractor: Any) -> "PatchCoreLite":
        d = Path(folder)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        want = meta.get("extractor", {})
        have = extractor.describe()
        if {k: want.get(k) for k in ("name", "imgsz")} != {k: have.get(k) for k in ("name", "imgsz")}:
            raise ValueError(f"Öznitelik çıkarıcı uyuşmuyor: model {want}, verilen {have}")
        z = np.load(d / "bank.npz")
        m = cls(extractor, meta.get("coreset_ratio", 0.1), seed=meta.get("seed", 0))
        m.bank, m.norm_mean, m.norm_std = z["bank"], z["mean"], z["std"]
        m.threshold, m.meta = meta.get("threshold"), meta
        return m


def draw_anomaly_overlay(image: np.ndarray, res: AnomalyResult, alpha: float = 0.45) -> np.ndarray:
    """Isı haritası (eşik varsa eşiğe göre, yoksa kendi aralığına göre ölçekli) + bölge kutuları."""
    img = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h = res.heatmap
    hi = (res.threshold * 1.5) if res.threshold else float(h.max() or 1.0)
    lo = float(h.min())
    norm = np.clip((h - lo) / max(hi - lo, 1e-9), 0, 1)
    col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(img, 1 - alpha, col, alpha, 0)
    for x, y, w, hh, _ in res.regions:
        cv2.rectangle(out, (x, y), (x + w, y + hh), (0, 0, 255), 2)
        cv2.putText(out, "anormal bolge", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1,
                    cv2.LINE_AA)
    return out
