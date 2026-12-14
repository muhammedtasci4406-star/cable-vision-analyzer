"""YOLO11 çıktılarının çözümlenmesi (CVA 1.0 Faz 3: sonuç işleme katmanı).

``decode_seg``: segmentasyon çıktısı → sınıf başına NMS → tam kare kutu + en büyük maske konturu.
``SegDetection.side_geometry``: yan görünüş maskesinden konum ÖNERİSİ (merkez, eksen açısı, yaklaşık çap px).
Bu modül ölçüm yapmaz; mm her zaman klasik alt piksel kenar ölçümünden gelir. Qt içe aktarmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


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
