"""v0.17 Numune etiketi okuma: QR kod ve 1B barkod (EAN/UPC/Code128 vb.) — OpenCV objdetect.

Ek paket gerektirmez. Görüntüde birden fazla kod olabilir; hepsi döner (boş metinler atılır).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodeRead:
    kind: str           # "QR" veya barkod türü (ör. "EAN_13")
    text: str


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read_codes(image: np.ndarray, max_side: int = 1600) -> list[CodeRead]:
    g = _gray(image)
    s = max(g.shape[:2])
    if s > max_side:
        f = max_side / s
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out: list[CodeRead] = []
    try:
        ok, texts, _pts, _ = cv2.QRCodeDetector().detectAndDecodeMulti(g)
        if ok:
            out += [CodeRead("QR", t.strip()) for t in texts if t and t.strip()]
        if not out:
            t, _pts, _ = cv2.QRCodeDetector().detectAndDecode(g)
            if t and t.strip():
                out.append(CodeRead("QR", t.strip()))
    except cv2.error as exc:
        log.debug("QR okunamadı: %s", exc)
    bd = getattr(getattr(cv2, "barcode", None), "BarcodeDetector", None)
    if bd is not None:
        try:
            res = bd().detectAndDecodeWithType(g)
            # OpenCV 4.8+: (ok, infos, types, points) ; bazı sürümler: (infos, types, points)
            if len(res) == 4:
                _ok, infos, types, _p = res
            else:
                infos, types, _p = res
            for t, k in zip(infos or (), types or ()):
                if t and t.strip():
                    out.append(CodeRead(str(k) or "BARKOD", t.strip()))
        except (cv2.error, ValueError, TypeError) as exc:
            log.debug("Barkod okunamadı: %s", exc)
    seen, uniq = set(), []
    for c in out:
        if c.text not in seen:
            seen.add(c.text)
            uniq.append(c)
    return uniq


def sample_code_from(text: str, max_len: int = 60) -> str:
    """Etiket metninden numune kodu: ilk satır, kontrol karakterleri atılır, uzunluk sınırlanır."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = "".join(ch for ch in line if ch.isprintable()).strip()
    return line[:max_len]
