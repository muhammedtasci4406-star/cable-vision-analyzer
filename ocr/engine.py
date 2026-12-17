"""OCR motoru ve kılıf baskısı okuma akışı.

Motor isteğe bağlıdır (``requirements-ocr.txt``): RapidOCR (ONNX Runtime, internet gerektirmez,
modeller pakette gelir). Yoksa pytesseract + Tesseract kurulu ise o kullanılır. Hiçbiri yoksa
``MODEL_UNAVAILABLE`` döner; uygulamanın geri kalanı etkilenmez.

Akış: kablo bandı bulunur (yan görünüş) → yatay döndürülür → kenar payı eklenir → OCR iki yönde
(0° ve 180°, baskı ters olabilir), ham ve kontrastı artırılmış görüntüyle çalıştırılır → daha çok
alan tanıyan okuma seçilir → çözümlenir → katalogla eşleştirilir.
"""

from __future__ import annotations


import cv2
import numpy as np

from ocr.print_parser import PrintInfo, PrintReadResult, match_print, parse_print

_ENGINE = None
_ENGINE_NAME: str | None = None
_ENGINE_MSG = ""


def get_engine():
    """(motor, ad, mesaj). Motor ``callable(img_bgr) -> list[(metin, skor, kutu)]``."""
    global _ENGINE, _ENGINE_NAME, _ENGINE_MSG
    if _ENGINE is not None or _ENGINE_MSG:
        return _ENGINE, _ENGINE_NAME, _ENGINE_MSG
    try:
        from core.startup_check import onnxruntime_blocked

        if onnxruntime_blocked():                 # rapidocr onnxruntime'ı içe aktarır; çökmeyi önle
            raise RuntimeError("onnxruntime engellendi")
        from rapidocr_onnxruntime import RapidOCR

        eng = RapidOCR()

        def run(img):
            res, _ = eng(img)
            return [(r[1], float(r[2]), r[0]) for r in (res or [])]

        _ENGINE, _ENGINE_NAME, _ENGINE_MSG = run, "RapidOCR (ONNX)", "OCR hazır: RapidOCR (ONNX Runtime)"
        return _ENGINE, _ENGINE_NAME, _ENGINE_MSG
    except Exception:  # paket yok veya model yüklenemedi
        pass
    try:
        import pytesseract

        pytesseract.get_tesseract_version()

        def run(img):
            d = pytesseract.image_to_data(img, config="--psm 7", output_type=pytesseract.Output.DICT)
            words = [(w, float(c) / 100) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
            if not words:
                return []
            return [(" ".join(w for w, _ in words), float(np.mean([c for _, c in words])), None)]

        _ENGINE, _ENGINE_NAME, _ENGINE_MSG = run, "Tesseract", "OCR hazır: Tesseract"
        return _ENGINE, _ENGINE_NAME, _ENGINE_MSG
    except Exception:
        pass
    _ENGINE_MSG = ("OCR motoru kurulu değil. Kurulum: pip install -r requirements-ocr.txt ve ardından "
                   "pip install --no-deps rapidocr-onnxruntime (ayrıntı: docs/ANALIZ_MODULLERI.md).")
    return None, None, _ENGINE_MSG


def reset_engine_cache() -> None:
    global _ENGINE, _ENGINE_NAME, _ENGINE_MSG
    _ENGINE, _ENGINE_NAME, _ENGINE_MSG = None, None, ""


def _band_crop(bgr: np.ndarray):
    """Kablo bandını yatay hale getirip kırpar; bulunamazsa tüm görüntü."""
    from winding.analysis import _locate_band

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    band = _locate_band(gray)
    if band is None:
        return bgr, None
    ang, d, (cx, cy) = band
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    y0, y1 = int(max(0, cy - 0.55 * d)), int(min(h, cy + 0.55 * d))
    return rot[y0:y1], ang


def _pad(img: np.ndarray) -> np.ndarray:
    """Kenar payı: metin algılayıcı kenara değen yazıyı kaçırır."""
    p = max(16, img.shape[0] // 4)
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)


def _enhance(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g = clahe.apply(g)
    if g.shape[0] < 64:   # çok küçük yazı: büyüt
        f = 64 / g.shape[0]
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def read_print(image: np.ndarray, catalog=None, engine=None) -> PrintReadResult:
    warnings = []
    if engine is None:
        engine, name, msg = get_engine()
    else:
        name, msg = "özel", ""
    if engine is None:
        return PrintReadResult(PrintInfo(""), (), None, None, (msg,))
    bgr = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    crop, ang = _band_crop(bgr)
    if ang is None:
        warnings.append("Kablo bandı bulunamadı; tüm görüntü okundu")
    # Denemeler: (yön, ön işlem). Ham görüntü önce: kontrast artırma boşlukları yutabiliyor.
    best = None
    # v0.31: bant bulunduysa yüzeyi düz şeride açılmış hali de denenir (kenarlara sıkışan harfler)
    sources = [("duz", crop)]
    if ang is not None:
        from ocr.unwrap import unwrap_band
        try:
            sources.append(("acilmis", unwrap_band(crop)))
        except ValueError:
            pass
    trials = [(src, img0, flip, enhance) for src, img0 in sources for flip in (False, True)
              for enhance in (False, True)]
    for src, img0, flip, enhance in trials:
        if best is not None and best[0][0] >= 4:
            break          # dört ana alan (üretici, aile, yapı, gerilim) bulundu
        img = cv2.rotate(img0, cv2.ROTATE_180) if flip else img0
        lines = engine(_pad(_enhance(img) if enhance else img))
        # soldan sağa sırala (kutu varsa)
        if lines and lines[0][2] is not None:
            lines = sorted(lines, key=lambda l: min(p[0] for p in l[2]))
        text = " ".join(l[0] for l in lines if l[0].strip())
        conf = float(np.mean([l[1] for l in lines])) if lines else 0.0
        info = parse_print(text)
        key = (info.found_fields, len(text) > 0)
        if best is None or key > best[0]:
            best = (key, info, conf, flip, src)
    (_, info, conf, flip, src) = best
    if flip:
        warnings.append("Baskı ters yönde okundu (180°)")
    if src == "acilmis":
        warnings.append("Baskı silindir yüzeyi düz şeride açılarak okundu")
    if not info.raw_text:
        warnings.append("Görüntüde okunabilir yazı bulunamadı (kabartma/aşınmış baskı, odak veya ışık)")
    matches = match_print(info, catalog) if catalog is not None else ()
    return PrintReadResult(info, matches, name, conf if info.raw_text else None, tuple(warnings))
