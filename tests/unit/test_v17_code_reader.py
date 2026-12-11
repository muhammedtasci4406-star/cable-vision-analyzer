import cv2
import numpy as np
import pytest

from core.code_reader import read_codes, sample_code_from


def _qr_image(text: str, scale: int = 8) -> np.ndarray:
    q = cv2.QRCodeEncoder.create().encode(text)
    q = cv2.resize(q, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    img = np.full((q.shape[0] + 200, q.shape[1] + 300, 3), 255, np.uint8)
    img[100:100 + q.shape[0], 150:150 + q.shape[1]] = q[..., None]
    return img


@pytest.mark.skipif(not hasattr(cv2, "QRCodeEncoder"), reason="OpenCV QR kodlayıcı yok")
def test_reads_qr_label():
    codes = read_codes(_qr_image("MAKARA-2026-0042\nN2XY 3x2,5"))
    assert codes and codes[0].kind == "QR" and codes[0].text.startswith("MAKARA-2026-0042")
    assert sample_code_from(codes[0].text) == "MAKARA-2026-0042"


def test_blank_image_has_no_codes():
    assert read_codes(np.full((300, 400, 3), 200, np.uint8)) == []
    assert sample_code_from("  \n") == ""
