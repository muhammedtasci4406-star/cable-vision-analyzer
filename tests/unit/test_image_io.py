import json

import numpy as np
import pytest

from core.errors import ImageSaveError
from core.image_io import load_image, save_png


def _random_image(shape=(120, 160, 3), dtype=np.uint8):
    rng = np.random.default_rng(42)
    hi = 256 if dtype == np.uint8 else 65536
    return rng.integers(0, hi, size=shape, dtype=dtype)


@pytest.mark.parametrize(
    "shape,dtype",
    [((120, 160, 3), np.uint8), ((120, 160), np.uint8), ((60, 80), np.uint16), ((50, 70, 4), np.uint8)],
)
def test_png_roundtrip_is_lossless(tmp_path, shape, dtype):
    img = _random_image(shape, dtype)
    p = save_png(tmp_path / "a.png", img)
    back = load_image(p, unchanged=True)
    assert back.dtype == img.dtype and np.array_equal(back, img)


def test_unicode_path_turkish_characters(tmp_path):
    img = _random_image()
    target = tmp_path / "Ölçüm_çğışöü İĞ" / "görüntü_ş.png"
    save_png(target, img, metadata={"operatör": "Çağrı", "değer": None})
    assert target.exists()
    assert np.array_equal(load_image(target, unchanged=True), img)
    meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["operatör"] == "Çağrı" and meta["değer"] is None


def test_no_temp_file_left_behind(tmp_path):
    save_png(tmp_path / "x.png", _random_image())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.png"]


@pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8), np.zeros((4, 4), np.float32)])
def test_invalid_images_rejected(tmp_path, bad):
    with pytest.raises(ImageSaveError):
        save_png(tmp_path / "x.png", bad)


def test_wrong_extension_rejected(tmp_path):
    with pytest.raises(ImageSaveError):
        save_png(tmp_path / "x.jpg", _random_image())


def test_unwritable_location_gives_turkish_error(tmp_path):
    blocker = tmp_path / "dosya"
    blocker.write_text("x")
    with pytest.raises(ImageSaveError) as ei:
        save_png(blocker / "alt" / "x.png", _random_image())
    assert "yazılamadı" in ei.value.message_tr
