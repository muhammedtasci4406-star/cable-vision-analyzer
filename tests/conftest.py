"""Ortak test ayarları.

* Qt testleri ekransız (offscreen) çalışır.
* ``hardware`` işaretli testler varsayılan olarak atlanır; gerçek kamera
  bağlıyken ``pytest --run-hardware`` ile çalıştırılır.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-hardware", action="store_true", help="Gerçek kamera testlerini çalıştır")
    parser.addoption("--camera-index", type=int, default=0, help="Donanım testlerinde kamera indeksi")
    parser.addoption("--camera-backend", default=None, help="DSHOW, MSMF, V4L2 veya ANY")
    parser.addoption("--manual", action="store_true", help="Elle müdahale gerektiren testler (USB çıkarma)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-hardware"):
        return
    skip = pytest.mark.skip(reason="Gerçek kamera gerekir: pytest --run-hardware")
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip)
