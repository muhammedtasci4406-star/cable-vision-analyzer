"""Kamera teşhis aracı (GUI'siz).

Bağlı kameraları tarar; her biri için özellikleri, desteklenen çözünürlükleri
ve ölçülen okuma hızını raporlar. Çıktı JSON olarak kaydedilir; bu dosya
kamera bilgilerini (şartname SORU-1) belgelemek için geliştiriciye
gönderilebilir.

Kullanım (proje kök klasöründen):
    python -m tools.camera_probe
    python -m tools.camera_probe --backends DSHOW MSMF --frames 90 --out results/kamera_raporu.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2

from config import DEFAULT_CONFIG, PROJECT_ROOT, SOFTWARE_VERSION
from camera.camera_manager import CameraManager, opencv_capture_factory
from core.errors import CvaError


def measure_fps(manager: CameraManager, frames: int) -> dict:
    ok = fail = 0
    t0 = time.monotonic()
    while ok < frames and time.monotonic() - t0 < frames / 2.0 + 5:
        frame = manager.read()
        if frame is None:
            fail += 1
        else:
            ok += 1
    dt = time.monotonic() - t0
    return {"frames_ok": ok, "transient_failures": fail, "seconds": round(dt, 3),
            "measured_fps": round(ok / dt, 2) if dt > 0 else None}


def probe(backends: tuple[str, ...], max_index: int, frames: int, factory=opencv_capture_factory) -> dict:
    cfg = replace(DEFAULT_CONFIG.camera, backends=backends, max_probe_index=max_index)
    manager = CameraManager(cfg, factory)
    report: dict = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "software_version": SOFTWARE_VERSION,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "opencv": cv2.__version__,
        "cameras": [],
    }
    for info in manager.scan():
        entry: dict = {"camera_id": info.camera_id, "default_frame": [info.frame_width, info.frame_height]}
        try:
            manager.open(info.index, info.backend)  # tercih edilen 1920×1080 istenir
            supported = manager.probe_resolutions()
            props = manager.read_properties(supported)
            entry["properties"] = props.as_dict()
            entry["fps_test"] = measure_fps(manager, frames)
        except CvaError as exc:
            entry["error"] = exc.message_tr
        finally:
            manager.close()
        report["cameras"].append(entry)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kamera teşhis aracı")
    p.add_argument("--backends", nargs="+", default=list(DEFAULT_CONFIG.camera.backends))
    p.add_argument("--max-index", type=int, default=DEFAULT_CONFIG.camera.max_probe_index)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "kamera_raporu.json")
    a = p.parse_args(argv)
    report = probe(tuple(a.backends), a.max_index, a.frames)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nRapor kaydedildi: {a.out}")
    return 0 if report["cameras"] else 1


if __name__ == "__main__":
    sys.exit(main())
