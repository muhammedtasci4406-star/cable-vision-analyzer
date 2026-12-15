"""Cable Vision Analyzer başlangıç noktası.

Kullanım:
    python main.py                 # gerçek kamera(lar)
    python main.py --fake-camera   # donanımsız deneme (sentetik görüntü)
    python main.py --sim-camera    # sanal kablo + sanal kamera (SİMÜLASYON; her hazır kablo bir kamera)
    python main.py --check         # yalnızca ortam denetimi (Python, paket sürümleri, çakışmalar)

Program pencere açmadan kapanırsa: konsoldaki "[başlatma]" satırları ve logs/cable_vision.log son adımı gösterir.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
import traceback
from dataclasses import replace
from logging.handlers import RotatingFileHandler
from pathlib import Path

# v0.17: kurulu (PyInstaller, konsolsuz) sürümde stdout/stderr None olur; print/argparse çökmesin
if sys.stdout is None or sys.stderr is None:
    import os as _os
    _null = open(_os.devnull, "w", encoding="utf-8")   # noqa: SIM115
    sys.stdout = sys.stdout or _null
    sys.stderr = sys.stderr or _null

from config import DEFAULT_CONFIG, SOFTWARE_NAME, SOFTWARE_VERSION, AppConfig
from core.startup_check import (check_environment, enable_fault_logging, install_exception_hooks,
                                prepare_onnxruntime, previous_crash, probe_onnxruntime, show_error_dialog)

log = logging.getLogger("main")


def setup_logging(config: AppConfig, verbose: bool = False) -> None:
    config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            config.paths.logs_dir / "cable_vision.log",
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        ),
        logging.StreamHandler(sys.stderr),
    ]
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s",
        handlers=handlers,
    )


def _say(msg: str) -> None:
    """Başlatma adımı: hem konsola (anında) hem günlüğe."""
    log.info("[başlatma] %s", msg)


def main(argv: list[str] | None = None) -> int:
    if (argv if argv is not None else sys.argv[1:])[:1] == ["--ort-probe"]:
        # v0.17: kurulu sürümde onnxruntime denemesi bu exe'nin kendisiyle yapılır (python -c yok)
        import onnxruntime as o
        o.get_available_providers()
        print(o.__version__)
        return 0
    if (argv if argv is not None else sys.argv[1:])[:1] == ["--self-test"]:
        # v0.25: kurulum öz-denetimi (veritabanı geçişi, kayıt, Excel/PDF, grafik, ONNX); kamera açmaz
        # Kurulu sürüm penceresiz (console=False) olduğundan sonuç ayrıca logs/oz_denetim.txt'ye yazılır.
        from core.self_test import run as self_test
        out = DEFAULT_CONFIG.paths.logs_dir / "oz_denetim.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            def say(line: str) -> None:
                fh.write(line + "\n")
                fh.flush()
                if sys.stdout is not None:
                    try:
                        print(line, flush=True)
                    except UnicodeEncodeError:
                        print(line.encode("ascii", "replace").decode(), flush=True)
            return self_test(say)
    parser = argparse.ArgumentParser(description=f"{SOFTWARE_NAME} {SOFTWARE_VERSION}")
    parser.add_argument("--fake-camera", action="store_true", help="Sahte kamera ile çalıştır")
    parser.add_argument("--sim-camera", action="store_true",
                        help="Sanal kameralar: her hazır sanal kablo bir kamera (SİMÜLASYON)")
    parser.add_argument("--verbose", action="store_true", help="Ayrıntılı günlük")
    parser.add_argument("--check", action="store_true", help="Yalnızca ortam denetimi yap ve çık")
    args = parser.parse_args(argv)

    config = DEFAULT_CONFIG
    setup_logging(config, args.verbose)
    log_path = config.paths.logs_dir / "cable_vision.log"
    crash_file = enable_fault_logging(config.paths.logs_dir)
    _say(f"{SOFTWARE_NAME} {SOFTWARE_VERSION} başlatılıyor (günlük: {log_path})")
    if crash_file:
        _say(f"Yerel çökme kaydı: {crash_file}")
    prev = previous_crash(config.paths.logs_dir)
    if prev:
        log.warning("[başlatma] Önceki çalıştırma yerel bir çökmeyle kapanmış "
                    "(logs/cokme_kaydi_onceki.log). Son satırlar:\n%s", prev[-1500:])

    env = check_environment()
    for line in env.as_text().splitlines():
        _say(line)
    if args.check:
        if "onnxruntime" in env.versions:
            ok, ort_msg = probe_onnxruntime()
            (log.info if ok else log.warning)("[başlatma] %s", ort_msg)
        return 0 if env.ok else 2
    if not env.ok:
        msg = ("Gerekli paketler kurulu değil: " + ", ".join(env.missing)
               + "\nŞu komutu çalıştırın:\n  " + env.install_hint())
        log.error(msg)
        return 2

    try:
        return _run(args, argv, config, log_path)
    except Exception as exc:                 # noqa: BLE001 – başlangıç hatası görünür olmalı
        details = traceback.format_exc()
        log.critical("Program başlatılamadı:\n%s", details)
        show_error_dialog(f"{SOFTWARE_NAME} başlatılamadı", f"{type(exc).__name__}: {exc}\n\n"
                          f"Ayrıntı günlükte: {log_path}", details)
        return 1


def _run(args: argparse.Namespace, argv: list[str] | None, config: AppConfig, log_path: Path) -> int:
    # onnxruntime PyQt5'ten ÖNCE: Windows'ta DLL sırası çökmeye yol açabiliyor (core/startup_check.py).
    _say("onnxruntime denetleniyor…")
    state, msg = prepare_onnxruntime(importlib.util.find_spec("onnxruntime") is not None)
    (log.warning if state == "engellendi" else log.info)("[başlatma] %s", msg)

    # Qt içe aktarımları burada: çekirdek modüller Qt'siz test edilebilsin.
    _say("PyQt5 yükleniyor…")
    from PyQt5.QtWidgets import QApplication

    _say("OpenCV / NumPy yükleniyor…")
    import cv2
    import numpy

    _say(f"OpenCV {cv2.__version__}, NumPy {numpy.__version__}")
    _say("Arayüz modülleri yükleniyor…")
    from camera.camera_manager import opencv_capture_factory
    from camera.camera_worker import CameraController
    from interface.main_window import MainWindow, ensure_dirs

    ensure_dirs(config)
    _say("Qt uygulaması oluşturuluyor…")
    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName(SOFTWARE_NAME)
    install_exception_hooks(log_path)

    if args.sim_camera:
        from camera.fake_capture import FakeCameraFactory, FakeDevice
        from simulation.cable_model import PRESETS
        from simulation.live_scene import SimulationScene

        devices = {}
        for i, spec in enumerate(PRESETS.values()):
            sc = SimulationScene(spec, fixture=False, seed=i)
            devices[i] = FakeDevice(width=sc.cam.width, height=sc.cam.height, supported_resolutions=(
                (sc.cam.width, sc.cam.height),), backend_name="SIM", frame_source=sc.frame_source)
        cam_config = replace(config.camera, backends=("FAKE",))
        controller = CameraController(cam_config, FakeCameraFactory(devices), grab_interval_ms=33)
    elif args.fake_camera:
        from camera.fake_capture import FakeCameraFactory, FakeDevice

        factory = FakeCameraFactory(
            {0: FakeDevice(), 1: FakeDevice(width=640, height=480, pattern="round"),
             2: FakeDevice(width=1280, height=720, pattern="ring"),
             3: FakeDevice(width=1280, height=720, pattern="braid"),
             4: FakeDevice(width=1280, height=720, pattern="section"),
             5: FakeDevice(width=1280, height=720, pattern="print")}
        )
        cam_config = replace(config.camera, backends=("FAKE",))
        controller = CameraController(cam_config, factory, grab_interval_ms=33)
    else:
        controller = CameraController(config.camera, opencv_capture_factory)

    _say("Kamera iş parçacığı başlatılıyor…")
    controller.start()
    _say("Ana pencere oluşturuluyor…")
    window = MainWindow(controller, config)
    window.show()
    _say("Pencere açıldı.")
    window.on_scan()
    code = app.exec_()
    _say(f"Program kapandı (çıkış kodu {code}).")
    return code


if __name__ == "__main__":
    sys.exit(main())
