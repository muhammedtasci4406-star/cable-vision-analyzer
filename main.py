"""Cable Vision Analyzer başlangıç noktası.

Kullanım:
    python main.py                 # gerçek kamera(lar)
    python main.py --fake-camera   # donanımsız deneme (sentetik görüntü)
    python main.py --sim-camera    # sanal kablo + sanal kamera (SİMÜLASYON; her hazır kablo bir kamera)
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from logging.handlers import RotatingFileHandler

from config import DEFAULT_CONFIG, SOFTWARE_NAME, SOFTWARE_VERSION, AppConfig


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"{SOFTWARE_NAME} {SOFTWARE_VERSION}")
    parser.add_argument("--fake-camera", action="store_true", help="Sahte kamera ile çalıştır")
    parser.add_argument("--sim-camera", action="store_true",
                        help="Sanal kameralar: her hazır sanal kablo bir kamera (SİMÜLASYON)")
    parser.add_argument("--verbose", action="store_true", help="Ayrıntılı günlük")
    args = parser.parse_args(argv)

    config = DEFAULT_CONFIG
    setup_logging(config, args.verbose)

    # Qt içe aktarımları burada: çekirdek modüller Qt'siz test edilebilsin.
    from PyQt5.QtWidgets import QApplication

    from camera.camera_manager import opencv_capture_factory
    from camera.camera_worker import CameraController
    from interface.main_window import MainWindow, ensure_dirs

    ensure_dirs(config)
    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName(SOFTWARE_NAME)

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

    controller.start()
    window = MainWindow(controller, config)
    window.show()
    window.on_scan()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
