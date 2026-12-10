"""v0.15.1: başlangıç ortam denetimi ve görünür hata bildirimi."""

from __future__ import annotations

import logging
import sys

import main as app_main
from core import startup_check as sc


def _versions(installed: dict[str, str]):
    return lambda name: installed.get(name)


def test_missing_packages_are_reported_with_install_hint():
    rep = sc.check_environment(find_spec=lambda m: None if m in ("PyQt5", "cv2") else object(),
                               dist_version=_versions({}), version_info=(3, 11, 9))
    assert not rep.ok and rep.missing == ["opencv-python-headless", "PyQt5"]
    txt = rep.as_text()
    assert "EKSİK PAKETLER" in txt and "-m pip install -r" in txt and "requirements.txt" in txt
    assert not any("test edilmedi" in w for w in rep.warnings)          # 3.11 test edilen sürüm


def test_gui_opencv_conflict_and_untested_python_warn():
    rep = sc.check_environment(find_spec=lambda m: object(),
                               dist_version=_versions({"opencv-python": "4.10.0", "opencv-python-headless": "4.10.0"}),
                               version_info=(3, 14, 0))
    assert rep.ok
    w = " ".join(rep.warnings)
    assert "opencv-python kurulu" in w and "uninstall" in w and "Birden fazla OpenCV" in w
    assert "3.14 ile test edilmedi" in w
    old = sc.check_environment(find_spec=lambda m: object(), dist_version=_versions({}), version_info=(3, 9, 1))
    assert "desteklenmiyor" in old.warnings[0]


def test_main_check_mode_and_missing_package_exit(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(app_main, "setup_logging", lambda *a, **k: None)
    monkeypatch.setattr(app_main, "enable_fault_logging", lambda d: None)
    assert app_main.main(["--check"]) == 0
    assert "[başlatma] Python" in caplog.text
    missing = sc.EnvReport(python="3.11.9", executable=sys.executable, platform="x", missing=["PyQt5"])
    monkeypatch.setattr(app_main, "check_environment", lambda: missing)
    assert app_main.main([]) == 2
    assert "Gerekli paketler kurulu değil: PyQt5" in caplog.text


def test_startup_exception_is_logged_and_shown(monkeypatch, caplog):
    shown = []
    monkeypatch.setattr(app_main, "setup_logging", lambda *a, **k: None)
    monkeypatch.setattr(app_main, "enable_fault_logging", lambda d: None)

    def boom(*_a, **_k):
        raise RuntimeError("deneme hatası")

    monkeypatch.setattr(app_main, "_run", boom)
    monkeypatch.setattr(app_main, "show_error_dialog", lambda t, x, d="": shown.append((t, x, d)) or True)
    assert app_main.main(["--fake-camera"]) == 1
    assert "Program başlatılamadı" in caplog.text and "deneme hatası" in caplog.text
    assert shown and "RuntimeError: deneme hatası" in shown[0][1] and "Traceback" in shown[0][2]


def test_exception_hook_logs_and_shows_dialog(qtbot, monkeypatch, caplog):
    shown = []
    old_hook, old_thread = sys.excepthook, sc.threading.excepthook
    monkeypatch.setattr(sc, "show_error_dialog", lambda t, x, d="": shown.append(x) or True)
    try:
        sc.install_exception_hooks()
        try:
            raise ValueError("slot hatası")
        except ValueError:
            sys.excepthook(*sys.exc_info())
    finally:
        sys.excepthook, sc.threading.excepthook = old_hook, old_thread
    assert "Yakalanmamış hata" in caplog.text and shown == ["ValueError: slot hatası"]


# --- v0.15.2: onnxruntime koruması ---------------------------------------------------------------------------
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def ort_unblocked(monkeypatch):
    monkeypatch.delenv(sc.NO_ORT_ENV, raising=False)
    sc.block_onnxruntime(None)
    yield
    sc.block_onnxruntime(None)


def _crash_run(*_a, **_k):          # Windows "access violation" çıkış kodu
    return subprocess.CompletedProcess([], 3221225477, "", "Windows fatal exception: access violation")


def test_crashing_onnxruntime_is_blocked_not_imported(ort_unblocked):
    imported = []
    state, msg = sc.prepare_onnxruntime(True, run=_crash_run, importer=lambda: imported.append(1))
    assert state == "engellendi" and not imported
    assert "0xc0000005" in msg and "OpenCV dnn" in msg and "Visual C++" in msg
    assert sc.onnxruntime_blocked() and "çöktü" in sc.onnxruntime_blocked()


def test_working_onnxruntime_is_preimported(ort_unblocked):
    imported = []
    ok_run = lambda *_a, **_k: subprocess.CompletedProcess([], 0, "1.32.0\n", "")   # noqa: E731
    state, msg = sc.prepare_onnxruntime(True, run=ok_run, importer=lambda: imported.append(1))
    assert state == "hazir" and imported == [1] and "1.32.0" in msg and sc.onnxruntime_blocked() is None
    assert sc.prepare_onnxruntime(False, run=_crash_run)[0] == "yok"


def test_env_var_disables_onnxruntime(ort_unblocked, monkeypatch):
    monkeypatch.setenv(sc.NO_ORT_ENV, "1")
    called = []
    state, _ = sc.prepare_onnxruntime(True, run=lambda *a, **k: called.append(1))
    assert state == "kapali" and not called


def test_real_probe_runs_in_subprocess(ort_unblocked):
    pytest.importorskip("onnxruntime")
    ok, msg = sc.probe_onnxruntime()
    assert ok and "ayrı süreçte" in msg


def test_blocked_onnxruntime_falls_back_to_opencv_dnn(ort_unblocked):
    from ai.yolo_runtime import YoloCableSegmenter

    sc.block_onnxruntime("test: çöktü")
    seg = YoloCableSegmenter()                    # pakette gelen sentetik model
    assert seg.available and seg._m.engine.startswith("opencv")
    assert seg.detect(np.zeros((480, 640, 3), np.uint8)) is not None


# --- v0.16 -------------------------------------------------------------------------------------------------


def test_lock_file_parsed_and_differences_reported(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text("# yorum\nnumpy==2.2.6\nPyQt5==5.15.11  # not\nonnxruntime==1.22.1\n", encoding="utf-8")
    parsed = sc.load_lock(lock)
    assert parsed == {"numpy": "2.2.6", "pyqt5": "5.15.11", "onnxruntime": "1.22.1"}
    diff = sc.lock_differences({"numpy": "2.2.6", "PyQt5": "5.15.10", "onnxruntime": "1.32.0"}, parsed)
    assert diff == ["onnxruntime kurulu 1.32.0, önerilen 1.22.1", "pyqt5 kurulu 5.15.10, önerilen 5.15.11"]
    assert sc.load_lock(tmp_path / "yok.txt") == {}


def test_repo_lock_file_covers_required_packages():
    lock = sc.load_lock()
    for _mod, pip_name in sc.REQUIRED:
        assert pip_name.lower() in lock, pip_name


def test_fault_log_always_written_and_previous_crash_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(sc.faulthandler, "enable", lambda **k: None)
    logs = tmp_path / "logs"
    assert sc.enable_fault_logging(logs) == logs / sc.CRASH_LOG
    assert sc.previous_crash(logs) is None
    sc._fault_file.close()
    (logs / sc.CRASH_LOG).write_text("Windows fatal exception: access violation\n", encoding="utf-8")
    assert sc.enable_fault_logging(logs) == logs / sc.CRASH_LOG       # yeni çalıştırma
    sc._fault_file.close()
    assert "access violation" in sc.previous_crash(logs)
    assert (logs / sc.CRASH_LOG).read_text(encoding="utf-8") == ""
