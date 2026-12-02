"""Uzun bir hesabı (kalibrasyon, eğitim, anomali modeli kurma) arayüzü dondurmadan çalıştırır.

v0.14'te eklenen paneller için ortak yardımcı. Eski paneller kendi işçi sınıflarını kullanmaya devam eder
(çalışan kod değiştirilmedi).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PyQt5.QtCore import QObject, QThread, pyqtSignal

log = logging.getLogger(__name__)


class _Job(QObject):
    done = pyqtSignal(object, str)          # sonuç, hata metni ("" = başarılı)
    progress = pyqtSignal(str)

    def __init__(self, fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self) -> None:
        try:
            if "progress" in self.kwargs and self.kwargs["progress"] is True:
                self.kwargs["progress"] = self.progress.emit
            res = self.fn(*self.args, **self.kwargs)
            self.done.emit(res, "")
        except Exception as exc:  # noqa: BLE001 — hata kullanıcıya gösterilir
            log.exception("Arka plan işi başarısız")
            self.done.emit(None, f"{type(exc).__name__}: {exc}")


class TaskRunner(QObject):
    """Aynı anda tek iş. ``finished(sonuç, hata)``; ``progress(metin)`` (işe ``progress=True`` verilirse)."""

    finished = pyqtSignal(object, str)
    progress = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._job: _Job | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def start(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        if self.busy:
            return False
        self._thread = QThread(self)
        self._job = _Job(fn, args, kwargs)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.progress.connect(self.progress)
        self._job.done.connect(self._on_done)
        self._thread.start()
        return True

    def _on_done(self, res: Any, err: str) -> None:
        t, self._thread, self._job = self._thread, None, None
        if t is not None:
            t.quit()
            t.wait(5000)
        self.finished.emit(res, err)

    def wait_idle(self, timeout_ms: int = 30000) -> bool:
        if self._thread is None:
            return True
        from PyQt5.QtWidgets import QApplication

        waited = 0
        while self._thread is not None and waited < timeout_ms:
            QApplication.processEvents()
            QThread.msleep(10)
            waited += 10
        return self._thread is None
