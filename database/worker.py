"""``DatabaseWorker``: veritabanı işlerini arayüz iş parçacığı dışında, SIRAYLA çalıştırır (Faz 6).

İş = ``fn(repo) -> sonuç`` (``repo``: o iş için açılan ``MeasurementRepository``). Sonuç
``finished(anahtar, sonuç)``, hata ``failed(anahtar, mesaj)`` sinyaliyle arayüze döner; hata yutulmaz, günlüğe de
yazılır. Kendi ``QThreadPool``'u (tek iş parçacığı) kullanır: havuz yok edilirken işlerin bitmesini bekler, bu
yüzden kapanışta "çalışan iş parçacığı yok edildi" çökmesi olmaz.

Geçmiş grafiği ve Excel raporu bunu kullanır. Ölçüm kaydı (``ProjectDB.add_measurement``) birkaç ms sürdüğü ve
kimliği hemen gerektiği için arayüz iş parçacığında kalır.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

log = logging.getLogger(__name__)


class _Job(QRunnable):
    def __init__(self, owner: "DatabaseWorker", key: str, fn: Callable[[Any], Any]) -> None:
        super().__init__()
        self.owner, self.key, self.fn = owner, key, fn
        self.setAutoDelete(True)

    def run(self) -> None:
        from database.repository import MeasurementRepository

        repo = None
        try:
            repo = MeasurementRepository.open(self.owner.db_path)
            res = self.fn(repo)
        except Exception as exc:          # iş hatası arayüze ve günlüğe gider
            log.exception("Veritabanı işi başarısız: %s", self.key)
            self.owner.failed.emit(self.key, f"{type(exc).__name__}: {exc}")
        else:
            self.owner.finished.emit(self.key, res)
        finally:
            if repo is not None:
                repo.close()


class DatabaseWorker(QObject):
    finished = pyqtSignal(str, object)
    failed = pyqtSignal(str, str)

    def __init__(self, db_path: str | Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.db_path = str(db_path)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)            # sıralı: sonuçlar gönderildiği sırayla gelir
        self.pending = 0
        self.finished.connect(self._done)
        self.failed.connect(self._done)

    def _done(self, *_a) -> None:
        self.pending = max(0, self.pending - 1)

    def submit(self, key: str, fn: Callable[[Any], Any]) -> None:
        self.pending += 1
        self.pool.start(_Job(self, key, fn))

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        self.pool.clear()                          # başlamamış işler atılır
        return self.pool.waitForDone(timeout_ms)
