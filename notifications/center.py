"""Ayrı bildirim mekanizması (Qt'den bağımsız çekirdek).

* Bildirimler sonuç ekranından ayrı olarak abonelere (uyarı paneli, masaüstü
  bildirimi) iletilir.
* Aynı durum için sürekli bildirim gönderilmez: bir anahtar (``key``) yayımlandıktan
  sonra durum kesintisiz sürdükçe tekrar gönderilmez. Durum ``gap_s`` saniye
  görülmeyip yeniden ortaya çıkarsa ve son gönderimden bu yana ``cooldown_s``
  geçtiyse yeniden gönderilir. Daha yüksek önem düzeyine çıkan durum hemen gönderilir.
* Her bildirim (bastırılan tekrarlar dahil, sayaç olarak) SQLite geçmişine yazılır.
"""

from __future__ import annotations

import datetime as _dt
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Callable


class Level(IntEnum):
    BILGI = 10
    YUKSEK_ESLESME = 20
    UYARI = 30
    HATA = 40

    @property
    def label_tr(self) -> str:
        return {10: "BİLGİ", 20: "YÜKSEK EŞLEŞME", 30: "UYARI", 40: "HATA"}[int(self)]


@dataclass(frozen=True)
class Notification:
    key: str                      # tekrar engelleme anahtarı, ör. "HIGH_MATCH:HES_KABLO_N2XY_4X16_0-6_1_KV"
    level: Level
    title: str
    message: str
    code: str                     # kural kodu, ör. "HIGH_MATCH"
    data: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.level.label_tr}: {self.message}"


@dataclass
class _KeyState:
    last_seen: float
    last_sent: float
    level: Level
    count: int = 0


class NotificationCenter:
    def __init__(self, history_path: str | os.PathLike[str] | None = None, cooldown_s: float = 300.0,
                 gap_s: float = 5.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.cooldown_s = cooldown_s
        self.gap_s = gap_s
        self.clock = clock
        self._state: dict[str, _KeyState] = {}
        self._subscribers: list[Callable[[Notification], None]] = []
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(history_path) if history_path else ":memory:", check_same_thread=False)
        if history_path:
            Path(history_path).parent.mkdir(parents=True, exist_ok=True)
        with self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "first_time TEXT, last_time TEXT, level INTEGER, code TEXT, key TEXT, title TEXT, "
                "message TEXT, sent INTEGER, repeats INTEGER DEFAULT 0)")

    def subscribe(self, callback: Callable[[Notification], None]) -> None:
        self._subscribers.append(callback)

    def publish(self, n: Notification) -> bool:
        """Bildirimi gönderir; tekrar sayıldıysa False döner (geçmişte sayaç artar)."""
        now = self.clock()
        wall = _dt.datetime.now().isoformat(timespec="seconds")
        with self._lock:
            st = self._state.get(n.key)
            if st is None:
                send = True
            elif n.level > st.level:
                send = True                                       # önem arttı
            else:
                resumed = now - st.last_seen > self.gap_s         # durum kesilip yeniden başladı
                send = resumed and now - st.last_sent >= self.cooldown_s
            if send:
                self._state[n.key] = _KeyState(now, now, n.level, 1)
                with self._db:
                    self._db.execute(
                        "INSERT INTO history (first_time, last_time, level, code, key, title, message, sent) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
                        (wall, wall, int(n.level), n.code, n.key, n.title, n.message))
            else:
                st.last_seen = now
                st.count += 1
                with self._db:
                    self._db.execute(
                        "UPDATE history SET repeats = repeats + 1, last_time = ? WHERE id = "
                        "(SELECT MAX(id) FROM history WHERE key = ?)", (wall, n.key))
        if send:
            for cb in list(self._subscribers):
                try:
                    cb(n)
                except Exception:  # bir abone hatası diğerlerini durdurmaz
                    import logging
                    logging.getLogger(__name__).exception("Bildirim abonesi hatası")
        return send

    def history(self, limit: int = 200) -> list[dict]:
        cur = self._db.execute("SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def clear_history(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM history")
            self._state.clear()

    def close(self) -> None:
        self._db.close()
