"""Varsayılan uygulama ayarları ve yollar.

Kamera modeli henüz bilinmediği için hiçbir kamera özelliği sabit kodlanmaz;
buradaki değerler yalnızca *istenen* başlangıç ayarlarıdır. Gerçek değerler
bağlantı sırasında kameradan okunur.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

SOFTWARE_NAME = "Cable Vision Analyzer"
SOFTWARE_VERSION = "0.24.0"

PROJECT_ROOT = Path(__file__).resolve().parent


def _data_root() -> Path:
    """Yazılabilir veri kökü (results, logs, dataset, models).

    Kaynaktan çalışırken proje klasörüdür (önceki sürümlerle aynı). Kurulu (PyInstaller) sürümde Program Files
    yazılamaz; bu yüzden %LOCALAPPDATA%\\CableVisionAnalyzer kullanılır. ``CVA_DATA_DIR`` ortam değişkeni ikisini de ezer.
    """
    import os
    env = os.environ.get("CVA_DATA_DIR")
    if env:
        return Path(env)
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "CableVisionAnalyzer"
    return PROJECT_ROOT


DATA_ROOT = _data_root()


def default_backends() -> tuple[str, ...]:
    """Platforma göre denenecek OpenCV arka uçları (öncelik sırasıyla)."""
    if sys.platform.startswith("win"):
        # DirectShow: ayar (odak/pozlama) desteği genelde daha iyi, açılışı hızlı.
        # MSMF: Windows varsayılanı; bazı kameralarda yüksek çözünürlükte daha kararlı.
        return ("DSHOW", "MSMF")
    if sys.platform.startswith("linux"):
        return ("V4L2",)
    return ("ANY",)


@dataclass(frozen=True)
class CameraConfig:
    preferred_width: int = 1920
    preferred_height: int = 1080
    # USB kameralar 1080p'de sıkıştırmasız (YUY2) formatta çoğunlukla 5–15 FPS verir; MJPG ile 30 FPS.
    # Boş metin → format isteği gönderilmez. Kamera kabul etmezse sessizce varsayılana döner.
    preferred_fourcc: str = "MJPG"
    preferred_fps: float = 30.0
    # Kamera taramasında denenecek en yüksek indeks (0..max_probe_index-1)
    max_probe_index: int = 5
    backends: tuple[str, ...] = field(default_factory=default_backends)
    # Bu kadar ardışık okuma hatasında bağlantı kopmuş kabul edilir
    disconnect_fail_threshold: int = 15
    # Kare gelmeden bu süre (s) geçerse bağlantı kopmuş kabul edilir
    disconnect_timeout_s: float = 3.0
    # CVA 1.0 Faz 1: bağlantı koparsa aynı kamera aynı ayarlarla kendiliğinden yeniden açılır.
    # Bekleme süreleri sırayla kullanılır, sonuncusu tekrarlanır. Kullanıcı kamerayı kapatırsa denemeler durur.
    auto_reconnect: bool = True
    reconnect_delays_s: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    reconnect_max_attempts: int = 15
    # Önizleme için GUI'ye gönderilecek en yüksek kare hızı
    preview_max_fps: float = 30.0
    # Desteklenen çözünürlüklerin tespiti için denenen adaylar
    candidate_resolutions: tuple[tuple[int, int], ...] = (
        (640, 480),
        (800, 600),
        (1024, 768),
        (1280, 720),
        (1280, 960),
        (1600, 1200),
        (1920, 1080),
        (2560, 1440),
        (3840, 2160),
    )


@dataclass(frozen=True)
class MeasurementRangeConfig:
    """Şartname SORU-2: başlangıç tasarım aralığı, kesin ürün sınırı değildir."""

    min_diameter_mm: float = 2.0
    max_diameter_mm: float = 30.0


@dataclass(frozen=True)
class PathsConfig:
    results_dir: Path = DATA_ROOT / "results"
    captures_dir: Path = DATA_ROOT / "results" / "captures"
    logs_dir: Path = DATA_ROOT / "logs"
    catalog_db: Path | None = None          # None → results_dir / "kablo_katalogu.sqlite"
    notifications_db: Path | None = None    # None → results_dir / "bildirim_gecmisi.sqlite"
    workspace_db: Path | None = None        # None → results_dir / "calisma_alani.sqlite"
    dataset_dir: Path | None = None         # None → results_dir/../dataset/round_objects
    models_dir: Path | None = None          # None → results_dir/../models

    def workspace_db_path(self) -> Path:
        return Path(self.workspace_db) if self.workspace_db else Path(self.results_dir) / "calisma_alani.sqlite"

    def dataset_dir_path(self) -> Path:
        return Path(self.dataset_dir) if self.dataset_dir else Path(self.results_dir).parent / "dataset" / "round_objects"

    def user_model_path(self) -> Path:
        return (Path(self.models_dir) if self.models_dir else Path(self.results_dir).parent / "models") \
            / "round_verifier_user.npz"

    def catalog_db_path(self) -> Path:
        return Path(self.catalog_db) if self.catalog_db else Path(self.results_dir) / "kablo_katalogu.sqlite"

    def notifications_db_path(self) -> Path:
        return (Path(self.notifications_db) if self.notifications_db
                else Path(self.results_dir) / "bildirim_gecmisi.sqlite")


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    measurement_range: MeasurementRangeConfig = field(default_factory=MeasurementRangeConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


DEFAULT_CONFIG = AppConfig()
