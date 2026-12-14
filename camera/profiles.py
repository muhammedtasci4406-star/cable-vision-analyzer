"""Kamera profilleri (CVA 1.0 Faz 1).

Bir profil, bir kameranın açılış parametrelerini (indeks, arka uç, istenen çözünürlük) ve kullanıcının
ayarladığı özellik değerlerini saklar. Profil uygulanırken her ayar kameraya gönderilir ve
``CameraManager.set_property`` geri okumasıyla **gerçekten uygulanıp uygulanmadığı** ayrıca raporlanır;
uygulanmayan ayar başarılı sayılmaz.

Saklama: JSON dosyası (``results/kamera_profilleri.json``). Faz 6'da SQLAlchemy ``camera_profiles`` tablosuna
taşınacak; dosya biçimi o geçişte içe aktarılır. Qt içe aktarmaz.

Not: OpenCV kamera indeksi kalıcı bir kimlik değildir (USB yuvası değişirse başka kamera aynı indeksi alabilir).
Profil bu yüzden kamera kimliğini değil yalnızca "indeks + arka uç" bilgisini taşır ve uygulandığında
kullanıcıya hangi kameranın açıldığı gösterilir.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PROFILE_FORMAT_VERSION = 1

# Kullanıcının ayarlayabileceği özellikler (salt okunur genişlik/yükseklik/fps/fourcc hariç).
ADJUSTABLE_KEYS: tuple[str, ...] = (
    "autofocus", "focus", "auto_exposure", "exposure", "gain", "brightness", "contrast",
    "saturation", "sharpness", "auto_wb", "wb_temperature", "zoom",
)


class ProfileError(ValueError):
    """Profil dosyası okunamadı veya profil geçersiz."""


@dataclass(frozen=True)
class CameraProfile:
    name: str
    camera_index: int
    backend: str
    width: int                  # -1 → kameraya çözünürlük gönderilmez
    height: int
    properties: dict[str, float] = field(default_factory=dict)
    notes: str = ""
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))
    # v0.19 (Faz 2): profil uygulanınca etkinleştirilecek kalibrasyon kaydı ("" = yok). Kayıt, kamera ayarları
    # kayıttakilerle eşleşince (check_match) etkinleşir; eşleşmezse mm üretilmez.
    calibration_id: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ProfileError("Profil adı boş olamaz.")
        bad = [k for k in self.properties if k not in ADJUSTABLE_KEYS]
        if bad:
            raise ProfileError("Ayarlanamayan özellik: " + ", ".join(bad))
        for k, v in self.properties.items():
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ProfileError(f"'{k}' değeri sayı değil: {v!r}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraProfile":
        try:
            return cls(name=str(d["name"]), camera_index=int(d["camera_index"]), backend=str(d["backend"]),
                       width=int(d.get("width", -1)), height=int(d.get("height", -1)),
                       properties={str(k): float(v) for k, v in (d.get("properties") or {}).items()},
                       notes=str(d.get("notes", "")), created=str(d.get("created", "")),
                       calibration_id=str(d.get("calibration_id") or ""))
        except (KeyError, TypeError, ValueError) as exc:
            raise ProfileError(f"Profil kaydı bozuk: {exc}") from exc


def properties_from_readings(props: Any) -> dict[str, float]:
    """``CameraProperties`` içinden kameranın gerçekten bildirdiği (REPORTED) ayarlanabilir değerleri alır."""
    out: dict[str, float] = {}
    for r in getattr(props, "readings", ()):
        support = getattr(r.support, "value", r.support)
        if r.key in ADJUSTABLE_KEYS and support == "REPORTED" and r.value is not None:
            out[r.key] = float(r.value)
    return out


class ProfileStore:
    """JSON dosyasında isimle anahtarlanmış profiller. Yazma atomiktir (geçici dosya + değiştir)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, CameraProfile]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError(f"Kamera profil dosyası okunamadı ({self.path}): {exc}") from exc
        if not isinstance(data, dict) or "profiles" not in data:
            raise ProfileError(f"Kamera profil dosyası beklenen biçimde değil: {self.path}")
        out: dict[str, CameraProfile] = {}
        for item in data["profiles"]:
            p = CameraProfile.from_dict(item)
            out[p.name] = p
        return out

    def names(self) -> list[str]:
        return sorted(self.load())

    def get(self, name: str) -> CameraProfile | None:
        return self.load().get(name)

    def save(self, profile: CameraProfile) -> None:
        profiles = self.load()
        profiles[profile.name] = profile
        self._write(profiles)
        log.info("Kamera profili kaydedildi: %s", profile.name)

    def delete(self, name: str) -> bool:
        profiles = self.load()
        if profiles.pop(name, None) is None:
            return False
        self._write(profiles)
        log.info("Kamera profili silindi: %s", name)
        return True

    def _write(self, profiles: dict[str, CameraProfile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": PROFILE_FORMAT_VERSION,
                   "profiles": [p.as_dict() for p in sorted(profiles.values(), key=lambda p: p.name)]}
        fd, tmp = tempfile.mkstemp(prefix=".kamera_profil_", suffix=".json", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
