"""Ölçüm belirsizlik bütçesi (GUM yaklaşımı).

Bileşenler (her biri mm cinsinden STANDART belirsizlik, k=1):
* ``regression``   : pim regresyonu parametreleri + bu ölçümün kenar tekrarlanabilirliği (A tipi)
* ``reference``    : pim sertifikası (B tipi; sertifikadaki U / k)
* ``perspective``  : yan görünüşte perspektif artığı (B tipi, dikdörtgen dağılım: sınır/√3)
* ``distortion``   : mercek bozulması artığı (iç kalibrasyon RMS'i × ölçek; B tipi)
* ``temperature``  : sıcaklık farkı (çoğu kabloda ihmal edilebilir; isteğe bağlı)
* ``position``     : V-blok konum tekrarlanabilirliği (ayrı tekrar deneyinden; yoksa None = HESAPLANMADI)

Hesaplanmamış bileşen bütçeye 0 olarak girmez; ``missing`` listesinde raporlanır ve sonuç
"eksik bütçe" notu taşır. U = k·u_c (k = 2, ~%95).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

COVERAGE_K = 2.0


def perspective_bound_mm(d_mm: float, distance_mm: float) -> float:
    """Yan görünüşte silindirin teğet ışın büyümesi: D·(1/√(1−(R/Z)²) − 1). Düzeltilmezse sistematik sınır."""
    r = d_mm / 2
    if distance_mm <= r:
        raise ValueError("Mesafe yarıçaptan büyük olmalı")
    return d_mm * (1 / math.sqrt(1 - (r / distance_mm) ** 2) - 1)


def rectangular(bound: float) -> float:
    return abs(bound) / math.sqrt(3)


@dataclass
class UncertaintyBudget:
    components: dict[str, float | None] = field(default_factory=dict)
    k: float = COVERAGE_K

    def set(self, name: str, u_mm: float | None) -> "UncertaintyBudget":
        if u_mm is not None and (not math.isfinite(u_mm) or u_mm < 0):
            raise ValueError(f"{name}: belirsizlik negatif olmayan sonlu sayı olmalı")
        self.components[name] = u_mm
        return self

    @property
    def missing(self) -> list[str]:
        return [k for k, v in self.components.items() if v is None]

    @property
    def u_c(self) -> float:
        return math.sqrt(sum(v * v for v in self.components.values() if v is not None))

    @property
    def U(self) -> float:
        return self.k * self.u_c

    def dominant(self) -> str | None:
        vals = {k: v for k, v in self.components.items() if v is not None}
        return max(vals, key=vals.get) if vals else None

    def as_dict(self) -> dict:
        return {"components_mm": dict(self.components), "u_c_mm": self.u_c, "k": self.k, "U_mm": self.U,
                "missing": self.missing, "dominant": self.dominant(),
                "complete": not self.missing}
