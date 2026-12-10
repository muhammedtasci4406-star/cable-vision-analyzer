"""v0.17 Üretim modu: GEÇ / KAL kararı (ISO 14253-1 karar kuralı: belirsizlik aralığı tamamen içeride → GEÇ,
tamamen dışarıda → KAL, sınırı kesiyorsa → BELİRSİZ) ve otomatik kayıt için kararlılık / numune değişimi izleme.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNCERTAIN = "UNCERTAIN"
    NO_SPEC = "NO_SPEC"
    NO_MM = "NO_MM"

    @property
    def label_tr(self) -> str:
        return {"PASS": "GEÇ", "FAIL": "KAL", "UNCERTAIN": "BELİRSİZ", "NO_SPEC": "SINIR YOK",
                "NO_MM": "mm ÖLÇEK YOK"}[self.value]

    @property
    def color(self) -> str:
        return {"PASS": "#1f9d3a", "FAIL": "#d02b2b", "UNCERTAIN": "#d08a00"}.get(self.value, "#6b6b6b")


@dataclass(frozen=True)
class Spec:
    lower_mm: float
    upper_mm: float
    label: str = ""

    @classmethod
    def from_nominal(cls, nominal: float, tol: float, label: str = "") -> "Spec":
        return cls(nominal - abs(tol), nominal + abs(tol), label or f"{nominal:g} ± {abs(tol):g} mm")


def decide(value_mm: float | None, u_mm: float | None, spec: Spec | None) -> Verdict:
    if spec is None:
        return Verdict.NO_SPEC
    if value_mm is None:
        return Verdict.NO_MM
    u = u_mm or 0.0
    lo, hi = value_mm - u, value_mm + u
    if lo >= spec.lower_mm and hi <= spec.upper_mm:
        return Verdict.PASS
    if hi < spec.lower_mm or lo > spec.upper_mm:
        return Verdict.FAIL
    return Verdict.UNCERTAIN


@dataclass
class Counters:
    total: int = 0
    by_verdict: dict[str, int] = field(default_factory=dict)

    def add(self, v: Verdict) -> None:
        self.total += 1
        self.by_verdict[v.value] = self.by_verdict.get(v.value, 0) + 1

    def text_tr(self) -> str:
        g = self.by_verdict
        rate = f" · verim %{100 * g.get('PASS', 0) / self.total:.1f}" if self.total else ""
        return (f"Toplam {self.total} · GEÇ {g.get('PASS', 0)} · KAL {g.get('FAIL', 0)} · "
                f"BELİRSİZ {g.get('UNCERTAIN', 0)}{rate}")


class AutoRecorder:
    """Kararlı ölçüm görülünce BİR kez kayıt ister; kablo çerçeveden çıkarılıp yenisi gelene kadar beklemeye geçer.

    ``feed(has_value, stable)`` True dönerse kayıt yapılmalı. Son ``window`` karenin en az ``min_stable``
    tanesi kararlıysa kayıt yapılır (canlı analiz saniyede birkaç kare olduğundan art arda koşulu çok katı).
    ``min_gap``: yeni numune için gereken art arda "değer yok" kare sayısı.
    """

    def __init__(self, min_stable: int = 3, window: int = 5, min_gap: int = 3) -> None:
        self.min_stable, self.window, self.min_gap = min_stable, window, min_gap
        self.reset()

    def reset(self) -> None:
        self._recent: list[bool] = []
        self._gap = self.min_gap          # başlangıçta ilk kablo kaydedilebilir
        self.armed = True

    def feed(self, has_value: bool, stable: bool) -> bool:
        if not has_value:
            self._recent.clear()
            self._gap += 1
            if self._gap >= self.min_gap:
                self.armed = True
            return False
        self._gap = 0
        self._recent = (self._recent + [bool(stable)])[-self.window:]
        if self.armed and sum(self._recent) >= self.min_stable:
            self.armed = False
            return True
        return False
