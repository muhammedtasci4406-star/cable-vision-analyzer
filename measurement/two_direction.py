"""v0.17 İki yönlü ölçüm: kablo 0° ve 90° döndürülerek iki kez ölçülür (mikrometre protokolüyle aynı).

Sonuç: ortalama çap, iki yön farkı ve ovalite (%) = |D0 − D90| / ortalama × 100. Belirsizlik:
U_ort = ½·√(U0² + U90²) (iki bağımsız ölçüm). Not: yan görünüşte tek yönden bakılır; iki yön, kesitin
iki eksenini ayrı ayrı örnekler. Ölçek yoksa değerler px olarak tutulur.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DirectionReading:
    angle_deg: int
    value: float
    unit: str                      # "mm" veya "px"
    expanded_uncertainty: float | None = None
    calibration_id: str | None = None


@dataclass
class TwoDirectionMeasurement:
    readings: list[DirectionReading] = field(default_factory=list)

    ANGLES = (0, 90)

    @property
    def next_angle(self) -> int | None:
        return self.ANGLES[len(self.readings)] if len(self.readings) < len(self.ANGLES) else None

    @property
    def complete(self) -> bool:
        return len(self.readings) == len(self.ANGLES)

    def reset(self) -> None:
        self.readings.clear()

    def add(self, value: float | None, unit: str, expanded_uncertainty: float | None = None,
            calibration_id: str | None = None) -> DirectionReading:
        if self.complete:
            raise ValueError("İki yön zaten ölçüldü; yeniden başlatın.")
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError("Geçerli çap ölçümü yok.")
        if self.readings:
            first = self.readings[0]
            if first.unit != unit:
                raise ValueError(f"Birimler farklı ({first.unit} / {unit}): iki yön aynı ölçekle ölçülmeli.")
            if first.calibration_id != calibration_id:
                raise ValueError("Ölçek iki yön arasında değişti; yeniden başlatın.")
        r = DirectionReading(self.next_angle, float(value), unit, expanded_uncertainty, calibration_id)
        self.readings.append(r)
        return r

    def result(self) -> dict | None:
        if not self.complete:
            return None
        a, b = self.readings
        mean = (a.value + b.value) / 2
        u = None
        if a.expanded_uncertainty is not None and b.expanded_uncertainty is not None:
            u = 0.5 * math.hypot(a.expanded_uncertainty, b.expanded_uncertainty)
        return {"unit": a.unit, "d0": a.value, "d90": b.value, "mean": mean, "difference": b.value - a.value,
                "ovality_pct": 100 * abs(a.value - b.value) / mean, "expanded_uncertainty": u,
                "calibration_id": a.calibration_id}

    def summary_tr(self) -> str:
        r = self.result()
        if r is None:
            done = ", ".join(f"{x.angle_deg}°: {x.value:.3f} {x.unit}" for x in self.readings)
            return (done + " · " if done else "") + f"Sıradaki: {self.next_angle}°"
        nd = 3 if r["unit"] == "mm" else 1
        s = (f"0°: {r['d0']:.{nd}f} · 90°: {r['d90']:.{nd}f} → ortalama {r['mean']:.{nd}f} {r['unit']}"
             + (f" ± {r['expanded_uncertainty']:.{nd}f}" if r["expanded_uncertainty"] is not None else "")
             + f" · ovalite %{r['ovality_pct']:.2f}")
        return s.replace(".", ",")
