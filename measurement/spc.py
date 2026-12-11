"""v0.17 İstatistiksel proses kontrolü (SPC): X̄–R kontrol kartı, Cp / Cpk ve Western Electric kuralları.

Alt grup: ardışık n ölçüm (varsayılan 5). Sabitler ASTM / Montgomery tablosundan (n = 2…10).
σ̂ = R̄ / d2. Cp = (ÜSL − ASL) / 6σ̂; Cpk = min(ÜSL − x̿, x̿ − ASL) / 3σ̂.
Kurallar: (1) 3σ dışı nokta, (2) merkez çizginin aynı tarafında art arda 9 nokta, (3) art arda 6 nokta
sürekli artan / azalan. Yalnızca mm ölçümleri kullanılır; doğrulanmamış ölçekle hesaplanan değerler TAHMİNİDİR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

# n: (A2, D3, D4, d2)
CONSTANTS = {2: (1.880, 0.0, 3.267, 1.128), 3: (1.023, 0.0, 2.574, 1.693), 4: (0.729, 0.0, 2.282, 2.059),
             5: (0.577, 0.0, 2.114, 2.326), 6: (0.483, 0.0, 2.004, 2.534), 7: (0.419, 0.076, 1.924, 2.704),
             8: (0.373, 0.136, 1.864, 2.847), 9: (0.337, 0.184, 1.816, 2.970), 10: (0.308, 0.223, 1.777, 3.078)}


@dataclass
class SpcResult:
    n: int
    xbar: list[float]
    ranges: list[float]
    center: float
    rbar: float
    ucl_x: float
    lcl_x: float
    ucl_r: float
    lcl_r: float
    sigma: float
    cp: float | None = None
    cpk: float | None = None
    violations: list[tuple[int, str]] = field(default_factory=list)   # (alt grup no, kural)

    def summary_tr(self) -> str:
        s = (f"{len(self.xbar)} alt grup × {self.n} · x̿ = {self.center:.4f} mm · R̄ = {self.rbar:.4f} mm · "
             f"σ̂ = {self.sigma:.4f} mm · X̄ sınırları {self.lcl_x:.4f}–{self.ucl_x:.4f}")
        if self.cp is not None:
            s += f" · Cp = {self.cp:.2f} · Cpk = {self.cpk:.2f}"
        s += (" · Kural ihlali: " + "; ".join(f"#{i + 1} {r}" for i, r in self.violations[:6])
              if self.violations else " · Kural ihlali yok")
        return s.replace(".", ",")


def western_electric(points: list[float], center: float, ucl: float, lcl: float) -> list[tuple[int, str]]:
    v: list[tuple[int, str]] = []
    for i, x in enumerate(points):
        if x > ucl or x < lcl:
            v.append((i, "3σ dışı"))
    side_run, last_side = 0, 0
    for i, x in enumerate(points):
        side = 1 if x > center else -1 if x < center else 0
        side_run = side_run + 1 if side == last_side and side != 0 else (1 if side else 0)
        last_side = side
        if side_run == 9:
            v.append((i, "9 nokta aynı tarafta"))
    up = down = 1
    for i in range(1, len(points)):
        up = up + 1 if points[i] > points[i - 1] else 1
        down = down + 1 if points[i] < points[i - 1] else 1
        if up == 6:
            v.append((i, "6 nokta sürekli artan"))
        if down == 6:
            v.append((i, "6 nokta sürekli azalan"))
    return sorted(v)


def xbar_r(values: list[float], n: int = 5, lsl: float | None = None, usl: float | None = None) -> SpcResult | None:
    if n not in CONSTANTS:
        raise ValueError("Alt grup boyutu 2–10 olmalı")
    groups = [values[i:i + n] for i in range(0, len(values) - n + 1, n)]
    if len(groups) < 2:
        return None
    a2, d3, d4, d2 = CONSTANTS[n]
    xb = [mean(g) for g in groups]
    rg = [max(g) - min(g) for g in groups]
    c, rbar = mean(xb), mean(rg)
    sigma = rbar / d2
    res = SpcResult(n, xb, rg, c, rbar, c + a2 * rbar, c - a2 * rbar, d4 * rbar, d3 * rbar, sigma)
    if lsl is not None and usl is not None and sigma > 0:
        res.cp = (usl - lsl) / (6 * sigma)
        res.cpk = min(usl - c, c - lsl) / (3 * sigma)
    res.violations = western_electric(xb, c, res.ucl_x, res.lcl_x)
    res.violations += [(i, "R 3σ dışı") for i, r in enumerate(rg) if r > res.ucl_r or r < res.lcl_r]
    res.violations.sort()
    return res
