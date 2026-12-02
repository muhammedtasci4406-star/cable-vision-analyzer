"""Model skorlarından sargı sınıfı kararı: düşük güvenli tahmin zorla bir sınıfa atanmaz.

Kural (iki koşul birlikte):

* en yüksek skor ``threshold`` altındaysa → UNKNOWN (model emin değil),
* en yüksek iki skor arasındaki fark ``margin`` altındaysa → UNKNOWN (iki sınıf arasında kararsız).

``PLAIN`` (sargı görünmüyor) bir sargı sınıfı değildir: etiket None, durum NOT_VISIBLE.

Eşikler BAŞLANGIÇ değerleridir. Gerçek doğrulama setinde, kabul edilen yanlış sınıflandırma oranına göre
(ör. kapsama–doğruluk eğrisi) yeniden seçilmelidir; ``choose_threshold`` bunun için yardımcıdır.
Skor kalibre edilmemiş bir model çıktısıysa olasılık olarak yorumlanmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.status import MeasurementStatus
from core.types import ClassificationResult, ScoreType, WindingClass

DEFAULT_THRESHOLD = 0.60
DEFAULT_MARGIN = 0.15
PLAIN = "PLAIN"


@dataclass(frozen=True)
class DecisionPolicy:
    threshold: float = DEFAULT_THRESHOLD
    margin: float = DEFAULT_MARGIN
    score_type: ScoreType = ScoreType.UNCALIBRATED_MODEL_SCORE
    model_validated: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.threshold <= 1.0 and 0.0 <= self.margin <= 1.0):
            raise ValueError("Eşik ve fark 0–1 aralığında olmalı")


def decide(scores: dict[str, float] | list[tuple[str, float]], policy: DecisionPolicy | None = None,
           method: str = "model") -> ClassificationResult:
    """``scores``: sınıf adı → skor (en az ilk iki sınıf). Bilinmeyen sınıf adı UNKNOWN sayılır."""
    pol = policy or DecisionPolicy()
    d = scores if isinstance(scores, dict) else dict(scores)
    items = sorted(d.items(), key=lambda kv: -kv[1])
    if not items:
        return ClassificationResult(None, MeasurementStatus.NOT_ATTEMPTED, method, notes=("Skor yok",))
    top, s1 = items[0]
    s2 = items[1][1] if len(items) > 1 else 0.0
    gap = s1 - s2
    notes = [f"ilk: {top} {s1:.2f}" + (f", ikinci: {items[1][0]} {s2:.2f}" if len(items) > 1 else "")]
    if top == PLAIN and s1 >= pol.threshold and gap >= pol.margin:
        return ClassificationResult(None, MeasurementStatus.NOT_VISIBLE, method,
                                    notes=tuple(notes + ["Sargı görünmüyor (düz kılıf)"]))
    reason = None
    if s1 < pol.threshold:
        reason = f"en yüksek skor {s1:.2f} < eşik {pol.threshold:.2f}"
    elif gap < pol.margin:
        reason = f"ilk iki sınıf farkı {gap:.2f} < {pol.margin:.2f}"
    try:
        label = WindingClass(top)
    except ValueError:
        label, reason = WindingClass.UNKNOWN, reason or f"model sınıfı {top!r} sözlükte yok"
    if reason is not None or label is WindingClass.UNKNOWN or top == PLAIN:
        return ClassificationResult(WindingClass.UNKNOWN, MeasurementStatus.LOW_CONFIDENCE, method, score=s1,
                                    score_type=pol.score_type, model_validated=pol.model_validated,
                                    notes=tuple(notes + [f"BELİRSİZ: {reason or 'kararsız'}"]))
    status = MeasurementStatus.OK if pol.model_validated else MeasurementStatus.LOW_CONFIDENCE
    if not pol.model_validated:
        notes.append("Model doğrulanmamış: öneri niteliğinde")
    return ClassificationResult(label, status, method, score=s1, score_type=pol.score_type,
                                model_validated=pol.model_validated, notes=tuple(notes))


def choose_threshold(top_scores: np.ndarray, correct: np.ndarray, max_error: float = 0.05,
                     grid: np.ndarray | None = None) -> dict[str, float | None]:
    """Doğrulama setinde: kabul edilen tahminlerdeki hata oranı ≤ ``max_error`` olan en düşük eşik.

    Dönüş: ``{"threshold", "coverage", "error"}``; hiçbir eşik koşulu sağlamıyorsa threshold None.
    """
    s = np.asarray(top_scores, np.float64)
    c = np.asarray(correct, bool)
    if s.shape != c.shape or s.size == 0:
        raise ValueError("Skor ve doğruluk dizileri aynı boyutta ve boş olmamalı")
    grid = np.linspace(0.0, 0.99, 100) if grid is None else np.asarray(grid)
    for t in grid:
        acc = s >= t
        if not acc.any():
            break
        err = 1.0 - c[acc].mean()
        if err <= max_error:
            return {"threshold": float(t), "coverage": float(acc.mean()), "error": float(err)}
    return {"threshold": None, "coverage": 0.0, "error": None}
