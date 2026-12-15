"""Kullanıcının tanımladığı, KAYNAKLI kalınlık kuralları (Faz 5).

Katalog yalnız **nominal** yalıtım / kılıf kalınlığı verir; nominal değer bir sınır değildir. En ince noktanın
kabul sınırı ürün standardında yazar (ör. "en küçük değer nominalin %x'inden y mm'den fazla düşük olamaz").
Program bu sayıları kendisi bilmiyormuş gibi davranır: kural, standart metnini elinde tutan kullanıcı tarafından
**kaynağıyla** girilir ve ``results/qc_kurallari.json`` dosyasında saklanır. Kural yoksa karşılaştırma
``SINIR_YOK`` → DOĞRULANMADI olur.

Kural biçimi: alt sınır = a · t_nominal − b (mm). Qt içe aktarmaz.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

QUANTITIES = {"insulation": "Yalıtım en ince kalınlık", "sheath": "Dış kılıf en ince kalınlık"}
FILE_NAME = "qc_kurallari.json"


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class ThicknessRule:
    quantity: str            # insulation | sheath
    a: float                 # nominalin çarpanı (ör. 0.9)
    b_mm: float              # çıkarılan sabit (mm)
    source: str              # standart + madde, kullanıcının yazdığı gibi (zorunlu)

    def __post_init__(self) -> None:
        if self.quantity not in QUANTITIES:
            raise RuleError(f"Bilinmeyen büyüklük: {self.quantity!r}")
        if not self.source or not self.source.strip():
            raise RuleError("Kuralın kaynağı (standart ve madde) yazılmalıdır")
        if not (0.0 < self.a <= 1.0) or self.b_mm < 0:
            raise RuleError("Çarpan 0 < a ≤ 1, sabit b ≥ 0 olmalıdır")

    def lower_mm(self, nominal_mm: float) -> float:
        return self.a * nominal_mm - self.b_mm

    @property
    def text_tr(self) -> str:
        return f"t_min ≥ {self.a:g}·t_nominal − {self.b_mm:g} mm ({self.source})"


def load_rules(results_dir: str | Path) -> dict[str, ThicknessRule]:
    """Dosya yoksa boş sözlük. Bozuk dosya sessizce yutulmaz: ``RuleError``."""
    p = Path(results_dir) / FILE_NAME
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text("utf-8"))
        return {k: ThicknessRule(**v) for k, v in raw.get("rules", {}).items()}
    except (OSError, ValueError, TypeError) as exc:
        raise RuleError(f"{p.name} okunamadı: {exc}") from exc


def save_rules(results_dir: str | Path, rules: dict[str, ThicknessRule]) -> Path:
    p = Path(results_dir) / FILE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": 1, "rules": {k: asdict(r) for k, r in rules.items()}},
                            ensure_ascii=False, indent=2), "utf-8")
    return p
