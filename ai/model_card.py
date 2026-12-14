"""Model kartları (CVA 1.0 Faz 3): her modelin ne olduğu, neyle eğitildiği, lisansı ve bilinen sınırları.

Durumlar (``training.registry`` ile aynı kural, kullanıcı kuralı "eğitilmemiş modeli eğitilmiş gösterme"):

* ``YOK``            — model dosyası yok (görev için model atanmamış veya kullanıcı modeli yok).
* ``EGITILMEDI``     — planlanmış görev; gerçek veri olmadan EĞİTİLMEYECEK (kablo ailesi, kusur türü).
* ``ADAY_SENTETIK``  — eğitildi ama YALNIZCA sentetik veriyle; başarımı yalnız sentetik doğrulamadadır.
* ``ADAY``           — gerçek görüntü de kullanıldı; gerçek, ayrılmış test setiyle doğrulanmadı.
* ``DOGRULANDI``     — model kaydında (``training.registry.promote_validated``) gerçek test setiyle doğrulandı.

Metrikler her zaman kapsamıyla birlikte verilir ("sentetik doğrulama" / "gerçek test"). Model skoru
(güven) ölçüm doğruluğu DEĞİLDİR; hiçbir model mm üretmez. Qt içe aktarmaz.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

STATUS_LABEL_TR = {"YOK": "Model yok", "EGITILMEDI": "EĞİTİLMEDİ", "ADAY_SENTETIK": "Aday — yalnız sentetik veri",
                   "ADAY": "Aday — gerçek veriyle doğrulanmadı", "DOGRULANDI": "Doğrulandı (gerçek test seti)"}

LICENSE_ULTRALYTICS = ("AGPL-3.0 (Ultralytics YOLO11 ağırlık ve mimarisinden türetildi). Kapalı kaynak ticari "
                       "dağıtım için Ultralytics Enterprise lisansı gerekir.")
LICENSE_PROJECT = "Proje içi kod ve ağırlık (üçüncü taraf ağırlık yok); proje lisansı henüz belirlenmedi."

INTENDED_USE_TR = ("Yalnızca konum / sınıf ÖNERİSİ. mm değeri her zaman klasik alt piksel kenar ölçümünden gelir; "
                   "model skoru kalibre edilmemiştir, olasılık veya ölçüm doğruluğu değildir.")

# Yerleşik modellerin bilinen sınırları (denetim raporları ve sentetik testlerden)
KNOWN_LIMITS = {
    "seg": ("Gerçek kamera görüntüsünde başarımı ölçülmedi (gerçek etiketli görüntü 0).",
            "Sentetik doğrulamada kablo_uc maske kalitesi düşük (mask mAP50-95 0,26): yalnız kutusu kullanılır.",
            "Gri kılıf / gri zemin gibi düşük kontrastta kablo_yan maskesi kaçabilir.",
            "416 px giriş: 1080p karede ince damarlar küçülür."),
    "winding_cls": ("Gerçek kamera görüntüsünde başarımı ölçülmedi.",
                    "6 sınıf: bükümlü çift, konsantrik tel, folyo ekran sınıfları bu modelde YOK.",
                    "Skor kalibre edilmemiştir; karar eşik (0,60) + fark (0,15) kuralıyla verilir, yoksa BELİRSİZ.",
                    "Yalnız düzleştirilmiş yan yüzey yamasında çalışır; uç kesitte kullanılmaz."),
    "round_detector": ("Tek sınıf (\"yuvarlak nesne\"): kablo, yüzük, pim ayırt etmez.",
                       "Sentetik sahnelerde kesinlik 0,86: yanlış adaylar klasik kenar ölçümüyle elenir.",
                       "Gerçek kamera görüntüsünde başarımı ölçülmedi."),
    "verifier": ("Elle tanımlı 19 öznitelikle çalışan küçük MLP; görüntünün kendisini görmez.",
                 "Gerçek veride yalnız bir halka görüntüsüyle denendi; genel başarımı ölçülmedi."),
}

PLANNED = {
    "family_cls": ("Kablo ailesi sınıflandırıcı (NYM, NYY, H05VV-F …)",
                   "Gerçek, etiketli kablo fotoğrafları olmadan eğitilmeyecek (en az 20–30 numune / aile)."),
    "defect_type": ("Dış yüzey kusur türü (çizik, ezik, kabarcık …)",
                    "Gerçek kusurlu numune görüntüleri olmadan eğitilmeyecek. Şimdilik yalnız anomali "
                    "(normalden sapma) haritası vardır; kusur TÜRÜ söylenmez."),
}


@dataclass(frozen=True)
class ModelCard:
    key: str
    title_tr: str
    task: str                          # segment / classify / detect / verify
    architecture: str
    path: str | None
    status: str
    training_data: str                 # SENTETIK / GERCEK / KARISIK / YOK / BILINMIYOR
    n_real_train: int | None
    classes: tuple[str, ...]
    metrics: dict[str, Any]
    metrics_scope: str                 # "sentetik doğrulama" / "gerçek test" / ""
    license: str
    intended_use: str
    known_limitations: tuple[str, ...]
    created: str = ""
    registry_version: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def status_label_tr(self) -> str:
        return STATUS_LABEL_TR.get(self.status, self.status)

    @property
    def usable(self) -> bool:
        return self.status in ("ADAY_SENTETIK", "ADAY", "DOGRULANDI")

    def as_dict(self) -> dict[str, Any]:
        return {"key": self.key, "title_tr": self.title_tr, "task": self.task, "architecture": self.architecture,
                "path": self.path, "status": self.status, "training_data": self.training_data,
                "n_real_train": self.n_real_train, "classes": list(self.classes), "metrics": self.metrics,
                "metrics_scope": self.metrics_scope, "license": self.license, "intended_use": self.intended_use,
                "known_limitations": list(self.known_limitations), "created": self.created,
                "registry_version": self.registry_version, "notes": list(self.notes)}

    def text_tr(self) -> str:
        lines = [f"{self.title_tr}", f"Durum: {self.status_label_tr}",
                 f"Dosya: {self.path or '—'}", f"Mimari: {self.architecture or '—'}  ·  Görev: {self.task}",
                 f"Eğitim verisi: {_DATA_TR.get(self.training_data, self.training_data)}"
                 + ("" if self.n_real_train is None else f" (gerçek görüntü: {self.n_real_train})")]
        if self.registry_version:
            lines.append(f"Model kaydı: {self.registry_version}")
        if self.classes:
            lines.append("Sınıflar: " + ", ".join(self.classes))
        if self.metrics:
            lines.append(f"Başarım ({self.metrics_scope or 'kapsam bilinmiyor'}): "
                         + ", ".join(f"{k} {_fmt(v)}" for k, v in self.metrics.items()))
            if self.metrics_scope != "gerçek test":
                lines.append("  → Bu sayı gerçek kamera başarımı DEĞİLDİR.")
        lines += [f"Lisans: {self.license}", f"Kullanım: {self.intended_use}", "Bilinen sınırlar:"]
        lines += [f"  • {x}" for x in self.known_limitations] or ["  • —"]
        lines += [f"Not: {n}" for n in self.notes]
        return "\n".join(lines)


_DATA_TR = {"SENTETIK": "yalnızca sentetik", "GERCEK": "gerçek görüntüler", "KARISIK": "sentetik + gerçek",
            "YOK": "yok", "BILINMIYOR": "bilinmiyor (meta dosyasında yazmıyor)"}


def _fmt(v: Any) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def _read_json(p: Path) -> dict:
    m = p.with_suffix(".json")
    if not m.exists():
        return {}
    try:
        return json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("Model meta dosyası okunamadı (%s): %s", m, exc)
        return {}


def _data_kind(meta: dict) -> tuple[str, int | None]:
    """Meta'dan eğitim verisi türü ve gerçek görüntü sayısı."""
    data = meta.get("data") or {}
    src = data.get("train_sources") or {}
    if src:
        n_real = int(src.get("GERCEK", 0) or 0)
        n_syn = sum(int(v or 0) for k, v in src.items() if k != "GERCEK")
        return ("KARISIK" if n_real and n_syn else "GERCEK" if n_real else "SENTETIK"), n_real
    if "real_images" in meta:
        n_real = int(meta.get("real_images") or 0)
        return ("KARISIK" if n_real else "SENTETIK"), n_real
    td = str(meta.get("training_data", "")).lower()
    if "sentetik" in td and ("yalnız" in td or "yalnizca" in td or td.strip() == "sentetik"):
        return "SENTETIK", 0
    if "gerçek" in td or "gercek" in td:
        return "KARISIK" if "sentetik" in td else "GERCEK", None
    return "BILINMIYOR", None


def _status(meta: dict, present: bool, data_kind: str) -> str:
    if not present:
        return "YOK"
    st = meta.get("status")
    if st == "DOGRULANDI" and meta.get("registry_version"):
        # yalnız model kaydının promote_validated kuralıyla verilmiş durum kabul edilir (elle yazılmış meta değil)
        return "DOGRULANDI"
    if st == "EGITILMEDI":
        return "EGITILMEDI"
    if data_kind == "SENTETIK" or data_kind == "BILINMIYOR":
        return "ADAY_SENTETIK"
    return "ADAY"


def _metrics(meta: dict) -> tuple[dict, str]:
    for key, scope in (("metrics_real_test", "gerçek test"), ("metrics_synthetic_val", "sentetik doğrulama")):
        if isinstance(meta.get(key), dict):
            m = {k: v for k, v in meta[key].items() if isinstance(v, (int, float))}
            return m, scope
    rep = (meta.get("report") or {}).get("synthetic")
    if isinstance(rep, dict):
        return {k: v for k, v in rep.items() if k in ("precision", "recall")}, "sentetik doğrulama"
    return {}, ""


def card_for_file(key: str, title_tr: str, task: str, path: Path, default_arch: str, license_: str,
                  is_builtin: bool) -> ModelCard:
    present = path.exists()
    meta = _read_json(path) if present else {}
    kind, n_real = _data_kind(meta) if present else ("YOK", None)
    if present and is_builtin and kind == "BILINMIYOR":
        kind, n_real = "SENTETIK", 0          # pakette gelen modeller yalnız sentetikle eğitildi (v0.9–v0.10)
    metrics, scope = _metrics(meta)
    notes = []
    if meta.get("warning"):
        notes.append(str(meta["warning"]))
    if present and not is_builtin and kind == "BILINMIYOR":
        notes.append("Meta dosyası eğitim verisini söylemiyor: model sentetik sayılarak gösterildi.")
    lic = str(meta.get("license_notes") or "") or license_
    return ModelCard(key, title_tr, task, str(meta.get("architecture") or default_arch), str(path) if present else None,
                     _status(meta, present, kind), kind, n_real, tuple(meta.get("classes") or ()), metrics, scope,
                     lic, INTENDED_USE_TR, KNOWN_LIMITS.get(key, ()) if is_builtin else
                     ("Kullanıcı modeli: sınırları kendi test setinizle belirleyin.",) + KNOWN_LIMITS.get(key, ())[1:],
                     str(meta.get("created") or meta.get("trained_at") or meta.get("trained") or ""),
                     str(meta.get("registry_version") or ""), tuple(notes))


def _verifier_card() -> ModelCard:
    from ai import verifier as vf

    path = vf.USER_MODEL if vf.USER_MODEL.exists() else vf.BUILTIN_MODEL
    meta: dict = {}
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as d:
                if "meta" in d.files:
                    meta = json.loads(str(d["meta"]))
        except (OSError, ValueError) as exc:
            log.warning("Doğrulayıcı meta okunamadı: %s", exc)
    builtin = path == vf.BUILTIN_MODEL
    src = str(meta.get("source", ""))
    kind = "SENTETIK" if (builtin or src == "sentetik") else ("KARISIK" if src else "BILINMIYOR")
    m = ((meta.get("report") or {}).get("synthetic") or {}).get("candidate_metrics") or {}
    metrics = {k: v for k, v in m.items() if k in ("precision", "recall", "auc")}
    return ModelCard("verifier", "Aday doğrulayıcı (MLP)", "verify", "MLP " + str(meta.get("hidden", "")),
                     str(path) if path.exists() else None, _status(meta, path.exists(), kind), kind,
                     0 if kind == "SENTETIK" else None, (), metrics, "sentetik doğrulama" if metrics else "",
                     LICENSE_PROJECT, INTENDED_USE_TR, KNOWN_LIMITS["verifier"], str(meta.get("trained_at", "")))


def runtime_cards(assignment=None) -> list[ModelCard]:
    """Uygulamanın kullandığı (veya planlanan) tüm modellerin kartları; atamaya göre hangi dosya kullanılıyorsa."""
    from ai.assignment import PROFILES, TASKS, active, model_files

    a = assignment or active()
    cards: list[ModelCard] = []
    archs = {"seg": ("segment", "yolo11n-seg", LICENSE_ULTRALYTICS),
             "winding_cls": ("classify", "yolo11n-cls", LICENSE_ULTRALYTICS),
             "round_detector": ("detect", "CVA tek sınıflı dedektör (~0,3 M parametre)", LICENSE_PROJECT)}
    for task, (title, _name) in TASKS.items():
        profs = [p for p, spec in PROFILES.items() if task in spec.tasks]
        paths = {a.resolve(p, task) for p in profs} - {None}
        if not paths:
            cards.append(ModelCard(task, title, archs[task][0], archs[task][1], None, "YOK", "YOK", None, (), {}, "",
                                   archs[task][2], INTENDED_USE_TR, (), notes=("Tüm profillerde kapalı.",)))
            continue
        builtin = model_files(task)[1]
        for p in sorted(paths, key=str):
            cards.append(card_for_file(task, title, archs[task][0], p, archs[task][1], archs[task][2],
                                       p == builtin))
    cards.append(_verifier_card())
    for key, (title, why) in PLANNED.items():
        cards.append(ModelCard(key, title, "classify", "—", None, "EGITILMEDI", "YOK", 0, (), {}, "", "—",
                               "Planlı; şu an kullanılmıyor.", (why,)))
    return cards
