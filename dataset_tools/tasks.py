"""Görev bazlı sınıf sözlükleri.

Kullanıcının etiket sınıfları (cable_body, conductor, inner_boundary, outer_boundary, insulation,
winding_*, surface_defect) tek bir karışık veri setinde değil, **görev başına ayrı** veri setlerinde
kullanılır. Böylece bir görevin modeli başka görevin sınıfını görmez.

``cable_seg`` sınıf adları mevcut YOLO11n-seg modeliyle aynıdır (geriye uyum); CVAT'ta İngilizce
adla etiketlenen nesneler ``aliases`` ile eşlenir.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TaskDef:
    name: str
    kind: str                               # segment | detect | classify | anomaly
    classes: tuple[str, ...]
    aliases: dict[str, str] = field(default_factory=dict)   # CVAT/COCO etiket adı → sınıf
    description_tr: str = ""

    def class_id(self, label: str) -> int | None:
        name = self.aliases.get(label, label)
        return self.classes.index(name) if name in self.classes else None


TASKS: dict[str, TaskDef] = {
    "cable_seg": TaskDef(
        "cable_seg", "segment", ("kablo_yan", "kablo_uc", "damar"),
        {"cable_body": "kablo_yan", "cable_side": "kablo_yan", "cable_end": "kablo_uc",
         "outer_boundary_end": "kablo_uc", "core": "damar"},
        "Kablo gövdesi (yan görünüş), uç kesit ve damar maskeleri (mevcut YOLO11n-seg ile aynı sınıflar)."),
    "section_seg": TaskDef(
        "section_seg", "segment", ("outer_boundary", "insulation", "conductor", "inner_boundary"),
        {"bakir": "conductor", "iletken": "conductor", "yalitim": "insulation"},
        "Uç kesitte dış sınır, yalıtım, iletken (bakır/alüminyum) ve iç boşluk sınırı."),
    "winding_cls": TaskDef(
        "winding_cls", "classify",
        ("PLAIN", "SPIRAL", "PARALLEL_AXIAL", "PARALLEL_RING", "CROSS_WOUND", "BRAIDED",
         "TWISTED_PAIR", "CONCENTRIC", "FOIL_SHIELD"),
        {"winding_spiral": "SPIRAL", "spiral": "SPIRAL", "winding_braided": "BRAIDED", "braided": "BRAIDED",
         "winding_parallel": "PARALLEL_AXIAL", "parallel": "PARALLEL_AXIAL",
         "winding_crossed": "CROSS_WOUND", "crossed": "CROSS_WOUND", "twisted_pair": "TWISTED_PAIR",
         "concentric": "CONCENTRIC", "foil_shield": "FOIL_SHIELD", "plain": "PLAIN"},
        "Sargı/yapı türü (görüntü düzeyi). 'Bilinmeyen' bir eğitim sınıfı değildir; düşük güvende karar verilmez."),
    "defect_seg": TaskDef(
        "defect_seg", "segment", ("surface_defect",),
        {"scratch": "surface_defect", "deformation": "surface_defect", "broken_strand": "surface_defect",
         "insulation_damage": "surface_defect", "irregular_braid": "surface_defect"},
        "Kusur bölgesi maskesi (kusur adı ayrı sınıflandırma görevidir)."),
    "defect_cls": TaskDef(
        "defect_cls", "classify",
        ("normal", "scratch", "deformation", "broken_strand", "insulation_damage", "irregular_braid"),
        {}, "Kusur türü sınıflandırması — anomali tespitinden AYRI; etiketli kusur örneği gerektirir."),
}

# raw/ altındaki klasör adı → winding_cls sınıfı (kullanıcının istediği klasör adları)
RAW_FOLDER_CLASS = {
    "spiral": "SPIRAL", "braided": "BRAIDED", "parallel": "PARALLEL_AXIAL", "parallel_ring": "PARALLEL_RING",
    "crossed": "CROSS_WOUND", "plain": "PLAIN", "twisted_pair": "TWISTED_PAIR", "concentric": "CONCENTRIC",
    "foil_shield": "FOIL_SHIELD",
}


def get_task(name: str) -> TaskDef:
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"Bilinmeyen görev: {name} (geçerli: {', '.join(TASKS)})") from None
