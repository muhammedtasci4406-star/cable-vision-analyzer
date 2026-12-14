"""Uçtan uca simülasyon: sanal kabloyu sanal kameraya göster → gerçek analiz hattını çalıştır →
bilinen değerle karşılaştır.

Analiz, uygulamanın canlı görüntüde kullandığı fonksiyonların aynısıyla yapılır:

* dış çap: ``LiveLocator.analyze`` (v0.8 sağlam bulucu: kenar/eşik/renk oylaması, alt-piksel kenar),
* sargı: ``winding.analysis.analyze_winding`` (açılmış yüzey FFT, kural tabanlı sınıf),
* kesit: ``cross_section.analysis.analyze_cross_section`` (damar sayısı/çapları/renkleri),
* YOLO (varsa): ``ai.yolo_runtime`` — yalnızca konum/sınıf önerisi; mm değeri vermez.

Ölçek, sanal kameranın geometrisinden bilinir (``SIMULATION_IDEAL``): bu, gerçek sistemde
Faz 2 kalibrasyonunun yapacağı işin kusursuz hâlidir. ``scale_error_pct`` ile bilerek
kalibrasyon hatası eklenebilir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from image_processing.live_diameter import Roi, ScaleCalibration, ShapeKind
from image_processing.robust_locator import LiveLocator
from simulation.cable_model import (WINDING_KINDS, CableSpec, auto_distance_mm, compose, render_cable,
                                    transform_polygons)
from simulation.virtual_camera import VirtualCamera

SIM_BANNER = "SİMÜLASYON — gerçek ölçüm değildir"
SIM_METHOD = "SIMULATION_IDEAL"
TARGET_ABS_MM = 0.1          # şartname hedefi ±0,1 mm veya ±%1 (doğrulanmamış hedef)
TARGET_REL = 0.01


@dataclass(frozen=True)
class ComparisonRow:
    quantity: str
    unit: str
    truth: Any
    measured: Any
    status: str
    error: float | None = None
    error_pct: float | None = None
    within_target: bool | None = None
    note: str = ""

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class SimulationReport:
    spec: CableSpec
    camera: VirtualCamera
    truth: dict
    frame: np.ndarray
    overlay: np.ndarray
    rows: list[ComparisonRow]
    diameter: Any = None
    winding: Any = None
    section: Any = None
    yolo: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    seed: int = 0
    frame_back: np.ndarray | None = None
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))

    @property
    def n_target_checked(self) -> int:
        return sum(r.within_target is not None for r in self.rows)

    @property
    def n_target_ok(self) -> int:
        return sum(bool(r.within_target) for r in self.rows)

    def summary_tr(self) -> str:
        lines = [SIM_BANNER, f"Kablo: {self.spec.name}",
                 f"Sanal kamera: {self.camera.name}, mesafe {self.camera.distance_mm:.0f} mm, "
                 f"ölçek {self.camera.px_per_mm:.2f} px/mm"]
        for r in self.rows:
            t = f"{r.quantity}: gerçek {_fmt(r.truth)} / ölçülen {_fmt(r.measured)} {r.unit}".rstrip()
            if r.error is not None:
                t += f" (hata {r.error:+.3f}" + (f", %{r.error_pct:+.2f}" if r.error_pct is not None else "") + ")"
            if r.within_target is not None:
                t += " ✔ hedef içinde" if r.within_target else " ✘ hedef dışında"
            t += f" [{r.status}]"
            lines.append(t)
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {"simulation": True, "banner": SIM_BANNER, "spec": self.spec.as_dict(), "camera": self.camera.as_dict(),
                "truth": _jsonable(self.truth), "rows": [r.as_dict() for r in self.rows],
                "diameter": self.diameter.as_dict() if self.diameter is not None else None,
                "winding": self.winding.as_dict() if self.winding is not None else None,
                "section": self.section.as_dict() if self.section is not None else None,
                "yolo": _jsonable(self.yolo), "timings_ms": self.timings_ms, "seed": self.seed,
                "created": self.created}


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def _row_len(name: str, truth: float | None, mv, tol_target: bool = True, note: str = "") -> ComparisonRow:
    """Uzunluk satırı (mm). Ölçülemeyen değer None kalır, asla 0 yazılmaz."""
    if mv is None or getattr(mv, "value", None) is None:
        st = getattr(getattr(mv, "status", None), "value", "NOT_ATTEMPTED")
        return ComparisonRow(name, "mm", truth, None, st, note=note)
    meas = float(mv.value)
    unit = mv.unit
    if unit != "mm" or truth is None:
        return ComparisonRow(name, unit, truth, meas, mv.status.value, note=note or "mm'ye çevrilemedi")
    err = meas - truth
    within = None
    if tol_target:
        within = abs(err) <= max(TARGET_ABS_MM, TARGET_REL * abs(truth))
    return ComparisonRow(name, "mm", truth, meas, mv.status.value, err, err / truth * 100 if truth else None,
                         within, note)


def make_scale(cam: VirtualCamera, kind: ShapeKind, scale_error_pct: float = 0.0) -> ScaleCalibration:
    return ScaleCalibration(mm_per_px=cam.mm_per_px * (1 + scale_error_pct / 100.0),
                            calibration_id=f"SIM-{kind.value}-Z{cam.distance_mm:.0f}mm"
                                           + (f"-HATA{scale_error_pct:+.1f}%" if scale_error_pct else ""),
                            kind=kind, method=SIM_METHOD)


def prepare_camera(spec: CableSpec, cam: VirtualCamera, distance_mm: float | None = None) -> VirtualCamera:
    from dataclasses import replace

    z = distance_mm if distance_mm else auto_distance_mm(spec, cam)
    return replace(cam, distance_mm=float(z))


def capture_frame(spec: CableSpec, cam: VirtualCamera, seed: int = 0) -> tuple[np.ndarray, dict, dict]:
    """Kablo sabit konumda (V-blok): tek kare, gerçek değerler ve YOLO çokgenleri."""
    rc = render_cable(spec, cam, seed)
    img, M = compose(rc)
    frame = cam.apply(img, np.random.default_rng(seed + 1000))
    return frame, rc.truth, transform_polygons(rc.polygons, M)


def run_simulation(spec: CableSpec, cam: VirtualCamera | None = None, seed: int = 0,
                   distance_mm: float | None = None, scale_error_pct: float = 0.0, roi_fraction: float = 0.9,
                   use_yolo: bool = True, frame: np.ndarray | None = None) -> SimulationReport:
    from dataclasses import replace as _replace

    cam = prepare_camera(spec, cam or VirtualCamera(), distance_mm)
    t0 = time.perf_counter()
    frame_back = None
    if frame is None:
        if spec.view == "side" and spec.lighting == "both":
            # şartname v1.0: çap arka ışıkla (siluet), sargı yaygın ön ışıkla — aynı pozda iki kare
            frame_back, truth, _ = capture_frame(_replace(spec, lighting="back"), cam, seed)
            frame, _, _ = capture_frame(_replace(spec, lighting="front"), cam, seed)
        else:
            frame, truth, _ = capture_frame(spec, cam, seed)
    else:
        from simulation.cable_model import truth_for

        truth = truth_for(spec, cam)
    timings = {"render": (time.perf_counter() - t0) * 1000}
    h, w = frame.shape[:2]
    frame_d = frame_back if frame_back is not None else frame
    kind = ShapeKind.SIDE if spec.view == "side" else ShapeKind.ROUND
    scale = make_scale(cam, kind, scale_error_pct)
    rows: list[ComparisonRow] = []

    # 1) dış çap (canlı analizle aynı yol)
    t = time.perf_counter()
    dres = LiveLocator().analyze(frame_d, Roi.centered(w, h, roi_fraction), scale)
    timings["diameter"] = (time.perf_counter() - t) * 1000
    seen_kind = dres.kind.value if dres.kind else None
    if dres.kind is not None and dres.kind is not kind:
        rows.append(ComparisonRow("Görünüş", "", kind.label_tr, dres.kind.label_tr, "MISMATCH",
                                  note="Analiz görünüşü yanlış tanıdı"))
    rows.append(_row_len("Dış çap", truth["outer_d_mm"], dres.diameter_mm,
                         note=f"yan görünüşte perspektif etkisi +%{truth.get('perspective_bias_pct', 0):.2f} (fiziksel)"
                         if spec.view == "side" else ""))
    if spec.view == "end" and spec.inner_d_mm:
        rows.append(_row_len("İç çap", spec.inner_d_mm, dres.inner_diameter_mm))
    del seen_kind

    wres = sres = None
    # 2) sargı (yan görünüş, ön ışık)
    yolo: dict = {}
    if use_yolo:
        t = time.perf_counter()
        yolo = run_yolo(frame, spec)
        timings["yolo"] = (time.perf_counter() - t) * 1000
    geo_src = None
    if spec.view == "side" and spec.lighting in ("front", "both"):
        from winding.analysis import analyze_winding

        t = time.perf_counter()
        geo, geo_src = winding_geometry(dres if frame_back is not None else None, yolo)
        kw = {} if geo is None else {"center": geo[0], "axis_angle_deg": geo[1], "diameter_px": geo[2]}
        wres = analyze_winding(frame, mm_per_px=scale.mm_per_px, scale_id=scale.calibration_id, **kw)
        timings["winding"] = (time.perf_counter() - t) * 1000
        lab = wres.classification.label
        tc = truth.get("winding_class")
        rows.append(ComparisonRow("Sargı türü", "", WINDING_KINDS[spec.winding] if spec.winding != "plain" else
                                  "sargı yok", wres.label_tr if lab else None, wres.classification.status.value,
                                  within_target=(None if tc is None else (lab is not None and lab.value == tc)),
                                  note="kural tabanlı, doğrulanmamış sınıflandırma; kablo konumu: "
                                  + (geo_src or "sargı modülünün kendi bant bulucusu")))
        if spec.winding != "plain" and wres.families:
            f = wres.families[0]
            a_t = truth["angle_deg"]
            a_m = f.angle.value
            rows.append(ComparisonRow("Sargı açısı α", "°", a_t, a_m, f.angle.status.value,
                                      None if a_m is None else a_m - a_t, None,
                                      None if a_m is None else abs(a_m - a_t) <= 1.0, "hedef varsayımı ±1°"))
            rows.append(_row_len("Dik periyot (tel + boşluk)", truth["perp_period_mm"], f.perp_period))
            rows.append(_row_len("Tel arası boşluk", truth["gap_mm"], f.gap, tol_target=False,
                                 note="boşluk ölçümü bulanıklığa çok duyarlı"))
            if truth.get("lay_length_mm"):
                rows.append(_row_len("Sargı adımı P", truth["lay_length_mm"], f.lay_length, tol_target=False))
            if f.n_wires_est:
                rows.append(ComparisonRow("Tel sayısı (aile başına)", "adet", truth["n_wires"], f.n_wires_est,
                                          f.angle.status.value, f.n_wires_est - truth["n_wires"], None,
                                          f.n_wires_est == truth["n_wires"]))
    # 3) kesit
    if spec.view == "end" and spec.n_cores > 0:
        from cross_section.analysis import analyze_cross_section

        t = time.perf_counter()
        sres = analyze_cross_section(frame, mm_per_px=scale.mm_per_px, scale_id=scale.calibration_id)
        timings["section"] = (time.perf_counter() - t) * 1000
        rows.append(ComparisonRow("Damar sayısı", "adet", spec.n_cores, sres.n_cores, sres.core_count_status.value,
                                  None if sres.n_cores is None else sres.n_cores - spec.n_cores, None,
                                  sres.n_cores == spec.n_cores))
        rows.append(_row_len("Kesit dış çapı (kesit modülü)", spec.outer_d_mm, sres.outer_diameter))
        cds = [c.core_diameter.value for c in sres.cores if c.core_diameter.value is not None
               and c.core_diameter.unit == "mm"]
        kds = [c.conductor_diameter.value for c in sres.cores if c.conductor_diameter.value is not None
               and c.conductor_diameter.unit == "mm"]
        _avg_row(rows, "Damar çapı (ortalama)", spec.core_d_mm, cds, sres)
        _avg_row(rows, "İletken çapı (ortalama)", spec.conductor_d_mm, kds, sres)
        tcols = sorted(truth.get("core_colors", []))
        mcols = sorted(c.color or "?" for c in sres.cores)
        if tcols:
            rows.append(ComparisonRow("Damar renkleri", "", ", ".join(tcols), ", ".join(mcols) or None,
                                      sres.core_count_status.value, within_target=tcols == mcols))
    # 4) YOLO (isteğe bağlı)
    if use_yolo:
        if yolo.get("segment_status") == "OK":
            exp = "kablo_yan" if spec.view == "side" else "kablo_uc"
            top = yolo["detections"][0] if yolo["detections"] else None
            rows.append(ComparisonRow("YOLO: kablo tespiti", "", exp, top["class_name"] if top else None,
                                      "OK" if top else "CABLE_NOT_FOUND", within_target=bool(top and top["class_name"] == exp),
                                      note=f"güven {top['score']:.2f}" if top else ""))
            if spec.view == "end" and spec.n_cores:
                nd = sum(d["class_name"] == "damar" for d in yolo["detections"])
                rows.append(ComparisonRow("YOLO: damar sayısı (öneri)", "adet", spec.n_cores, nd, "OK",
                                          nd - spec.n_cores, None, nd == spec.n_cores,
                                          "YOLO yalnızca öneri verir; ölçüm klasik yöntemden gelir"))
        if yolo.get("winding_status") == "OK" and spec.view == "side" and spec.lighting in ("front", "both"):
            exp = truth.get("winding_class") or "PLAIN"
            rows.append(ComparisonRow("YOLO: sargı türü", "", exp, yolo["winding_class"], "OK",
                                      within_target=yolo["winding_class"] == exp,
                                      note=f"model skoru {yolo['winding_score']:.2f} (kalibre edilmemiş)"))
    timings["total"] = (time.perf_counter() - t0) * 1000
    overlay = draw_simulation_overlay(frame, dres, wres, sres, yolo)
    rep = SimulationReport(spec, cam, truth, frame, overlay, rows, dres, wres, sres, yolo, timings, seed)
    rep.frame_back = frame_back
    return rep


def winding_geometry(dres_back, yolo: dict):
    """Sargı analizine kablo konumu: (merkez, eksen açısı, çap px) ve kaynağı.

    Öncelik: (1) aynı pozdaki arka ışıklı karenin klasik çap ölçümü, (2) YOLO ``kablo_yan`` maskesi,
    (3) yok → sargı modülü kendi bant bulucusunu kullanır (ön ışıkta zayıf)."""
    if dres_back is not None and dres_back.kind is ShapeKind.SIDE and dres_back.diameter_px.value is not None \
            and dres_back.edge_lines and dres_back.axis_angle_deg is not None:
        pts = np.array([p for ln in dres_back.edge_lines for p in ln], np.float64)
        return ((float(pts[:, 0].mean()), float(pts[:, 1].mean())), float(dres_back.axis_angle_deg),
                float(dres_back.diameter_px.value)), "arka ışıklı karedeki klasik kenar ölçümü"
    for d, poly in zip(yolo.get("detections", []), yolo.get("_masks", [])):
        if d["class_name"] == "kablo_yan" and poly is not None:
            from ai.yolo_runtime import SegDetection

            g = SegDetection(0, "kablo_yan", d["score"], tuple(d["box_xywh"]), np.asarray(poly)).side_geometry()
            if g is not None:
                return g, "YOLO11 segmentasyon maskesi"
    return None, None


def _avg_row(rows, name, truth, values, sres):
    if truth is None:
        return
    if not values:
        rows.append(ComparisonRow(name, "mm", truth, None, "NOT_VISIBLE"))
        return
    m = float(np.mean(values))
    err = m - truth
    rows.append(ComparisonRow(name, "mm", truth, m, sres.core_count_status.value, err, err / truth * 100,
                              abs(err) <= max(TARGET_ABS_MM, TARGET_REL * truth), f"{len(values)} damarın ortalaması"))


def run_yolo(frame: np.ndarray, spec: CableSpec | None = None) -> dict:
    out: dict = {"segment_status": "MODEL_UNAVAILABLE", "winding_status": "MODEL_UNAVAILABLE", "detections": []}
    try:
        from ai.yolo_runtime import get_cable_segmenter, get_winding_classifier
    except Exception as exc:   # pragma: no cover - isteğe bağlı
        out["message"] = str(exc)
        return out
    seg = get_cable_segmenter(profile="DIS_YUZEY" if spec is None or spec.view == "side" else "KESIT")
    if seg.available:
        dets = seg.detect(frame)
        out.update(segment_status="OK", segment_model=seg.model_name,
                   detections=[d.as_dict() for d in dets], _masks=[d.polygon for d in dets])
    else:
        out["segment_message"] = seg.message_tr
    if spec is None or (spec.view == "side"):
        cls = get_winding_classifier()
        if cls.available:
            r = cls.classify(frame)
            if r is not None:
                out.update(winding_status="OK", winding_model=cls.model_name, winding_class=r[0],
                           winding_score=r[1], winding_top=r[2])
        else:
            out["winding_message"] = cls.message_tr
    return out


def draw_simulation_overlay(frame: np.ndarray, dres, wres, sres, yolo: dict) -> np.ndarray:
    out = frame.copy()
    t = max(1, out.shape[1] // 640)
    if yolo:
        for d, poly in zip(yolo.get("detections", []), yolo.get("_masks", [])):
            col = {"kablo_yan": (255, 160, 0), "kablo_uc": (255, 0, 200), "damar": (0, 200, 255)}.get(
                d["class_name"], (200, 200, 200))
            if poly is not None and len(poly) >= 3:
                cv2.polylines(out, [np.asarray(poly, np.int32)], True, col, t, cv2.LINE_AA)
            x, y, w, h = d["box_xywh"]
            cv2.putText(out, f"YOLO {d['class_name']} {d['score']:.2f}", (int(x), max(12, int(y) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, col, t, cv2.LINE_AA)
    if wres is not None and wres.families:
        from winding.analysis import draw_winding_overlay

        out = draw_winding_overlay(out, wres)
    if sres is not None and sres.n_cores:
        from cross_section.analysis import draw_cross_section_overlay

        out = draw_cross_section_overlay(out, sres)
    if dres is not None:
        for (p0, p1) in dres.edge_lines:
            cv2.line(out, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 255, 0), t, cv2.LINE_AA)
        if dres.ellipse is not None:
            (ex, ey), (ma, mi), ang = dres.ellipse
            cv2.ellipse(out, ((ex, ey), (ma, mi), ang), (0, 255, 0), t, cv2.LINE_AA)
        elif dres.circle is not None:
            cx, cy, r = dres.circle
            cv2.circle(out, (int(cx), int(cy)), int(r), (0, 255, 0), t, cv2.LINE_AA)
        for p in dres.edge_points[::4]:
            cv2.circle(out, (int(p[0]), int(p[1])), 1, (0, 255, 255), -1)
        if dres.diameter_mm.value is not None:
            txt = f"D = {dres.diameter_mm.value:.3f} mm"
        elif dres.diameter_px.value is not None:
            txt = f"D = {dres.diameter_px.value:.1f} px"
        else:
            txt = "D = olculemedi"
        cv2.putText(out, txt, (10, out.shape[0] - 14 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * t, (0, 255, 0), 2 * t,
                    cv2.LINE_AA)
    # her karede görünür simülasyon etiketi
    # sağ üst köşe: analiz yazılarının (sol üst / sol alt) üstüne binmesin
    x0 = out.shape[1] - 330 * t
    cv2.rectangle(out, (x0, 0), (out.shape[1], 22 * t), (0, 0, 160), -1)
    cv2.putText(out, "SIMULASYON - gercek olcum degildir", (x0 + 8, 16 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * t,
                (255, 255, 255), t, cv2.LINE_AA)
    return out
