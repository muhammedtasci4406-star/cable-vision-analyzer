"""Model atölyesi (v0.14): veri seti, sınıflandırıcı eğitimi, sürümlü model kaydı ve anomali ısı haritası.

Bütün uzun işler ``TaskRunner`` ile arka planda çalışır; arayüz donmaz. Hesaplar mevcut modüllerdedir
(``dataset_tools``, ``tools.dataset_qc.make_split``, ``training.workflow``, ``training.registry``,
``ai.anomaly``); bu pencere yalnızca onları çağırır.

Kurallar (kullanıcı şartnamesi):
* Test seti yalnızca GERÇEK görüntülerden oluşur; bölme numune/oturum bazlıdır (``items_from_dataset``).
* Harici veri otomatik karıştırılmaz; sentetik veri yalnızca eğitimde kullanılabilir.
* Durdurulan eğitim kayda eklenmez. "Doğrulandı" durumu ``ModelRegistry.promote_validated`` kurallarıyla verilir.
* Anomali modeli yalnızca "anormal bölge" gösterir; kusur türü adlandırmaz.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dataset_tools.tasks import TASKS
from interface.task_runner import TaskRunner

log = logging.getLogger(__name__)

ARCHS = ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large")
STATUS_TR = {"EGITILMEDI": "Eğitilmedi", "ADAY": "Aday (doğrulanmadı)", "DOGRULANDI": "Doğrulandı"}


def torch_available() -> tuple[bool, str]:
    """torch'u içe aktarmadan (pencere açılışı yavaşlamasın) kurulu olup olmadığına bakar."""
    import importlib.util

    missing = [m for m in ("torch", "torchvision") if importlib.util.find_spec(m) is None]
    if missing:
        return False, (f"{', '.join(missing)} kurulu değil. Eğitim için: pip install -r requirements-ml.txt")
    return True, ""


# ---------------------------------------------------------------- arka plan işleri (Qt'siz, test edilebilir)

def qc_job(root: str) -> dict:
    from dataset_tools.qc import run_qc, write_report

    rep = run_qc(root)
    j, _t = write_report(rep, Path(root) / "metadata")
    return {"ok": rep.ok_for_training, "text": rep.summary_tr(), "report": str(j)}


def load_images(folder: str | Path, limit: int = 400) -> list[np.ndarray]:
    from dataset_tools.manifest import IMAGE_EXTS, read_image

    out = []
    for p in sorted(Path(folder).iterdir()) if Path(folder).is_dir() else []:
        if p.suffix.lower() in IMAGE_EXTS and (im := read_image(p)) is not None:
            out.append(im)
            if len(out) >= limit:
                break
    return out


def build_anomaly_job(folder: str, out_dir: str, use_torch: bool, val_every: int = 4,
                      progress: Callable[[str], None] | None = None) -> dict:
    """Normal görüntülerden PatchCore-lite kurar; her ``val_every``. görüntü eşik için ayrılır (eğitimde yok)."""
    from ai.anomaly import HandcraftedExtractor, PatchCoreLite, TorchvisionExtractor

    say = progress or (lambda _t: None)
    imgs = load_images(folder)
    if len(imgs) < 4:
        raise ValueError(f"En az 4 normal görüntü gerekli ({len(imgs)} bulundu): {folder}")
    val = imgs[::val_every]
    fit = [im for i, im in enumerate(imgs) if i % val_every]
    ext = TorchvisionExtractor(pretrained=True) if use_torch else HandcraftedExtractor()
    say(f"{len(fit)} görüntüyle normal model kuruluyor, {len(val)} görüntü eşik için ayrıldı…")
    m = PatchCoreLite(ext).fit(fit, {"klasor": len(fit)})
    m.meta["normal_folder"] = str(Path(folder).resolve())
    thr = m.calibrate_threshold(val)
    d = m.save(Path(out_dir) / f"anomali_{datetime.now():%Y%m%d-%H%M%S}")
    say(f"Eşik {thr:.4f}; kaydedildi: {d}")
    return {"path": str(d), "threshold": thr, "n_fit": len(fit), "n_val": len(val), "extractor": ext.describe()}


def load_anomaly_model(folder: str | Path):
    from ai.anomaly import HandcraftedExtractor, PatchCoreLite, TorchvisionExtractor

    meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))
    name = (meta.get("extractor") or {}).get("name", "handcrafted")
    ext = HandcraftedExtractor() if name == "handcrafted" else TorchvisionExtractor(pretrained=True)
    return PatchCoreLite.load(folder, ext)


# ------------------------------------------------------------------------------------------- pencere

class ModelWorkshop(QDialog):
    log = pyqtSignal(str)
    overlay_ready = pyqtSignal(object, str)          # (BGR görüntü, açıklama) → ana pencere "Yakalanan kare"
    runtime_model_changed = pyqtSignal(str)          # çalışma zamanına verilen model yolu

    def __init__(self, dataset_root: str | Path, registry_root: str | Path, runs_dir: str | Path,
                 anomaly_dir: str | Path, runtime_cls_path: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model atölyesi — veri seti, eğitim, model kaydı, anomali")
        self.resize(860, 660)
        self.registry_root = Path(registry_root)
        self.runs_dir = Path(runs_dir)
        self.anomaly_dir = Path(anomaly_dir)
        self.runtime_cls_path = Path(runtime_cls_path)
        self.frame_provider: Callable[[], Any] = lambda: None          # yakalanan kare (BGR)
        self.confirm: Callable[[str], bool] = self._ask                 # testlerde değiştirilebilir
        self.anomaly_model = None
        self.anomaly_result = None
        self.anomaly_frame = None                                       # sonucun ait olduğu kare (kimlik karşılaştırması)
        self.anomaly_overlay = None
        self._stop = False
        self._runner = TaskRunner(self)
        self._runner.finished.connect(self._on_done)
        self._runner.progress.connect(self._on_progress)
        self._pending: str | None = None                                # hangi iş sürüyor

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_dataset(Path(dataset_root)), "Veri seti")
        self.tabs.addTab(self._build_training(), "Eğitim")
        self.tabs.addTab(self._build_registry(), "Model kaydı")
        self.tabs.addTab(self._build_anomaly(), "Anomali")
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.reload_registry()
        self.reload_anomaly_models()

    # ---------------------------------------------------------------- ortak
    def _ask(self, text: str) -> bool:
        return QMessageBox.question(self, "Onay", text) == QMessageBox.Yes

    def _start(self, name: str, fn, *args, **kwargs) -> bool:
        if self._runner.busy:
            self.status.setText(f"Başka bir iş sürüyor ({self._pending}); bitmesini bekleyin.")
            return False
        self._pending = name
        self.status.setText(f"Çalışıyor: {name}…")
        return self._runner.start(fn, *args, **kwargs)

    def _on_progress(self, text: str) -> None:
        self.status.setText(text)
        if self._pending == "eğitim":
            self.train_out.appendPlainText(text)
        elif self._pending == "anomali modeli":
            self.an_out.appendPlainText(text)

    def _on_done(self, res: Any, err: str) -> None:
        name, self._pending = self._pending, None
        self.status.setText(f"{name}: " + ("HATA — " + err if err else "tamamlandı"))
        handler = {"kalite kontrolü": self._qc_done, "eğitim": self._train_done,
                   "anomali modeli": self._anomaly_built, "anomali analizi": self._anomaly_done}.get(name or "")
        if handler is not None:
            handler(res, err)
        self.log.emit(f"Model atölyesi: {name} " + ("başarısız" if err else "tamamlandı"))

    @property
    def busy(self) -> bool:
        return self._runner.busy

    def shutdown(self) -> None:
        self._stop = True
        self._runner.wait_idle(60000)

    # ------------------------------------------------------------- 1. veri seti
    def _build_dataset(self, root: Path) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.ds_root = QLineEdit(str(root))
        rb = QHBoxLayout()
        rb.addWidget(self.ds_root, 1)
        b = QPushButton("Seç…")
        b.clicked.connect(self._pick_root)
        rb.addWidget(b)
        f.addRow("Veri seti klasörü:", rb)
        self.test_frac = QDoubleSpinBox()
        self.test_frac.setRange(0.1, 0.5)
        self.test_frac.setSingleStep(0.05)
        self.test_frac.setValue(0.3)
        self.split_overwrite = QCheckBox("Var olan bölmenin üzerine yaz (eski modellerin test seti değişir)")
        f.addRow("Test oranı (numune bazlı):", self.test_frac)
        f.addRow(self.split_overwrite)
        v.addLayout(f)
        hb = QHBoxLayout()
        for text, slot in (("Klasör yapısını oluştur", self.init_dataset), ("Yeni görüntüleri manifeste ekle",
                                                                             self.register_images),
                           ("Bölme oluştur", self.make_split), ("Kalite kontrolü", self.run_qc)):
            bt = QPushButton(text)
            bt.clicked.connect(lambda _=False, s=slot: s())
            hb.addWidget(bt)
        v.addLayout(hb)
        self.ds_out = QPlainTextEdit()
        self.ds_out.setReadOnly(True)
        self.ds_out.setPlainText(
            "1) Klasör yapısını oluşturun. 2) Kendi kameranızla çektiğiniz görüntüleri raw/<sınıf>/ altına koyun. "
            "3) Manifeste ekleyin ve metadata/images.csv içinde numune_id ve oturum alanlarını doldurun. "
            "4) Bölme oluşturun (numune+oturum bazlı). 5) Kalite kontrolü hatasızsa eğitime geçin.\n"
            "Harici veri (external/) eğitime otomatik karıştırılmaz.")
        v.addWidget(self.ds_out, 1)
        return w

    def _pick_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Veri seti klasörü", self.ds_root.text())
        if d:
            self.ds_root.setText(d)

    @property
    def dataset_root(self) -> Path:
        return Path(self.ds_root.text())

    def init_dataset(self) -> dict:
        from dataset_tools.layout import init_layout

        r = init_layout(self.dataset_root)
        self.ds_out.setPlainText(f"Yapı hazır: {r['root']} — {len(r['created'])} yeni öğe (var olanlara "
                                 "dokunulmadı).")
        return r

    def register_images(self) -> dict | None:
        from dataset_tools.manifest import register_new_images

        if not (self.dataset_root / "metadata").is_dir():
            self.ds_out.setPlainText("metadata/ yok: önce klasör yapısını oluşturun.")
            return None
        r = register_new_images(self.dataset_root)
        self.ds_out.setPlainText(f"Manifeste eklenen: {r['added']} (toplam {r['total']}); okunamayan: "
                                 f"{len(r['unreadable'])}"
                                 + ("\nnumune_id ve oturum alanlarını metadata/images.csv içinde doldurun."
                                    if r["added"] else ""))
        return r

    def make_split(self) -> Path | None:
        from dataset_tools.split import write_split_file

        try:
            p = write_split_file(self.dataset_root, self.test_frac.value(), 0, True, self.split_overwrite.isChecked())
        except (FileExistsError, ValueError, OSError) as exc:
            self.ds_out.setPlainText(f"Bölme yapılamadı: {exc}")
            return None
        self.ds_out.setPlainText(f"Bölme yazıldı: {p}")
        return p

    def run_qc(self) -> bool:
        return self._start("kalite kontrolü", qc_job, str(self.dataset_root))

    def _qc_done(self, res: dict | None, err: str) -> None:
        self.ds_out.setPlainText(err or (res["text"] + f"\n\nRapor: {res['report']}"))

    # ---------------------------------------------------------------- 2. eğitim
    def _build_training(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        ok, msg = torch_available()
        f = QFormLayout()
        self.task_combo = QComboBox()
        for k, t in TASKS.items():
            if t.kind == "classify":
                self.task_combo.addItem(f"{k} — {t.description_tr[:60]}", k)
        f.addRow("Görev:", self.task_combo)
        ab = QHBoxLayout()
        self.arch_checks = {}
        for a in ARCHS:
            c = QCheckBox(a)
            c.setChecked(a in ("resnet18", "mobilenet_v3_small"))
            ab.addWidget(c)
            self.arch_checks[a] = c
        f.addRow("Mimariler (karşılaştırılır):", ab)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 500)
        self.epochs.setValue(30)
        self.batch = QSpinBox()
        self.batch.setRange(1, 256)
        self.batch.setValue(16)
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(5)
        self.lr.setRange(1e-5, 0.5)
        self.lr.setValue(1e-3)
        self.imgsz = QSpinBox()
        self.imgsz.setRange(32, 640)
        self.imgsz.setSingleStep(32)
        self.imgsz.setValue(224)
        self.device = QComboBox()
        for label, val in (("Otomatik (CUDA varsa GPU, yoksa CPU)", "auto"), ("CPU", "cpu"), ("CUDA (GPU)", "cuda")):
            self.device.addItem(label, val)
        self.pretrained = QCheckBox("ImageNet ön-eğitimli ağırlık (torchvision; internet gerekir, lisans meta'ya "
                                    "yazılır)")
        self.use_synth = QCheckBox("Sentetik görüntüleri eğitimde kullan (test her zaman yalnızca gerçek)")
        self.use_synth.setChecked(True)
        self.register_check = QCheckBox("En iyi mimariyi model kaydına ADAY olarak ekle")
        self.register_check.setChecked(True)
        for label, wid in (("Epoch:", self.epochs), ("Batch:", self.batch), ("Öğrenme oranı:", self.lr),
                           ("Görüntü boyu:", self.imgsz), ("Cihaz:", self.device)):
            f.addRow(label, wid)
        f.addRow(self.pretrained)
        f.addRow(self.use_synth)
        f.addRow(self.register_check)
        v.addLayout(f)
        hb = QHBoxLayout()
        self.train_btn = QPushButton("Eğit")
        self.train_btn.clicked.connect(lambda: self.start_training())
        self.stop_btn = QPushButton("Durdur")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        hb.addWidget(self.train_btn)
        hb.addWidget(self.stop_btn)
        v.addLayout(hb)
        self.train_out = QPlainTextEdit()
        self.train_out.setReadOnly(True)
        v.addWidget(self.train_out, 1)
        if not ok:
            self.train_btn.setEnabled(False)
            self.train_out.setPlainText(msg)
        return w

    def training_config(self):
        from training.config import TrainConfig

        task = self.task_combo.currentData()
        return TrainConfig(task=task, architecture="resnet18", epochs=self.epochs.value(),
                           batch_size=self.batch.value(), learning_rate=self.lr.value(), imgsz=self.imgsz.value(),
                           device=self.device.currentData(),
                           augmentation_policy="winding_cls" if task == "winding_cls" else "",
                           include_synthetic_in_train=self.use_synth.isChecked(),
                           dataset_root=str(self.dataset_root))

    def start_training(self) -> bool:
        from training.workflow import train_and_register

        archs = [a for a, c in self.arch_checks.items() if c.isChecked()]
        if not archs:
            self.train_out.setPlainText("En az bir mimari seçin.")
            return False
        try:
            cfg = self.training_config()
            cfg.validate()
        except ValueError as exc:
            self.train_out.setPlainText(str(exc))
            return False
        self._stop = False
        out = self.runs_dir / f"{cfg.task}_{datetime.now():%Y%m%d-%H%M%S}"
        started = self._start("eğitim", train_and_register, str(self.dataset_root), cfg, archs, str(out),
                              str(self.registry_root) if self.register_check.isChecked() else None,
                              self.pretrained.isChecked(), progress=True, should_stop=lambda: self._stop)
        if started:
            self.train_out.setPlainText(f"Eğitim başladı: {', '.join(archs)} → {out}")
            self.train_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
        return started

    def stop_training(self) -> None:
        self._stop = True
        self.train_out.appendPlainText("Durdurma istendi: geçerli epoch bitince durur; model kayda eklenmez.")

    def _train_done(self, res: dict | None, err: str) -> None:
        self.train_btn.setEnabled(torch_available()[0])
        self.stop_btn.setEnabled(False)
        if err:
            self.train_out.appendPlainText(f"Eğitim başarısız: {err}")
            return
        lines = ["", "mimari | doğruluk | makro-F1 | parametre | CPU ms"]
        for r in res["rows"]:
            lines.append(f"{r['arch']} | {r['accuracy']} | {r['macro_f1']} | {r['n_params']} | {r['cpu_latency_ms']}")
        lines.append("Metrikler yalnızca bu veri setinin test bölümü içindir (test kaynakları: "
                     f"{res['summary'].get('test_sources')}).")
        if res["registered"]:
            lines.append(f"Kayda eklendi: {res['registered']} ({STATUS_TR.get(res['status'], res['status'])})")
        self.train_out.appendPlainText("\n".join(lines))
        i = self.reg_task.findData((res["registered"] or "").split("/")[0])
        if i >= 0 and i != self.reg_task.currentIndex():
            self.reg_task.setCurrentIndex(i)          # yeni sürümü göster (yeniden yükler)
        else:
            self.reload_registry()

    # ----------------------------------------------------------- 3. model kaydı
    def _build_registry(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        hb = QHBoxLayout()
        self.reg_task = QComboBox()
        for k in TASKS:
            self.reg_task.addItem(k, k)
        self.reg_task.currentIndexChanged.connect(lambda _: self.reload_registry())
        hb.addWidget(QLabel("Görev:"))
        hb.addWidget(self.reg_task, 1)
        rl = QPushButton("Yenile")
        rl.clicked.connect(self.reload_registry)
        hb.addWidget(rl)
        v.addLayout(hb)
        self.reg_table = QTableWidget(0, 7)
        self.reg_table.setHorizontalHeaderLabels(["Sürüm", "Mimari", "Durum", "Eğitim", "Test kaynakları",
                                                  "Makro-F1", "Lisans / başlangıç"])
        self.reg_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.reg_table.horizontalHeader().setStretchLastSection(True)
        self.reg_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.reg_table.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.reg_table, 1)
        f = QFormLayout()
        self.reason = QLineEdit()
        self.reason.setPlaceholderText("ör. 2027-01 gerçek test seti, 12 numune, QC raporu hatasız")
        f.addRow("Doğrulama gerekçesi:", self.reason)
        v.addLayout(f)
        bb = QHBoxLayout()
        self.export_btn = QPushButton("Çalışma zamanına ver (sargı analizi kullanır)")
        self.export_btn.clicked.connect(lambda: self.export_selected())
        self.promote_btn = QPushButton("Doğrulandı olarak işaretle")
        self.promote_btn.clicked.connect(lambda: self.promote_selected())
        bb.addWidget(self.export_btn)
        bb.addWidget(self.promote_btn)
        v.addLayout(bb)
        self.reg_out = QPlainTextEdit()
        self.reg_out.setReadOnly(True)
        self.reg_out.setMaximumHeight(140)
        self.reg_out.setPlainText("'Doğrulandı' yalnızca GERÇEK, eğitimden numune/oturum bazında ayrılmış ve QC'den "
                                  "geçmiş test setiyle değerlendirilmiş ADAY modele verilebilir.")
        v.addWidget(self.reg_out)
        return w

    def _registry(self):
        from training.registry import ModelRegistry

        return ModelRegistry(self.registry_root)

    def reload_registry(self) -> None:
        task = self.reg_task.currentData()
        try:
            versions = self._registry().versions(task)
        except (OSError, ValueError) as exc:
            self.reg_out.setPlainText(f"Kayıt okunamadı: {exc}")
            versions = []
        self._versions = versions
        self.reg_table.setRowCount(len(versions))
        for i, mv in enumerate(versions):
            m = mv.meta
            data = m.get("data") or {}
            f1 = None
            try:
                metrics = json.loads((mv.path / "metrics.json").read_text(encoding="utf-8"))
                rows = metrics.get("comparison") or []
                best = [r for r in rows if r.get("arch") == m.get("architecture")]
                f1 = (best[0] if best else metrics).get("macro_f1")
            except (OSError, ValueError):
                pass
            cells = (mv.version, m.get("architecture", ""), STATUS_TR.get(mv.status, mv.status),
                     (m.get("trained") or "")[:16], str(data.get("test_sources") or "—"),
                     "—" if f1 is None else f"{f1:.3f}", m.get("license_notes", ""))
            for j, t in enumerate(cells):
                it = QTableWidgetItem(t)
                it.setData(Qt.UserRole, i)
                self.reg_table.setItem(i, j, it)
        self.export_btn.setEnabled(task == "winding_cls")
        self.export_btn.setToolTip("" if task == "winding_cls" else
                                   "Uygulama şu an yalnızca sargı sınıflandırıcısını (winding_cls) çalıştırıyor")

    def _selected(self):
        r = self.reg_table.currentRow()
        return self._versions[r] if 0 <= r < len(self._versions) else None

    def export_selected(self) -> Path | None:
        from training.registry import RegistryError

        mv = self._selected()
        if mv is None:
            self.reg_out.setPlainText("Bir sürüm seçin.")
            return None
        if mv.task != "winding_cls":
            self.reg_out.setPlainText("Uygulama şu an yalnızca winding_cls modelini çalıştırıyor.")
            return None
        dst = self.runtime_cls_path
        warn = "" if mv.status == "DOGRULANDI" else " Model gerçek test verisiyle DOĞRULANMADI (ADAY)."
        if not self.confirm(f"{mv.task}/{mv.version} sargı analizinde kullanılacak ({dst.name}).{warn} "
                            "Var olan dosya .bak olarak saklanır. Devam edilsin mi?"):
            return None
        try:
            if dst.exists():
                for suffix in (".onnx", ".json"):
                    src = dst.with_suffix(suffix)
                    if src.exists():
                        shutil.copy2(src, src.with_name(src.name + ".bak"))
            out = self._registry().export_for_runtime(mv, dst)
        except (RegistryError, OSError) as exc:
            self.reg_out.setPlainText(f"Verilemedi: {exc}")
            return None
        try:
            from ai.yolo_runtime import get_winding_classifier, model_paths

            if out.resolve() == model_paths("yolo_winding_cls")[0].resolve():
                get_winding_classifier(reload=True)
        except Exception as exc:  # noqa: BLE001 — yeniden yükleme hatası dışa aktarımı geri almaz
            log.error("Sınıflandırıcı yeniden yüklenemedi: %s", exc)
        self.reg_out.setPlainText(f"Çalışma zamanına verildi: {out}.{warn}")
        self.runtime_model_changed.emit(str(out))
        self.log.emit(f"Sargı modeli değişti: {mv.task}/{mv.version} ({mv.status})")
        return out

    def promote_selected(self) -> bool:
        from training.registry import RegistryError

        mv = self._selected()
        if mv is None:
            self.reg_out.setPlainText("Bir sürüm seçin.")
            return False
        reason = self.reason.text().strip()
        if not reason:
            self.reg_out.setPlainText("Doğrulama gerekçesini yazın (hangi test seti, ne zaman).")
            return False
        try:
            self._registry().promote_validated(mv, reason)
        except RegistryError as exc:
            self.reg_out.setPlainText(str(exc))
            return False
        self.reg_out.setPlainText(f"{mv.task}/{mv.version} doğrulandı olarak işaretlendi.")
        self.reload_registry()
        return True

    # ---------------------------------------------------------------- 4. anomali
    def _build_anomaly(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.normal_dir = QLineEdit(str(Path(self.ds_root.text()) / "defects" / "normal"))
        f.addRow("Normal (kusursuz) görüntüler:", self.normal_dir)
        self.an_torch = QCheckBox("Ön-eğitimli WideResNet öznitelikleri (torchvision, internet gerekir)")
        self.an_torch.setEnabled(torch_available()[0])
        f.addRow(self.an_torch)
        v.addLayout(f)
        hb = QHBoxLayout()
        b = QPushButton("Normal modeli kur")
        b.clicked.connect(lambda: self.build_anomaly())
        hb.addWidget(b)
        self.an_combo = QComboBox()
        hb.addWidget(self.an_combo, 1)
        lb = QPushButton("Yükle")
        lb.clicked.connect(lambda: self.load_selected_anomaly())
        hb.addWidget(lb)
        v.addLayout(hb)
        self.an_run_btn = QPushButton("Yakalanan karede anormal bölgeleri göster")
        self.an_run_btn.clicked.connect(lambda: self.run_anomaly())
        v.addWidget(self.an_run_btn)
        self.an_out = QPlainTextEdit()
        self.an_out.setReadOnly(True)
        self.an_out.setPlainText(
            "Model yalnızca kusursuz yüzey görüntüleriyle kurulur; görüntülerin dörtte biri eşik için ayrılır. "
            "Çıktı yalnızca \"anormal bölge\" ısı haritasıdır: kusur türü belirtilmez ve gerçek kusurlu "
            "örneklerle doğrulanmadıkça karar düşük güvenlidir. Isı haritası Yakalanan kare sekmesinde gösterilir.")
        v.addWidget(self.an_out, 1)
        return w

    def reload_anomaly_models(self, select: str | None = None) -> None:
        self.an_combo.clear()
        if self.anomaly_dir.is_dir():
            for d in sorted(self.anomaly_dir.glob("anomali_*"), reverse=True):
                if (d / "meta.json").exists():
                    self.an_combo.addItem(d.name, str(d))
        if select:
            i = self.an_combo.findData(select)
            if i >= 0:
                self.an_combo.setCurrentIndex(i)

    def build_anomaly(self) -> bool:
        return self._start("anomali modeli", build_anomaly_job, self.normal_dir.text(), str(self.anomaly_dir),
                           self.an_torch.isChecked(), progress=True)

    def _anomaly_built(self, res: dict | None, err: str) -> None:
        if err:
            self.an_out.appendPlainText(f"Kurulamadı: {err}")
            return
        self.reload_anomaly_models(select=res["path"])
        self.load_selected_anomaly()

    def load_selected_anomaly(self) -> bool:
        d = self.an_combo.currentData()
        if not d:
            self.an_out.appendPlainText("Kayıtlı anomali modeli yok: önce normal modeli kurun.")
            return False
        try:
            self.anomaly_model = load_anomaly_model(d)
        except (OSError, ValueError, KeyError) as exc:
            self.an_out.appendPlainText(f"Yüklenemedi: {exc}")
            return False
        m = self.anomaly_model.meta
        self.an_out.appendPlainText(f"Yüklendi: {Path(d).name} — {m.get('n_train_images')} normal görüntü, eşik "
                                    f"{self.anomaly_model.threshold}, öznitelik {m.get('extractor', {}).get('name')}")
        return True

    def run_anomaly(self) -> bool:
        if self.anomaly_model is None and not self.load_selected_anomaly():
            return False
        frame = self.frame_provider()
        if frame is None:
            self.an_out.appendPlainText("Yakalanan kare yok: önce bir kare yakalayın.")
            return False
        model = self.anomaly_model
        return self._start("anomali analizi", lambda: (frame, model.predict(frame)))

    def _anomaly_done(self, res, err: str) -> None:
        if err:
            self.an_out.appendPlainText(f"Analiz başarısız: {err}")
            return
        from ai.anomaly import draw_anomaly_overlay

        frame, r = res
        self.anomaly_result, self.anomaly_frame = r, frame
        verdict = ("karar yok (eşik yok)" if r.is_anomalous is None else
                   f"{len(r.regions)} anormal bölge" if r.is_anomalous else "anormal bölge bulunmadı")
        thr = f"{r.threshold:.4f}" if r.threshold is not None else "—"
        text = f"Anomali: skor {r.image_score:.4f} / eşik {thr} — {verdict}"
        self.an_out.appendPlainText(text + "\n" + "\n".join(r.notes))
        self.anomaly_overlay = draw_anomaly_overlay(frame, r)
        self.overlay_ready.emit(self.anomaly_overlay, text + " (düşük güven)")

    def anomaly_record_for(self, frame) -> dict | None:
        """Ölçüm kaydı için: sonuç bu kareye aitse özet (model ve eşik bilgisiyle), değilse None."""
        if self.anomaly_result is None or frame is None or self.anomaly_frame is not frame:
            return None
        m = self.anomaly_model.meta if self.anomaly_model is not None else {}
        return dict(self.anomaly_result.as_dict(), model=self.an_combo.currentText() or None,
                    method=m.get("method", "PatchCore-lite"), extractor=(m.get("extractor") or {}).get("name"),
                    n_train_images=m.get("n_train_images"))
