# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller tarifi (v0.17): tek klasör (onedir) Windows uygulaması.

Kullanım (proje kökünde, .venv etkin):  pyinstaller packaging/cva.spec --noconfirm
Çıktı: dist/CableVisionAnalyzer/CableVisionAnalyzer.exe  → Inno Setup (packaging/CableVisionAnalyzer.iss)

Yazılabilir veriler (results, logs, dataset, models) kurulu sürümde %LOCALAPPDATA%\\CableVisionAnalyzer altına
yazılır (config.DATA_ROOT). Paket yalnızca okunur dosyaları taşır.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent          # noqa: F821 (PyInstaller sağlar)

datas = [(str(f), "ai/builtin") for f in sorted((ROOT / "ai" / "builtin").iterdir())
         if f.suffix in (".onnx", ".json", ".npz")]          # .pt (eğitim ağırlıkları) pakete girmez
datas += [
    (str(ROOT / "reports" / "fonts"), "reports/fonts"),
    (str(ROOT / "catalog" / "data"), "catalog/data"),
    (str(ROOT / "database" / "migrations"), "database/migrations"),
    (str(ROOT / "validation" / "sablonlar"), "validation/sablonlar"),
    (str(ROOT / "line_sizing" / "data"), "line_sizing/data"),
    (str(ROOT / "requirements.txt"), "."),
    (str(ROOT / "requirements-lock.txt"), "."),
    (str(ROOT / "README.md"), "."),
]
for opt in ("rapidocr_onnxruntime",):              # OCR modelleri (kuruluysa)
    try:
        datas += collect_data_files(opt)
    except Exception:
        pass

hiddenimports = (collect_submodules("interface") + collect_submodules("measurement") + collect_submodules("reports")
                 + collect_submodules("database") + collect_submodules("sqlalchemy.dialects.sqlite")
                 # v0.25: örnekler/test/OpenGL/Jupyter alt paketleri ALINMAZ (içe aktarılırken çöküyor, gereksiz)
                 + collect_submodules("alembic", filter=lambda m: ".testing" not in m)
                 + collect_submodules("pyqtgraph", filter=lambda m: not any(
                     x in m for x in (".examples", ".opengl", ".jupyter", ".canvas")))
                 + ["openpyxl", "onnxruntime", "PyQt5.sip", "mako", "mako.template"])

# Eğitim yığını pakete girmez (boyut ve lisans): torch/ultralytics yalnızca geliştirici kurulumunda.
excludes = ["torch", "torchvision", "ultralytics", "matplotlib", "tkinter", "IPython", "pytest",
            "pyqtgraph.examples", "pyqtgraph.opengl", "pyqtgraph.jupyter", "alembic.testing"]

a = Analysis([str(ROOT / "main.py")], pathex=[str(ROOT)], datas=datas, hiddenimports=hiddenimports,
             excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="CableVisionAnalyzer", console=False,
          icon=None, version=None, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="CableVisionAnalyzer", upx=False)
