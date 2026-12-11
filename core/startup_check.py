"""Başlangıç ortam denetimi ve hata yakalama (v0.15.1).

Amaç: program "hiçbir şey yazmadan kapanırsa" nedenini görünür kılmak.
* Eksik / çakışan paketleri Qt yüklenmeden önce, okunur bir Türkçe mesajla bildirir.
* Yakalanmamış Python hatalarını günlüğe yazar ve (Qt varsa) bir uyarı penceresinde gösterir.
* Yerel (DLL) çökmelerde ``faulthandler`` yığın izini konsola (konsol yoksa ``logs/cokme_kaydi.log``) yazar.

Bu modül yalnızca standart kütüphaneyi içe aktarır; ağır paketler (cv2, numpy, PyQt5) burada yüklenmez.
"""

from __future__ import annotations

import faulthandler
import importlib.util
import logging
import os
import platform
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from types import TracebackType
from typing import IO, Callable

log = logging.getLogger(__name__)

TESTED_PYTHON: tuple[tuple[int, int], ...] = ((3, 11), (3, 12), (3, 13))
MIN_PYTHON: tuple[int, int] = (3, 10)

# (içe aktarma adı, pip paket adı)
REQUIRED: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("cv2", "opencv-python-headless"),
    ("PyQt5", "PyQt5"),
    ("openpyxl", "openpyxl"),
    ("reportlab", "reportlab"),
)
# Qt'li OpenCV dağıtımları PyQt5 ile aynı ortamda Qt eklenti çakışmasına yol açar.
GUI_OPENCV = ("opencv-python", "opencv-contrib-python")
HEADLESS_OPENCV = ("opencv-python-headless", "opencv-contrib-python-headless")


@dataclass
class EnvReport:
    python: str
    executable: str
    platform: str
    missing: list[str] = field(default_factory=list)          # pip paket adları
    versions: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing

    def install_hint(self) -> str:
        req = Path(__file__).resolve().parent.parent / "requirements.txt"
        return f"{_q(self.executable)} -m pip install -r {_q(str(req))}"

    def as_text(self) -> str:
        lines = [f"Python   : {self.python}", f"Yorumlayıcı: {self.executable}", f"Sistem   : {self.platform}"]
        lines += [f"{k:<24}: {v}" for k, v in sorted(self.versions.items())]
        if self.missing:
            lines.append("EKSİK PAKETLER: " + ", ".join(self.missing))
            lines.append("Kurmak için: " + self.install_hint())
        lines += [f"UYARI: {w}" for w in self.warnings]
        return "\n".join(lines)


def _q(path: str) -> str:
    """Boşluk içeren yolu tırnakla (cmd ve PowerShell'de tırnaksız yol doğrudan çalışır)."""
    return f'"{path}"' if " " in path else path


def _dist_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_environment(
    find_spec: Callable[[str], object | None] = importlib.util.find_spec,
    dist_version: Callable[[str], str | None] = _dist_version,
    version_info: tuple[int, ...] | None = None,
) -> EnvReport:
    """Paketleri İÇE AKTARMADAN denetler (yerel çökmeye yol açmaz)."""
    vi = tuple(version_info or sys.version_info[:3])
    rep = EnvReport(python=".".join(map(str, vi)), executable=sys.executable,
                    platform=f"{platform.system()} {platform.release()} ({platform.machine()})")
    if vi[:2] < MIN_PYTHON:
        rep.warnings.append(f"Python {vi[0]}.{vi[1]} desteklenmiyor; en az {MIN_PYTHON[0]}.{MIN_PYTHON[1]} gerekir "
                            "(önerilen 3.12).")
    elif vi[:2] not in TESTED_PYTHON:
        rep.warnings.append(f"Python {vi[0]}.{vi[1]} ile test edilmedi (test edilen: 3.11, 3.12, 3.13).")
    for mod, pip_name in REQUIRED:
        if find_spec(mod) is None:
            rep.missing.append(pip_name)
    for d in (*HEADLESS_OPENCV, *GUI_OPENCV, "numpy", "PyQt5", "PyQt5-Qt5", "openpyxl", "reportlab",
              "torch", "onnxruntime"):
        v = dist_version(d)
        if v:
            rep.versions[d] = v
    gui = [d for d in GUI_OPENCV if d in rep.versions]
    if gui:
        rep.warnings.append(
            f"{', '.join(gui)} kurulu: PyQt5 ile çakışabilir ve pencere açılmadan kapanmaya yol açabilir. "
            f'Düzeltme: {_q(sys.executable)} -m pip uninstall -y {" ".join(gui)} ; '
            f'{_q(sys.executable)} -m pip install --force-reinstall opencv-python-headless')
    diff = lock_differences(rep.versions, load_lock())
    if diff:
        rep.warnings.append("Paket sürümleri önerilenden farklı (" + "; ".join(diff) + "). Sorun olursa "
                            "BASLAT.bat --onar ile sanal ortamı yeniden kurun.")
    heads = [d for d in HEADLESS_OPENCV if d in rep.versions]
    if len(heads) + len(gui) > 1:
        rep.warnings.append("Birden fazla OpenCV paketi kurulu (" + ", ".join(gui + heads) + "); yalnızca "
                            "opencv-python-headless kalmalı.")
    return rep


# --- hata yakalama -------------------------------------------------------------------------------------------

_fault_file: IO[str] | None = None


CRASH_LOG = "cokme_kaydi.log"
PREVIOUS_CRASH_LOG = "cokme_kaydi_onceki.log"


def enable_fault_logging(logs_dir: Path) -> Path | None:
    """Yerel çökmelerin (erişim ihlali, DLL hatası) yığın izini görünür kıl.

    v0.16: iz HER ZAMAN ``logs/cokme_kaydi.log`` dosyasına yazılır (konsol olsa da), böylece kullanıcının
    konsol çıktısını kopyalaması gerekmez. Önceki çalıştırmanın dosyası boş değilse
    ``cokme_kaydi_onceki.log`` olarak saklanır (bkz. ``previous_crash``). Dosya açılamazsa konsola yazılır.
    Dönen değer: kullanılan dosyanın yolu, dosya açılamadıysa None.
    """
    global _fault_file
    path = Path(logs_dir) / CRASH_LOG
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            os.replace(path, path.with_name(PREVIOUS_CRASH_LOG))
        _fault_file = open(path, "w", encoding="utf-8")       # noqa: SIM115 – süreç boyunca açık kalmalı
        faulthandler.enable(file=_fault_file, all_threads=True)
        return path
    except OSError:
        pass
    stream = sys.stderr
    if stream is not None:
        try:
            stream.fileno()
            faulthandler.enable(file=stream, all_threads=True)
        except (AttributeError, OSError, ValueError):
            pass
    return None


def previous_crash(logs_dir: Path, max_chars: int = 4000) -> str | None:
    """Önceki çalıştırma yerel bir çökmeyle bittiyse yığın izinin metni (yoksa None)."""
    path = Path(logs_dir) / PREVIOUS_CRASH_LOG
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return text[-max_chars:] if text else None


def load_lock(path: Path | None = None) -> dict[str, str]:
    """``requirements-lock.txt`` içindeki ``paket==sürüm`` satırları (küçük harf paket adıyla)."""
    path = path or Path(__file__).resolve().parent.parent / "requirements-lock.txt"
    out: dict[str, str] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            out[name.strip().lower()] = ver.strip()
    return out


def lock_differences(versions: dict[str, str], lock: dict[str, str]) -> list[str]:
    """Kurulu sürümü kilit dosyasından farklı paketler: ``"paket kurulu X, önerilen Y"``."""
    low = {k.lower(): v for k, v in versions.items()}
    return [f"{name} kurulu {low[name]}, önerilen {want}" for name, want in sorted(lock.items())
            if name in low and low[name] != want]


def show_error_dialog(title: str, text: str, details: str = "") -> bool:
    """Bir QApplication varsa hata penceresi göster. Gösterildiyse True."""
    try:
        from PyQt5.QtWidgets import QApplication, QMessageBox
    except Exception:       # noqa: BLE001 – PyQt5 yoksa yalnızca konsol/günlük
        return False
    app = QApplication.instance()
    if app is None:
        return False
    box = QMessageBox(QMessageBox.Critical, title, text)
    if details:
        box.setDetailedText(details)
    box.exec_()
    return True


def install_exception_hooks(log_path: Path | None = None) -> None:
    """Yakalanmamış hataları günlüğe yaz ve pencerede göster (PyQt5'in sessizce kapanmasını önler)."""

    def _hook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        log.critical("Yakalanmamış hata:\n%s", details)
        where = f"\n\nAyrıntı günlükte: {log_path}" if log_path else ""
        show_error_dialog("Cable Vision Analyzer – hata", f"{exc_type.__name__}: {exc}{where}", details)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        details = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
        log.critical("İş parçacığında yakalanmamış hata (%s):\n%s",
                     getattr(args.thread, "name", "?"), details)

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


# --- onnxruntime koruması (v0.15.2) ----------------------------------------------------------------------------
# Windows'ta bazı onnxruntime sürümleri, PyQt5'in getirdiği eski MSVC çalışma zamanı DLL'i önce yüklendiğinde
# içe aktarılırken "access violation" ile tüm süreci düşürür (Python hatası değil, yakalanamaz). Bu yüzden:
#   1) onnxruntime kuruluysa önce ayrı bir süreçte denenir (çökme yalnız o süreci düşürür);
#   2) deneme başarılıysa PyQt5'ten ÖNCE ana süreçte içe aktarılır (doğru DLL önce yüklenir);
#   3) deneme çökerse onnxruntime bu oturumda engellenir, modeller OpenCV dnn ile çalışır.
# Elle kapatmak için: ortam değişkeni CVA_NO_ONNXRUNTIME=1.

NO_ORT_ENV = "CVA_NO_ONNXRUNTIME"
_ORT_BLOCK: str | None = None


def onnxruntime_blocked() -> str | None:
    """onnxruntime bu oturumda kullanılmamalıysa nedeni, değilse None."""
    if os.environ.get(NO_ORT_ENV, "").strip() not in ("", "0"):
        return f"{NO_ORT_ENV}=1 ile kapatıldı"
    return _ORT_BLOCK


def block_onnxruntime(reason: str | None) -> None:
    global _ORT_BLOCK
    _ORT_BLOCK = reason


def probe_onnxruntime(run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                      timeout: float = 60.0) -> tuple[bool, str]:
    """onnxruntime'ı ayrı süreçte içe aktar. (başarılı mı, açıklama)."""
    code = "import onnxruntime as o; o.get_available_providers(); print(o.__version__)"
    try:
        cmd = [sys.executable, "--ort-probe"] if getattr(sys, "frozen", False) else [sys.executable, "-c", code]
        r = run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"onnxruntime denemesi {timeout:.0f} sn içinde bitmedi"
    except OSError as exc:
        return False, f"onnxruntime denemesi başlatılamadı ({exc})"
    if r.returncode == 0:
        return True, f"onnxruntime {(r.stdout or '').strip()} ayrı süreçte sorunsuz yüklendi"
    rc = r.returncode & 0xFFFFFFFF if r.returncode < 0 else r.returncode
    tail = " ".join((r.stderr or "").strip().splitlines()[-2:])[:300]
    return False, f"onnxruntime yüklenirken süreç çöktü (çıkış kodu {rc:#x}). {tail}".strip()


def prepare_onnxruntime(installed: bool, run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                        importer: Callable[[], object] | None = None) -> tuple[str, str]:
    """PyQt5'ten önce çağrılır. Dönen durum: 'yok' | 'kapali' | 'hazir' | 'engellendi'."""
    if not installed:
        return "yok", "onnxruntime kurulu değil; modeller OpenCV dnn ile çalışır"
    reason = onnxruntime_blocked()
    if reason:
        return "kapali", f"onnxruntime kullanılmıyor ({reason}); modeller OpenCV dnn ile çalışır"
    ok, msg = probe_onnxruntime(run)
    if not ok:
        block_onnxruntime(msg)
        return "engellendi", (f"{msg} onnxruntime bu oturumda KAPALI; modeller OpenCV dnn ile (daha yavaş) "
                              "çalışır. Düzeltme: en güncel 'Microsoft Visual C++ Redistributable x64' kurun ve "
                              "onnxruntime'ı yeniden kurun.")
    try:
        (importer or (lambda: __import__("onnxruntime")))()
    except Exception as exc:          # noqa: BLE001 – ayrı süreçte geçti ama burada Python hatası
        block_onnxruntime(f"içe aktarma hatası: {exc}")
        return "engellendi", f"onnxruntime içe aktarılamadı ({exc}); modeller OpenCV dnn ile çalışır"
    return "hazir", msg + "; Qt'den önce yüklendi"
