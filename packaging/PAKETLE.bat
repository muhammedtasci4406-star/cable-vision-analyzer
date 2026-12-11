@echo off
rem v0.17 Windows paketleme: PyInstaller + (varsa) Inno Setup. Proje kokunde calistirin: packaging\PAKETLE.bat
setlocal
cd /d "%~dp0.."
if not exist .venv\Scripts\python.exe (
  echo .venv yok. Once BASLAT.bat ile kurulumu yapin.
  exit /b 1
)
.venv\Scripts\python.exe -m pip install "pyinstaller>=6.10" || exit /b 1
.venv\Scripts\python.exe -m PyInstaller packaging\cva.spec --noconfirm --distpath dist --workpath build || exit /b 1
dist\CableVisionAnalyzer\CableVisionAnalyzer.exe --check
set ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe
if exist "%ISCC%" (
  "%ISCC%" packaging\CableVisionAnalyzer.iss || exit /b 1
  echo Kurulum dosyasi: dist\kurulum
) else (
  echo Inno Setup 6 bulunamadi: dist\CableVisionAnalyzer klasoru tasinabilir surum olarak kullanilabilir.
)
endlocal
