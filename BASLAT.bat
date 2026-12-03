@echo off
rem Cable Vision Analyzer - Windows baslatici (v0.15.2)
rem Ilk calistirmada .venv sanal ortamini kurar ve paketleri yukler, sonra programi acar.
rem Ornek: BASLAT.bat --fake-camera     (kamerasiz deneme)
rem        BASLAT.bat --check           (yalnizca ortam denetimi)
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto calistir
echo [kurulum] Sanal ortam olusturuluyor (.venv)...
py -3.12 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo [kurulum] Python bulunamadi. python.org adresinden Python 3.12 kurun.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo [kurulum] Paket kurulumu basarisiz. Yukaridaki hata satirlarini gonderin.
  rmdir /s /q .venv
  pause
  exit /b 1
)
:calistir
".venv\Scripts\python.exe" main.py %*
if errorlevel 1 (
  echo.
  echo Program hata ile kapandi. Yukaridaki satirlari ve logs\cable_vision.log dosyasini gonderin.
  pause
)
