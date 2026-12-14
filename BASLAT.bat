@echo off
rem Cable Vision Analyzer - Windows baslatici (v0.18)
rem Ilk calistirmada .venv sanal ortamini kurar, paketleri SABIT surumlerle (requirements-lock.txt) yukler,
rem sonra programi acar. Sistemdeki baska Python paketleri (ornegin opencv-python) bu ortami etkilemez.
rem Ornekler:
rem   BASLAT.bat                  normal acilis
rem   BASLAT.bat --fake-camera    kamerasiz deneme
rem   BASLAT.bat --check          yalnizca ortam denetimi
rem   BASLAT.bat --onar           sanal ortami silip bastan kurar (paket sorunlarinda)
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
set "ARGS=%*"
if /i "%~1"=="--onar" (
  echo [kurulum] --onar: sanal ortam siliniyor...
  if exist ".venv" rmdir /s /q .venv
  set "ARGS="
)
if not exist ".venv\Scripts\python.exe" goto olustur
rem Kilit dosyasi degistiyse (yeni surum) paketler yeniden kurulur
fc /b requirements-lock.txt ".venv\kilit.txt" >nul 2>&1
if errorlevel 1 goto kur
goto calistir

:olustur
echo [kurulum] Sanal ortam olusturuluyor (.venv)...
py -3.12 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" py -3.13 -m venv .venv 2>nul
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo [kurulum] Python bulunamadi. python.org adresinden Python 3.12 kurun
  echo           ve kurulumda "Add python.exe to PATH" kutusunu isaretleyin.
  pause
  exit /b 1
)

:kur
echo [kurulum] Paketler kuruluyor (sabit surumler). Bu islem birkac dakika surebilir...
echo [kurulum] Ayrinti: logs\kurulum.log
".venv\Scripts\python.exe" -m pip install --upgrade pip > logs\kurulum.log 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt -c requirements-lock.txt >> logs\kurulum.log 2>&1
if errorlevel 1 (
  type logs\kurulum.log
  echo.
  echo [kurulum] Paket kurulumu basarisiz. logs\kurulum.log dosyasini gonderin.
  rmdir /s /q .venv
  pause
  exit /b 1
)
echo [kurulum] Kilif baskisi okuma (OCR) paketleri kuruluyor...
".venv\Scripts\python.exe" -m pip install -r requirements-ocr.txt -c requirements-lock.txt >> logs\kurulum.log 2>&1
".venv\Scripts\python.exe" -m pip install --no-deps rapidocr-onnxruntime==1.2.3 >> logs\kurulum.log 2>&1
if errorlevel 1 echo [kurulum] UYARI: OCR kurulamadi; program OCR olmadan calisir. Ayrinti: logs\kurulum.log
copy /y requirements-lock.txt ".venv\kilit.txt" >nul
echo [kurulum] Tamam.

:calistir
".venv\Scripts\python.exe" main.py %ARGS%
if errorlevel 1 (
  echo.
  echo Program hata ile kapandi.
  if exist logs\cokme_kaydi.log for %%A in (logs\cokme_kaydi.log) do if %%~zA gtr 0 (
    echo ---- Yerel cokme kaydi ^(logs\cokme_kaydi.log^) ----
    type logs\cokme_kaydi.log
  )
  echo Yukaridaki satirlari, logs\cable_vision.log ve logs\cokme_kaydi.log dosyalarini gonderin.
  echo Paket sorunu ise BASLAT.bat --onar ile yeniden kurmayi deneyin.
  pause
)
endlocal
