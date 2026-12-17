<div align="center">

# Cable Vision Analyzer

**USB / dizüstü kamerasıyla kablo ölçümü, sargı analizi, kablo kataloğu ve hat hesabı yapan masaüstü mühendislik yazılımı**

[![Testler](https://github.com/muhammedtasci4406-star/cable-vision-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/muhammedtasci4406-star/cable-vision-analyzer/actions/workflows/tests.yml)
![Sürüm](https://img.shields.io/badge/s%C3%BCr%C3%BCm-0.32.0-0f766e)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-0078d4?logo=windows&logoColor=white)
![Arayüz](https://img.shields.io/badge/aray%C3%BCz-PyQt5-41cd52?logo=qt&logoColor=white)
[![Lisans](https://img.shields.io/badge/lisans-AGPL--3.0-blue)](LICENSE)

[Özellikler](#özellikler) · [Kurulum](#kurulum) · [Kullanım](#kullanım) · [Mimari](#mimari) · [Testler](#testler) · [Doğruluk ve sınırlar](#doğruluk-ve-sınırlar) · [English](#english)

<img src="docs/images/olcum.png" alt="Ölçüm sayfası: solda ayarlar, ortada canlı görüntü, sağda tahmini kablo ve katalog sonuçları" width="900">

</div>

---

## Genel bakış

Cable Vision Analyzer (CVA), kameraya gösterilen kablonun fiziksel ve geometrik özelliklerini
**klasik bilgisayarlı görü** algoritmalarıyla ölçer, sonucu **kaynaklı kablo kataloğu** ile karşılaştırır ve
ölçülen kabloyu **IEC 60364-5-52** tabanlı hat hesabına aktarır. Yapay zekâ yalnızca yardımcıdır
(aday konum önerir, sargı türünü sınıflandırır); **ölçüm değerini hiçbir zaman yapay zekâ üretmez.**

Temel mühendislik ilkeleri:

- **Kalibrasyon yoksa milimetre yok.** Ölçek alınmadan çap yalnızca piksel olarak gösterilir.
- **Ölçülemeyen değer `NULL` + durum kodudur, asla 0 değildir.**
- **Tahmin, ölçüm gibi sunulmaz.** Tahmini değerler `TAHMİNİ`, sınırdaki kararlar `BELİRSİZ` / `SINIRDA` etiketlidir.
- **Katalogdaki her boyutun kaynağı vardır.** Kaynağı olmayan değer `VERİ YOK` olarak gösterilir.

## Özellikler

| Alan | Neler yapar |
|---|---|
| 📷 **Canlı ölçüm** | Yan görünüşte dış çap (alt piksel kenar, çoklu yöntem oylaması, kareler arası takip), uç kesitte iç çap ve damar sayısı, iki yönlü ölçüm, V-blok düzeltmesi |
| 🎯 **Kalibrasyon** | Satranç tahtasıyla mercek düzeltmesi, en az 3 pimle `D = a·Dpx + b` regresyonu, belirsizlik bütçesi, kamera ayarı değişince ölçümü durduran kalibrasyon kaydı |
| 🌀 **Sargı analizi** | Spiral / paralel / çapraz / örgülü / bükümlü çift / konsantrik / folyo sınıflandırması; sargı açısı, adımı ve aralığı |
| 🔬 **Kesit analizi** | Ovalite, HD 308 damar renk kodu (3G/3X…), 6 noktalı yalıtım kalınlığı (IEC 60811), iletken sınıfı |
| 🔤 **Kılıf baskısı (OCR)** | Silindirik yüzeyi şerit açma + RapidOCR ile kılıf yazısını okuma (isteğe bağlı) |
| 📚 **Kablo kataloğu** | SQLite, 1 895 kaynaklı kayıt (üretici föyleri), ölçülen çaptan canlı **tahmini kablo**, ekle/düzenle/sil, Excel/JSON içe-dışa aktarma |
| ⚡ **Hat hesabı** | Akım taşıma (IEC 60364-5-52, k1·k4), gerilim düşümü, kısa devre (adiyabatik, I²t), Zs / TT / RCD, PE ve harmonikli nötr, ekonomik kesit, rakor (EN 62444), bükülme yarıçapı, boru/kanal doluluğu, IEC 60364-6 kabul kayıtları |
| 🏭 **Üretim ve kalite** | GEÇ/KAL kararı (belirsizlik dahil), SPC grafikleri, Gage R&R doğrulama sihirbazı, rol tabanlı kullanıcılar ve değiştirilemez denetim izi |
| 📄 **Raporlama** | PDF rapor (ReportLab, DejaVu Sans, Türkçe/İngilizce), toplu analiz + Excel, ölçüm geçmişi grafikleri |
| 🤖 **Yapay zekâ (yardımcı)** | YOLO11 segmentasyon + sargı sınıflandırıcı (ONNX, torch gerektirmez), anomali ısı haritası, uygulama içinden yeniden eğitim ve aktif öğrenme |
| 🧪 **Simülasyon** | Sanal kamera + sanal kablo ile uçtan uca analiz; sonuç bilinen gerçek değerle karşılaştırılır |

<details>
<summary><b>Ekran görüntüleri</b></summary>

| Katalog | Hat hesabı | Analiz |
|---|---|---|
| <img src="docs/images/katalog.png" width="300" alt="Katalog sayfası"> | <img src="docs/images/hat_hesabi.png" width="300" alt="Hat hesabı sayfası"> | <img src="docs/images/analiz.png" width="300" alt="Analiz sayfası"> |

</details>

## Kurulum

**Gereksinimler:** Windows 10/11, Python 3.11 veya 3.12 (64 bit), USB veya dahili kamera.

### En kolay yol

Proje klasöründeki **`BASLAT.bat`** dosyasına çift tıklayın. İlk açılışta `.venv` sanal ortamı kurulur ve
paketler `requirements-lock.txt` içindeki **sabit sürümlerle** yüklenir.

```bat
BASLAT.bat                 :: normal açılış
BASLAT.bat --fake-camera   :: kamerasız deneme
BASLAT.bat --check         :: yalnızca ortam denetimi
BASLAT.bat --onar          :: sanal ortamı silip baştan kurar
```

### Elle kurulum

```bat
git clone https://github.com/muhammedtasci4406-star/cable-vision-analyzer.git
cd cable-vision-analyzer
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -c requirements-lock.txt
```

İsteğe bağlı paketler:

```bat
:: Kılıf baskısı okuma (OCR)
pip install -r requirements-ocr.txt -c requirements-lock.txt
pip install --no-deps rapidocr-onnxruntime==1.2.3

:: Modelleri yeniden eğitmek için (uygulamanın çalışması için gerekmez)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
```

> [!IMPORTANT]
> `opencv-python` (GUI'li) paketi PyQt5 ile çakışır. Yalnızca **`opencv-python-headless`** kullanın.
> `requirements-lock.txt` bir *constraints* dosyasıdır; `-r` ile değil `-c` ile verilir.

### Windows kurulum paketi

```bat
packaging\PAKETLE.bat      :: PyInstaller (onedir) + Inno Setup kurulum dosyası
```

## Kullanım

```bat
python main.py                   :: gerçek kamera
python main.py --fake-camera     :: kamerasız deneme (0: yan görünüş, 1: uç kesit, 2: yüzük,
                                 ::   3: örgülü kablo, 4: dört damarlı uç kesit, 5: kılıf baskısı)
python main.py --sim-camera      :: simülasyon kamerası (sanal kablo)
python main.py --check           :: Python ve paket denetimi
```

Tipik iş akışı arayüzün üstündeki adım göstergesini izler:
**1 Kamera → 2 Ölçek (kalibrasyon) → 3 Ölçüm (F5) → 4 Kayıt / Rapor (Ctrl+M).**

Komut satırı araçları:

| Komut | Amaç |
|---|---|
| `python -m tools.calibrate` | Kalibrasyon (mercek + pim regresyonu) |
| `python -m tools.batch_analyze <klasör> -o sonuc.xlsx` | Kamerasız toplu analiz |
| `python -m tools.evaluate_validation <klasör>` | Referans ölçümlerle doğrulama raporu |
| `python -m tools.catalog_io` | Katalog JSON içe/dışa aktarma |
| `python -m tools.simulate` | Uçtan uca simülasyon |
| `python -m tools.camera_probe` | Kamera yeteneklerini raporla |

## Mimari

```
camera/            Kamera erişimi (yalnızca CameraWorker iş parçacığı), sahte kamera
calibration/       Mercek düzeltmesi, pim regresyonu, kalibrasyon kayıtları
image_processing/  Kenar tabanlı çap ölçümü, kablo bulucu, yuvarlak nesne dedektörü
measurement/       MeasuredValue, katalog karşılaştırma, üretim kararı, SPC
uncertainty/       Belirsizlik bütçesi
diameter/ winding/ cross_section/ surface/ ocr/   Analiz modülleri
ai/                ONNX çalışma zamanı, yerleşik sentetik modeller (ai/builtin)
catalog/           SQLite kablo kataloğu + kaynaklı tohum verisi (catalog/data/kaynakli)
line_sizing/       Hat hesabı (IEC tabloları, Zs, PE, ekonomik kesit)
installation/      Rakor, bükülme yarıçapı, doluluk kuralları
database/ workspace/  Ölçüm geçmişi (SQLAlchemy + Alembic), proje/numune/oturum, denetim izi
reports/           PDF rapor (DejaVu Sans gömülü)
interface/         PyQt5 arayüzü (tam sayfa sekmeler, açık/koyu tema, TR/EN)
validation/        Gage R&R, doğrulama şablonları
tools/ training/ dataset_tools/ simulation/   Komut satırı araçları, eğitim, veri seti, simülasyon
tests/             unit / integration / hardware
```

Ayrıntılı teknik belgeler [`docs/`](docs) klasöründedir; başlangıç için
[`docs/FAZ0_KAPANIS_RAPORU.md`](docs/FAZ0_KAPANIS_RAPORU.md) ve [`docs/TEST_PLANI.md`](docs/TEST_PLANI.md).
Sürüm notları: [`CHANGELOG.md`](CHANGELOG.md).

## Testler

```bat
pip install -r requirements-dev.txt -c requirements-lock.txt
pytest                                   :: birim + entegrasyon (kamera gerekmez)
pytest tests\hardware --run-hardware -s  :: gerçek kamera ile donanım testleri
```

Testler her gönderimde GitHub Actions üzerinde Python 3.11 ve 3.12 ile ekransız (offscreen Qt) çalışır.

## Doğruluk ve sınırlar

> [!WARNING]
> Bu yazılım **henüz referans cihazlarla doğrulanmamıştır.** Hedef ±0,1 mm veya ±%1 doğruluktur, ancak
> gerçek doğruluk ancak mikrometre/kumpas ile yapılacak doğrulama kampanyası (Gage R&R) sonrasında bilinecektir.

- Algoritmalar ve yerleşik modeller **yalnızca sentetik görüntülerle** test edilmiştir.
- Tasarım aralığı 2–30 mm dış çaptır; sabit tezgâh, V-blok ve arka ışık varsayılır.
- Dış çap tek başına kablo tipini kanıtlamaz; tahmini kablo damar sayısı, renk ve baskı ile doğrulanmalıdır.
- Hat hesabı sonuçları ön boyutlandırma içindir; projelendirmede yetkili mühendis onayı gerekir.

## Lisans

Bu proje [GNU Affero General Public License v3.0](LICENSE) ile lisanslanmıştır.
Üçüncü taraf bileşenlerin lisansları için [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) dosyasına bakın
(PyQt5: GPL-3.0, Ultralytics YOLO ile eğitilmiş modeller: AGPL-3.0, DejaVu yazı tipi).

---

## English

**Cable Vision Analyzer** is a desktop engineering tool (Python, OpenCV, PyQt5) that uses an ordinary USB or
laptop camera to measure cable outer diameter, inner diameter and conductor count from an end cross-section,
and winding geometry (type, angle, pitch, gap). Measurements are compared with a **sourced SQLite cable
catalogue** (1,895 records from manufacturer datasheets) and can be transferred to an **IEC 60364-5-52 based
line sizing** module (current capacity, voltage drop, short circuit, Zs, PE, cable glands, bending radius,
conduit fill).

Design principles: no millimetres without calibration; unmeasurable values are `NULL` with a status code,
never 0; estimates are never shown as measurements; AI only proposes candidates and classifies winding type,
it never produces a measured value.

```bash
pip install -r requirements.txt -c requirements-lock.txt
python main.py --fake-camera      # try without a camera
pytest                            # run the test suite (headless)
```

The UI is Turkish by default; English can be selected under **Görünüm → Dil / Language**, and PDF reports
can be generated in English. **Accuracy has not yet been verified against reference instruments**; all
algorithms and bundled models have been tested on synthetic images only.

Licensed under the [AGPL-3.0](LICENSE).
