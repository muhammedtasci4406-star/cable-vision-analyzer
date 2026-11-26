# Faz 0 Kapanış Raporu ve Faz 1 Teslimatı

**Proje:** Cable Vision Analyzer
**Tarih:** 26.11.2026
**Dayanak:** Teknik karar ve uygulama şartnamesi v1.0 (26.11.2026), `PROJE_GEREKSINIMLERI.md`, `rapor/TEKNIK_MIMARI_RAPORU_v1.md`
**Kapsam:** Şartname Bölüm 15'teki yedi madde. Kalibrasyon ve ölçüm fazlarına **başlanmadı**.

---

## 1. Teknik kararların analizi

Şartname v1.0, ilk teknik rapordaki önerilerin tamamını kabul ediyor ve
açık soruların çoğuna varsayılan bir mühendislik kararı veriyor. Aşağıdaki
tablo, her kararın yazılıma nasıl yansıdığını gösterir.

| Karar | Yazılıma yansıması | Durum |
|---|---|---|
| Normal USB kamera, model sabit kodlanmaz (SORU-1) | `CameraManager` kamera bağımsız; tüm özellikler bağlantıda okunur, desteklenmeyen ayar hata değil bilgi olarak raporlanır | Faz 1'de uygulandı |
| Windows'ta DSHOW + MSMF (SORU-1) | `config.default_backends()`; tarama her iki arka ucu dener | Uygulandı, donanımda doğrulanacak |
| 2–30 mm başlangıç aralığı, ayardan değişebilir (SORU-2) | `MeasurementRangeConfig` | Tanımlandı (Faz 4'te kullanılacak) |
| ±0,1 mm / ±%1 yalnızca hedef (SORU-3) | Hiçbir yerde başarı olarak raporlanmaz; Faz 10'da ölçülecek | Not edildi |
| Sabit tezgâh, hareketsiz kablo (SORU-4) | Tek kare yakalama; canlı görüntü yalnızca önizleme | Uygulandı |
| Dış çap için 6 istatistik (SORU-5) | Faz 4 veri modeli | Faz 4 |
| İç çap yalnızca kesit görüntüsünden, yoksa NULL + NOT_VISIBLE (SORU-6) | `MeasuredValue` değersiz durumda `None` zorunlu, 0 yazılamaz | Tipler Faz 1'de hazır |
| Sargı sınıf sözlüğü, paralel iki alt tür (SORU-9) | `WindingClass`: `PARALLEL_AXIAL` ve `PARALLEL_RING` ayrı | Tip hazır |
| Kural skoru ≠ olasılık (Bölüm 7) | `ClassificationResult.score_type` zorunlu; doğrulanmamış yöntem `OK` etiket veremez | Tip hazır, test edildi |
| Kalibrasyonsuz mm üretilmez (Bölüm 4) | `MeasuredValue`: `mm` birimi kalibrasyon kimliği olmadan oluşturulamaz | Test edildi |
| Görüntü gösterimi Qt üzerinden (SORU-12) | `opencv-python-headless`, `cv2.imshow` yok, `bgr_to_qimage` | Uygulandı |
| Kamera nesnesine yalnızca CameraWorker erişir (Bölüm 8) | `CameraController` → sinyal → `CameraWorker` (QThread); tarama dahil tüm erişim işçide | Uygulandı, test edildi |
| PyTorch/Ultralytics ayrı dosyada (SORU-12) | `requirements-ml.txt`, şu an boş (yorum satırı) | Uygulandı |
| Git ile sürüm kontrolü (SORU-16) | Yerel git deposu başlatıldı, Faz 1 ayrı commit | Uygulandı |

## 2. Çelişkili veya eksik gereksinimler

Önem: **Y** = ölçüm doğruluğunu veya mimariyi etkiler, **O** = tasarımı etkiler, **D** = küçük.

| No | Önem | Konu | Açıklama | Önerim / Kararım |
|---|---|---|---|---|
| E-01 | **Y** | V-blok ile arka aydınlatma | Kablo tek bir V-blokta yatarken arkadan aydınlatılırsa V-blok silüetin alt kenarını örter; dış çap ölçülecek iki kenardan biri kaybolur. | Kablo **iki V-destek arasında** tutulur, ölçüm bölgesi desteklerin arasındaki serbest açıklıktır. Destek aralığı kablonun sarkmayacağı kadar kısa olmalı (yaklaşık 40–60 mm). Faz 2 öncesi düzenek kararı. |
| E-02 | **Y** | PNG ≠ kayıpsız ölçüm verisi | USB 2.0 kameralar 1920×1080'i çoğunlukla yalnızca **MJPG** (sıkıştırılmış) olarak verir; YUY2'de ise genelde 5 FPS civarına düşer. PNG'ye kaydetmek, kameranın JPEG sıkıştırmasını geri almaz; kenar profilleri bozulabilir. | Görüntü formatı (FOURCC) her yakalamada kaydediliyor. Faz 2'de MJPG ile YUY2 arasındaki kenar keskinliği karşılaştırılacak; ölçüm modunda mümkünse sıkıştırmasız format seçilecek (FPS düşüklüğü sabit düzende sorun değil). |
| E-03 | **Y** | Pim regresyonu ve V-yuva geometrisi | V-yuvada kablo ekseninin yüksekliği çapa bağlıdır: h = R / sin(θ/2). Bu yüzden büyütme oranı çapla değişir ve D_mm = a·D_px + b ilişkisi tam doğrusal olmaz. | Pimler **aynı V-yuvada** ölçülürse bu etki regresyona girer. Faz 2'de artıklar (residual) kontrol edilecek; sistematik eğrilik görülürse ikinci derece model veya fiziksel model (eksen yüksekliği düzeltmesi) önerilecek. |
| E-04 | **Y** | Ayrı kalibrasyon kimlikleri | Bölüm 6 iç çap için "kesit düzleminde ayrı kalibrasyon" istiyor, ama Bölüm 9'daki `AnalysisResult` tek bir `calibration_id` taşıyor. | `MeasuredValue`'ya isteğe bağlı `calibration_id` eklendi; dış çap ve iç çap kendi kalibrasyonlarını taşır. `AnalysisResult.calibration_id` ana (dış çap) kalibrasyondur. |
| E-05 | O | Kamera adı ve yetenek listesi | Şartname kamera adını, desteklenen çözünürlükleri ve formatları istiyor. OpenCV bunları vermez: ad yok, çözünürlükler yalnızca deneme ile bulunabilir. | Çözünürlükler deneme ile tespit ediliyor ("Çözünürlükleri Tespit Et"). Kamera adı için Windows DirectShow listesi gerekir; bunun için küçük bir ek paket (ör. `cv2-enumerate-cameras`) önerilir. **Onayınız olmadan eklenmedi** (kural 9). |
| E-06 | **Y** | Kamera indeksi kalıcı değil | Aynı kamera DSHOW ve MSMF'de farklı indeks alabilir; USB yuvası değişince indeks değişir. Kalibrasyonun hangi kameraya ait olduğu indeksle izlenemez. | Faz 1'de `camera_id = "ARKA_UÇ:indeks"` ve arayüzde "Geçici" etiketli. Faz 2'deki kalibrasyon parmak izi için E-05'teki ad/cihaz yolu gerekli. |
| E-07 | **Y** | Otomatik odak kapatılamazsa | Ucuz web kameralarında otomatik odak/pozlama yazılımdan kapatılamayabilir; o zaman kalibrasyon her an geçersizleşebilir. | `set_property` değeri geri okuyarak gerçekten uygulandığını doğrular; uygulanamazsa Türkçe bildirir. Faz 2'de: odak kilitlenemiyorsa mm sonuçları en fazla `LOW_CONFIDENCE`, odak değeri değiştiyse `CALIBRATION_MISMATCH`. |
| E-08 | O | İki aydınlatma modu ve kalibrasyon parmak izi | Dış çap (arka ışık) ve sargı (ön ışık) görüntüleri farklı pozlama ister; Bölüm 4C'ye göre pozlama değişince kalibrasyon yeniden kontrol edilmeli. | Kalibrasyon profili **mod başına** tutulur (dış çap / sargı / kesit). Geometrik ölçek pozlamadan bağımsızdır, ama kenar konumu (b sabiti) pozlamaya bağlıdır; bu yüzden mod ayrımı gerekli. |
| E-09 | O | Referans protokolü 0°/90° | Referans cihazla 0° ve 90° yönlerinde ölçüm alınıyor, ama kamera tek yönden bakıyor. | Faz 4'te aynı numune V-destekte 90° döndürülerek ikinci görüntü alınır; numune başına çoklu yakalama (açı etiketiyle) veri modeline eklenecek. |
| E-10 | O | Sargı açısında kullanılacak D | tan α = πD/P formülündeki D, kılıf dış çapı değil **tel merkezlerinin oluşturduğu helisin çapıdır** (≈ D_dış − d_tel). | Faz 6'da D_helis kullanılacak; d_tel bilinmiyorsa D_dış ile hesaplanır ve göreli hata ≈ d_tel/D uyarısı eklenir. |
| E-11 | O | p = P/n yalnızca tek yönlü sarımda | Çapraz sarım ve örgüde iki tel ailesi vardır; her ailenin kendi açısı ve periyodu olur. | Faz 6'da her yön ailesi için ayrı (α, p) çıkarılır; P yalnızca n biliniyorsa raporlanır. |
| E-12 | O | Halka ile sık sarım arasındaki sınır | α≈90° halka yapısı ile sık sarılmış helis (α≈85–89°) görüntüden ayırt edilmesi zor; sınıf sınırı tanımlı değil. | Kullanıcıdan eşik tanımı istenecek (Bölüm 14 listesinde). Tanım gelene kadar bu bölge `UNKNOWN`/`LOW_CONFIDENCE`. |
| E-13 | O | Ölçüm aralığı ile görüş alanı | 30 mm kablo için ≈45 mm görüş alanı gerekir; 1920 px'te ≈23 µm/px, 0,1 mm ≈ 4 px. 2 mm kabloda aynı ayarla çap ≈85 px; ±0,1 mm hedefi o çapta %5'e denk geliyor ve 0,1 mm ≈ 4 px yine geçerli. Asıl sınırlayıcı kenar keskinliği ve derinlik (E-03). | Tek düzenekle 2–30 mm mümkün görünüyor; doğrulama Faz 2/4'te pimlerle. Hedef ±0,1 mm henüz kanıtlanmış değildir. |
| E-14 | O | Veritabanının fazı | Şartname SQLite'ı Faz 9'a koyuyor; kalibrasyon profilleri ise Faz 2'de saklanmalı. | Faz 2'de profiller sürümlü JSON dosyası olarak saklanır; Faz 9'da veritabanına taşınır (geçiş betiği ile). |
| E-15 | D | PyQt5 veya PySide6 | Şartname ikisini de kabul ediyor. | **PyQt5** seçildi (teknik altyapı listesinde o var). Qt içe aktarımları yalnızca `interface/` ve `camera_worker.py`'de. Not: PyQt5 GPL/ticari lisanslıdır; yazılım ticari dağıtılacaksa PySide6 (LGPL) daha uygun olabilir. Lisans sorusu sizde. |
| E-16 | D | pandas | Paket listesinde var ama kullanılacağı bir işlev tanımlı değil. | Eklenmedi (kural 9). Faz 10 doğrulama tabloları için gerekirse eklenecek. |
| E-17 | D | Python sürümü | Hedef 3.12; bu geliştirme ortamında 3.13 vardı. | Kod 3.10+ söz dizimiyle yazıldı; 3.12'de çalıştırma testleri sizin bilgisayarınızda yapılacak (Bölüm 5). |
| E-18 | D | Hareketli kablo / gerçek zamanlı analiz | Proje konusu "gerçek zamanlı analiz" diyor, şartname v1 sabit düzen diyor. | v1: canlı önizleme + yakalanan kare üzerinde analiz. Gerçek zamanlı ölçüm v2 kapsamı. |

## 3. Yazılım mimarisi (kesinleşen)

### 3.1 Katmanlar

```
interface/      PyQt5 pencereleri — yalnızca controller'ları çağırır, algoritma yok
camera/camera_worker.py   QThread işçisi + GUI tarafı CameraController (Qt bağımlı)
pipeline/       analiz zinciri (Faz 3+), QThreadPool işçisi
------------------------- Qt sınırı -------------------------
core/           tipler, durum kodları, hatalar, görüntü G/Ç (Qt'siz)
camera/camera_manager.py  OpenCV VideoCapture sarmalayıcı (Qt'siz)
calibration/ image_processing/ diameter/ winding/ measurement/   (Qt'siz, Faz 2+)
database/ reports/        altyapı (Faz 9)
```

Çekirdek ve algoritma modülleri Qt'yi içe aktarmaz; böylece kamerasız ve
arayüzsüz, sentetik görüntülerle test edilebilirler.

### 3.2 Kamera iş parçacığı modeli (Faz 1)

```
GUI iş parçacığı                         CameraWorkerThread
───────────────                          ─────────────────
MainWindow                               CameraWorker
   │ controller.open_camera()   ──sinyal(kuyruklu)──►  open_camera()
   │                                                   CameraManager.open()
   │ ◄──opened(info, props)───────────────────────────  QTimer → _grab() → read()
   │ ◄──frame_ready(kare) [geri basınçlı, ≤30 FPS]────
   │   çizer → ack_preview() ──(threading.Event)──►
   │ controller.capture()       ──sinyal──►  en son tam çözünürlüklü karenin kopyası
   │ ◄──capture_ready(kare, üstveri)──────────────────
   │ ◄──disconnected("Kamera bağlantısı kesildi…")──── ardışık hata ≥ 15 veya 3 s kare yok
```

* **Döngü yerine QTimer:** işçi her kare arasında GUI'den gelen komutları işleyebilir (kapat, yakala, ayar).
* **Geri basınç:** GUI kareyi çizmeden yeni kare gönderilmez; kuyruk birikmez, gecikme büyümez.
* **Kopma tespiti:** ardışık okuma hatası eşiği (15) veya zaman aşımı (3 s), hangisi önce gelirse. Kamera güvenle bırakılır, arayüzde kırmızı uyarı çıkar, kamera yeniden açılabilir.
* **Kapanış:** pencere kapanınca kamera işçi iş parçacığında bırakılır, iş parçacığı en fazla 5 s beklenir. Sürücü `read()` içinde asılı kalırsa (bazı DSHOW sürücülerinde görülür) uygulama donmaz, günlüğe hata yazılır.

### 3.3 Şartname Bölüm 8 klasör yapısından sapmalar

| Ek / değişiklik | Gerekçe |
|---|---|
| `camera/fake_capture.py` | Donanımsız test ve `python main.py --fake-camera` ile arayüz denemesi. Sentetik görüntü ölçüm amaçlı değildir. |
| `core/image_io.py` | `cv2.imwrite` Windows'ta Türkçe karakterli yollarda (ör. `Masaüstü`) sessizce başarısız olur; Unicode güvenli PNG yazma + geri okuyarak doğrulama + JSON üstveri. |
| `tools/camera_probe.py` | GUI'siz kamera teşhis raporu (JSON). SORU-1 kamera bilgilerini belgelemek için. |
| `docs/` | Faz raporları ve test planı. |
| `pytest.ini`, `requirements-dev.txt`, `.gitignore` | Test yapılandırması; test paketleri çalışma bağımlılıklarından ayrı. |

Diğer klasörler şartnamedeki gibi oluşturuldu ve şimdilik boş (`__init__.py`).
Sonraki fazların modülleri **onayınız olmadan yazılmadı**.

## 4. Python paketleri

| Paket | Dosya | Ne zaman | Neden |
|---|---|---|---|
| opencv-python-headless | requirements.txt | Faz 1 | Kamera, görüntü işleme; headless = Qt eklenti çakışması yok |
| numpy | requirements.txt | Faz 1 | Görüntü dizileri |
| PyQt5 | requirements.txt | Faz 1 | Arayüz, QThread |
| pytest, pytest-qt | requirements-dev.txt | Faz 1 | Birim ve Qt entegrasyon testleri |
| scipy | eklenecek | Faz 2–4 | En küçük kareler, alt-piksel tepe uydurma, istatistik |
| scikit-image | eklenecek | Faz 3–6 | Segmentasyon, LBP/GLCM, yapı tensörü yardımcıları |
| matplotlib | eklenecek | Faz 8–9 | Profil/histogram grafikleri, rapor şekilleri |
| reportlab | eklenecek | Faz 9 | PDF, gömülü DejaVu Sans |
| scikit-learn | requirements-ml.txt | Faz 7 (gerekirse) | SVM / Random Forest |
| torch, torchvision | requirements-ml.txt | Faz 7 (veri yeterliyse) | CNN transfer öğrenme |
| cv2-enumerate-cameras | **onay bekliyor** | Faz 2 öncesi | Windows'ta kamera adı ve kalıcı cihaz yolu (E-05, E-06) |

Bu ortamda test edilen sürümler: Python 3.13.18, opencv-python-headless 5.1.0, numpy 2.5.3, PyQt5 5.15.11, pytest 9.1.1, pytest-qt 4.5.0.

## 5. Faz 1 teslimatı: kamera prototipi

### 5.1 Özellikler

| İstenen | Uygulama |
|---|---|
| Kamera listesi | "Kameraları Tara": DSHOW ve MSMF'de 0–4 indeksleri denenir; her kamera için varsayılan kare boyutu gösterilir |
| Açma / kapatma | Çözünürlük seçimi (1920×1080 tercih edilen, 1280×720, 640×480, kamera varsayılanı); istenen uygulanamazsa gerçek boyutla uyarı |
| Canlı görüntü | QThread'de okuma, ≤30 FPS önizleme, ölçülen okuma hızı durum çubuğunda |
| Görüntü yakalama | En son tam çözünürlüklü karenin kopyası + zaman damgası, kare yaşı, kamera ayarları |
| PNG kayıt | Kayıpsız, Unicode yol güvenli, geri okuyarak doğrulanır; yanında aynı adlı `.json` üstveri; "kalibrasyon uygulanmamıştır" notu |
| Kamera özellikleri | 16 özellik (çözünürlük, FPS, FOURCC, otomatik odak, odak, otomatik pozlama, pozlama, kazanç, …) her biri için durum: *Okundu / Desteklenmiyor / Doğrulanamadı (0 döndü)*; desteklenen çözünürlükleri deneme ile tespit |
| Bağlantı kopması | Ardışık hata veya zaman aşımıyla tespit, kamera güvenle bırakılır, Türkçe kırmızı uyarı, yeniden açılabilir |

Ayar **yazma** (`set_property`, geri okuyarak doğrulama) çekirdekte hazır ve test edildi, ama arayüze konmadı: odak/pozlama kilitleme Faz 2 kalibrasyonunun parçası.

### 5.2 Test sonuçları (bu ortamda, sahte kamera ile)

```
pytest  →  82 passed, 5 skipped (donanım testleri; kamera yok)   ~2–3 s
Art arda 5 çalıştırmada 5/5 aynı sonuç (Qt iş parçacığı testlerinde kararsızlık görülmedi).
```

| Dosya | Test | Kapsam |
|---|---|---|
| tests/unit/test_status_and_types.py | 21 | Durum kodları, None≠0 kuralı, kalibrasyonsuz mm yasağı, U = k·u, sınıflandırma skor türü |
| tests/unit/test_image_io.py | 11 | Kayıpsız PNG (8/16 bit, gri, BGRA), Türkçe karakterli yol, geçici dosya kalmaması, hatalı girdi |
| tests/unit/test_camera_manager.py | 27 | Tarama, açma/kapama, çözünürlük uyuşmazlığı, boş ilk kareler, kopma (sayaç + zaman aşımı + sürücü istisnası), yeniden açma, özellik destek sınıflandırması, ayar doğrulama, çözünürlük tespiti |
| tests/integration/test_camera_worker.py | 12 | Gerçek QThread: kamera çağrılarının hiçbirinin GUI iş parçacığında çalışmadığı, kare akışı, yakalama, kopma sinyali, geri basınç, güvenli kapanış |
| tests/integration/test_main_window.py | 10 | Uçtan uca: tara → aç → canlı görüntü → yakala → PNG kaydet (Türkçe klasör) → kapat; kopma uyarısı ve yeniden açma; kamera yok uyarısı |
| tests/integration/test_camera_probe_tool.py | 1 | Teşhis aracının JSON raporu |
| tests/hardware/test_real_camera.py | 5 (atlandı) | Gerçek kamera: tarama, FPS, özellik raporu, PNG, elle USB çıkarma |

### 5.3 Sizin bilgisayarınızda test edilmesi gerekenler

Bu ortamda gerçek kamera ve Windows yok. Aşağıdakiler **doğrulanmadı**:

1. Windows 10/11 + Python 3.12 kurulumu (`pip install -r requirements-dev.txt`).
2. DSHOW ve MSMF ile kameranın bulunması, açılış süresi, aynı kameranın iki arka uçta görünmesi.
3. 1920×1080'in gerçekten uygulanıp uygulanmadığı ve hangi FOURCC ile (MJPG/YUY2), gerçek FPS.
4. Odak/pozlama özelliklerinin okunup okunamadığı (tablodaki "Durum" sütunu).
5. **USB kablosunu çekme:** uyarının kaç saniyede çıktığı, uygulamanın donmadığı, kamera geri takılınca yeniden açılabildiği. DSHOW sürücüleri kopmada `read()` içinde asılı kalabilir; bu durumda kapanışta günlüğe hata düşer.
6. Başka bir programın (Teams, Zoom) kamerayı kullanırken açma hatası mesajı.
7. Türkçe karakterli kullanıcı klasörüne PNG kaydı.

Adımlar README.md'de "Donanım testi" bölümünde. En pratik yol:

```
python -m tools.camera_probe            # results/kamera_raporu.json üretir
pytest tests/hardware --run-hardware -s
pytest tests/hardware --run-hardware -s --manual -k unplug   # USB çıkarma testi
python main.py
```

`results/kamera_raporu.json` dosyasını paylaşırsanız SORU-1'deki kamera bilgileri gerçek verilerle kesinleşir.

## 6. Kararınızı bekleyen konular

1. **Faz 1 onayı:** Donanım testleri (5.3) geçtikten sonra Faz 2'ye (kalibrasyon) geçiş.
2. **E-01:** İki V-destek arası ölçüm düzeneği kabul mü?
3. **E-05/E-06:** Kamera adı ve kalıcı kimlik için `cv2-enumerate-cameras` paketinin eklenmesi.
4. **E-15:** Yazılım ticari olarak dağıtılacak mı? (PyQt5 lisansı)
5. **E-12:** Halka (PARALLEL_RING) ile sık helis arasındaki açı sınırı.
