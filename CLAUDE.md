# CLAUDE.md — Cable Vision Analyzer

## Bağlam
* Kontrol eden belge: kullanıcının "Teknik Karar ve Uygulama Şartnamesi v1.0" (26.11.2026).
  Kararların özeti ve çelişki listesi: `docs/FAZ0_KAPANIS_RAPORU.md`. Test planı: `docs/TEST_PLANI.md`.
* Kullanıcı Türkçe yazar; arayüz metinleri, hata mesajları ve belgeler Türkçe. Kod tanımlayıcıları İngilizce.
* Hedef: Windows 10/11, Python 3.12, gerçek USB kamera. Geliştirme ortamında kamera yoktur:
  donanım davranışı sahte kamera (`camera/fake_capture.py`) ile test edilir ve kullanıcıya ayrıca
  doğrulatılır.

## Zorunlu kurallar (şartname Bölüm 13)
1. Faz sırasına uy (0→10). Bir faz testleri geçip kullanıcı onaylamadan sonraki faza geçme.
2. Donanım özelliği uydurma; kamera bağımsız kal.
3. Kalibrasyon yokken mm üretme (`MeasuredValue` bunu zorlar). Görünmeyen iç çapı tahmin etme.
4. Ölçülemeyen değer `None` + durum kodu; asla 0.
5. Ölçüm belirsizliği ile sınıflandırma skorunu karıştırma (`ClassificationResult.score_type`).
6. Kullanılmayan paket ekleme; ML paketleri yalnızca `requirements-ml.txt`.
7. Kameraya yalnızca `CameraWorker` iş parçacığı erişir; GUI `CameraController` üzerinden konuşur.
8. Uzun işlemler GUI iş parçacığında çalışmaz. `cv2.imshow` kullanılmaz (headless OpenCV).
9. Görüntü dosyaları `core/image_io.py` ile yazılır/okunur (Windows Unicode yol sorunu).
10. Her faz sonunda test sonuçlarını ve değişen dosyaları raporla.

## Canlı ön ölçüm ve katalog (kullanıcı isteğiyle faz sırasından önce eklendi, 27.11.2026)
* `image_processing/live_diameter.py`: hızlı ölçek (tek referans) mm'yi en fazla LOW_CONFIDENCE yapar; bunu değiştirme.
* `image_processing/round_detector.py`: kenar tabanlı yuvarlak nesne dedektörü + `RoundTracker` (2 sn tam tarama, arada takip).
  Bilinen sınırlar ve ölçümler: `docs/YUVARLAK_NESNE_VE_AI.md`. Kullanıcının gerçek yüzük karesi `tests/data/yuzuk_kucuk.png` regresyon testidir.
* `ai/learned_detector.py`: AI yalnızca aday konum önerir, çapı asla vermez; model yoksa `MODEL_UNAVAILABLE` + klasik yöntem.
  `ultralytics` yalnızca `requirements-ml.txt`'te (eğitim için), çalışma zamanında gerekmez.
* Katalog tablosunda `ResizeToContents` kullanma: canlı vurgulamada GUI'yi ve GIL'i kilitleyip kamera iş parçacığını yavaşlatıyordu.
* `catalog/data/kablo_katalogu_tr.json`: değerler nominal/doğrulanmamış (`verified=false`); kaynak belge olmadan `true` yapma.

## Katmanlar
`core/`, `camera/camera_manager.py`, `calibration/`, `image_processing/`, `diameter/`, `winding/`,
`measurement/` Qt içe aktarmaz. Qt yalnızca `interface/` ve `camera/camera_worker.py`'de.

## Komutlar
* Testler: `pytest` (donanım testleri otomatik atlanır; `--run-hardware`, `--manual`)
* Kamerasız arayüz: `python main.py --fake-camera`
* Kamera teşhis: `python -m tools.camera_probe`
