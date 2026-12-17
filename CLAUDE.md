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
* Katalog = SQLite (`catalog/catalog_db.py`), tohum `catalog/data/kaynakli/*.csv`. Kullanıcı kuralı (27.11.2026):
  tahmini/hafızadan ölçü ASLA katalog verisi olarak kaydedilmez; belgede olmayan alan NULL = "VERİ YOK";
  ölçü içeren kayıt üretici + teknik doküman + veri kaynağı olmadan reddedilir; kayıtlar üreticiye özeldir.
  `catalog/data/arsiv/*HAFIZADAN_KAYNAKSIZ*` kullanılmaz. Eşleşme toleransı (±%5/0,3 mm) bir varsayımdır, veri değil.
* Bildirimler `notifications/` (Qt'siz çekirdek + `interface/notification_panel.py`); aynı durum tekrar gönderilmez.
* Doğrulama: `validation/` — bölme her zaman fiziksel numune düzeyinde (veri sızıntısı yok).
* AI doğrulayıcı (`ai/verifier.py`, v0.5): NumPy MLP, klasik adayları kabul/ret eder; çap ölçmez. Yerleşik model
  `ai/builtin/round_verifier_synthetic.npz` YALNIZCA sentetik veriyle eğitildi (`ai/synthetic_scenes.py`); gerçek
  başarım iddia etme. Öznitelik listesi (`FEATURE_NAMES`) değişirse yerleşik model ve `synthetic_features.npz`
  önbelleği yeniden üretilmeli (`python -m tools.train_verifier --sentetik --sahne 1500 --onbellek-yenile --is-parcacigi 4`).
  OpenCV 5'te `cv2.ml` yok.
* Çalışma alanı: `workspace/project_db.py` (proje→numune→oturum→ölçüm, referans ölçümler, doğrulama CSV dışa aktarımı).
  Arayüz: `interface/main_window.py` dock tabanlı; `tabs` sırası Kamera(0)/Ölçüm(1)/Yapay Zekâ(2) sabittir.

## Analiz modülleri (v0.6, 28.11.2026 — Faz 2 kalibrasyonu kullanıcı kararıyla ertelendi)
* Ayrıntı ve sentetik sonuçlar: `docs/ANALIZ_MODULLERI.md`. Hiçbir sonucu gerçek doğruluk gibi sunma.
* `winding/analysis.py`: sınıf kuralları (tutarlılık kapısı, ±α simetri, örgü dengesi) sentetik taramayla
  ayarlandı; değiştirirsen 5 tip × 8–40 tel taramasını (`tests/unit/test_winding.py`) yeniden çalıştır.
* `ocr/`: motor isteğe bağlı (RapidOCR `--no-deps` kurulur; aksi halde opencv-python gelir ve PyQt5 ile çakışır).
  `print_parser` okunan metni verir, ölçüm değil.
* `reports/pdf_report.py`: DejaVu Sans `reports/fonts` içinde gömülü (Windows'ta sistemde yok).
* `batch/`: kamerasız; çap analizi arka ışıklı siluet içindir, ön ışıklı sargı görüntüsünde güvenilmez.
* `image_processing/quality.py`: kenar genişliği göstergedir, belirsizlik bütçesine katılmaz.
* Analiz sekmesi sonuçları `results[...]["summary_tr"]` ile kaydedilir; PDF bu metni kullanır.

## YOLO11 ve simülasyon (v0.10, 01.12.2026)
* Ayrıntı: `docs/V010_YOLO_VE_SIMULASYON.md`. Tüm başarım sayıları sentetik/simülasyon; gerçek doğruluk gibi sunma.
* `ai/yolo_runtime.py`: YOLO11n-seg (`kablo_yan`, `kablo_uc`, `damar`) + YOLO11n-cls (sargı, 6 sınıf), onnxruntime
  yoksa OpenCV dnn. YOLO yalnızca konum/sınıf önerir; mm vermez. `CombinedProposer` = YOLO + v0.9 dedektörü
  (canlı AI aday kaynağı). Kullanıcı modelleri `models/yolo_*.onnx` yerleşikten önce gelir.
* Eğitim: `tools/train_yolo.py` (ultralytics yalnızca eğitimde; GUI'li opencv-python çeker → headless'e geri dön).
  Veri `simulation/yolo_dataset.py` (simülasyondan). Ultralytics AGPL-3.0: ticari dağıtım kararı E-15 ile birlikte.
* `simulation/`: `virtual_camera` (iğne deliği, yan görünüş perspektifi korunur), `cable_model` (hazır örnekler
  katalog verisi DEĞİL), `runner` (canlı analizle aynı fonksiyonlar; ölçek `SIMULATION_IDEAL`), `live_scene`
  (FakeDevice.frame_source), `report` (her sayfada SİMÜLASYON), `sweep`. Arayüz `interface/simulation_dialog.py`.
* Yan görünüşte çap arka ışıklı kareden, sargı ön ışıklı kareden (şartname). Sargı konumu: arka ışık ölçümü >
  YOLO maskesi > sargı modülünün bant bulucusu.
* `round_detector.measure_candidate(weak_outer=True)` yalnızca canlı yuvarlak nesne yolunda; kesit damar
  ölçümünde açma (komşu damar dış çember sanılır).

## v0.11 (02.12.2026): P0 + Aşama 4 (veri seti ve eğitim altyapısı)
* Kullanıcının 9 aşamalı "Advanced AI" planı: `rapor/TEKNIK_DURUM_RAPORU_v010_ASAMA1-3.md` (proje klasörü
  dışında), ayrıntı `docs/V011_VERI_SETI_VE_EGITIM.md`. Her aşama sonunda dur, raporla, onay al.
* Analiz sekmesi hesapları `QThread`'de (`compute_*` Qt'siz). Uzun iş GUI iş parçacığına geri alınmaz.
* `ai/yolo_runtime`: `.json` sınıf listesi olmayan model yüklenmez; CUDA→CPU (`CVA_ONNX_DEVICE`).
* `dataset_tools/` (kod) ↔ `dataset/` (veri, git dışı). Kaynak GERCEK/SENTETIK/HARICI ayrımı zorunlu; harici
  veri otomatik karıştırılmaz; test bölümünde yalnızca GERCEK. Bölme yalnızca `dataset_tools.split`
  (numune + oturum); başka bölme fonksiyonu yazma.
* Augmentation politikası göreve göre (`dataset_tools.augment.POLICIES`); ölçüm verisinde ölçek değiştiren
  işlem yasak, sargı yamasında 90° döndürme yasak.
* `training/registry`: model durumu EGITILMEDI/ADAY/DOGRULANDI; DOGRULANDI kurallarını gevşetme.

## v0.12 (02.12.2026): Aşama 5 (kalibrasyon, ovalite, sargı kararı, sınıflandırıcı, anomali)
* Ayrıntı `docs/V012_KALIBRASYON_VE_MODELLER.md`. Tüm doğrulama sentetik; gerçek doğruluk iddiası yazma.
* `calibration/`: iç parametre (satranç), pim regresyonu D=a·px+b, GUM bütçesi (eksik bileşen 0 sayılmaz),
  kayıt + `check_match` (uyuşmazlıkta mm yok). `ScaleCalibration.offset_mm/regression` + `convert()`.
  Sargı yalnız `mm_per_px` (uzunluklar); kesit v0.15te b uygular.
* `diameter/shape.py`: ovalite yalnız uç kesitte ve dik fikstür doğrulanınca OK; yan görünüşte NOT_APPLICABLE.
* `winding/decision.py`: eşik + fark → UNKNOWN; PLAIN sargı sınıfı değil. Yeni enum değerleri yalnız modelden.
* `training/classifier.py` (torch yalnız eğitimde): ONNX'e normalizasyon+softmax gömülü, YOLO cls girişiyle aynı.
* `ai/anomaly.py`: PatchCore-lite, çıktı yalnız "anormal bölge" (kusur türü adlandırma yok).

## v0.13 (02.12.2026): Aşama 6 (katalog şeması v2)
* `docs/V013_KATALOG_SEMA_V2.md`. Şema 2: kalınlıklar, ekran/sargı türü, ovalite sınırı, IEC madde referansı
  (metin kopyalama yok), alan bazlı kaynak. Eski DB açılınca `.v1.bak` + ALTER TABLE; veri silinmez.
* `catalog/compare.py`: uygunluk yalnız kaynaktaki sınırla (min/maks, ovality_max_pct); yaklaşık değer → SINIR_YOK.
  Eşleştirme toleransını şartname gibi kullanma. Karar U (k=2) ile: UYGUN / UYGUN_DEGIL / BELIRSIZ.

## v0.14 (02.12.2026): Aşama 7 (arayüz entegrasyonu)
* `docs/V014_ARAYUZ_ENTEGRASYONU.md`. Yeni uzun işler `interface/task_runner.TaskRunner` ile (eski işçiler aynen).
* `interface/calibration_dialog.py` + `MainWindow.activate_calibration`: etkinleştirmeden önce `check_match`;
  kamera özelliği değişince kalibrasyon düşer. Pimler hangi mercek düzeltmesiyle ölçüldüğünü saklar.
* `calibration/undistort.py`: `CameraWorker` kareyi düzeltir; boyut farkında kare değişmez + tek uyarı.
* `interface/conformity_panel.py`: ovalite (uç kesit elips / yan görünüş döndürerek) + `catalog.compare`.
* `interface/model_workshop.py`: veri seti/eğitim/kayıt/anomali; eğitim akışı `training/workflow.py`
  (CLI ile ortak). Durdurulan eğitim kayda eklenmez; runtime'a verirken eski dosya `.bak`.

## v0.15 (02.12.2026): Aşama 8 (testler + düzeltmeler)
* `docs/V015_TESTLER_VE_DUZELTMELER.md`. `confirm_face_perpendicular` yalnız diklik nedenini kaldırır.
* `analyze_cross_section(scale=ScaleCalibration)` b'yi uygular; analiz paneli ölçek demeti 3 öğeli (k, id, scale).
  Sargı uzunlukları bilerek yalnız a ile çevrilir.
* Anomali sonucu yalnız ait olduğu kareyle (`ModelWorkshop.anomaly_record_for`) ölçüm kaydına yazılır.

## Katmanlar
`core/`, `camera/camera_manager.py`, `calibration/`, `image_processing/`, `diameter/`, `winding/`,
`measurement/`, `cross_section/`, `ocr/`, `batch/`, `reports/`, `dataset_tools/`, `training/` Qt içe aktarmaz. Qt yalnızca `interface/` ve `camera/camera_worker.py`'de.

## Komutlar
* Testler: `pytest` (donanım testleri otomatik atlanır; `--run-hardware`, `--manual`)
* Kamerasız arayüz: `python main.py --fake-camera`; sanal kablo kameraları: `python main.py --sim-camera`
* Simülasyon: `python -m tools.simulate --hepsi --pdf s.pdf`, tarama `--tarama 60`
* Kamera teşhis: `python -m tools.camera_probe`
* Veri seti: `python -m tools.dataset_qc dataset --olustur|--kaydet|--bol 0.3`; CVAT: `python -m tools.cvat_to_yolo a.xml --gorev cable_seg`
* Katalog: `python -m tools.catalog_io <db> --disari k.json|--iceri k.csv|--kapsama`
* Kalibrasyon: `python -m tools.calibrate ic|pim ...`; sınıflandırıcı: `python -m tools.train_classifier dataset ...`

## v0.15.1 (03.12.2026): başlangıç tanılaması
- `core/startup_check.py`: `check_environment()` paketleri içe aktarmadan denetler (eksik, GUI'li OpenCV çakışması,
  test edilmemiş Python); `enable_fault_logging` (konsol, yoksa `logs/cokme_kaydi.log`); `install_exception_hooks`
  (günlük + QMessageBox, PyQt5'in yakalanmamış hatada sessiz kapanmasını önler).
- `main.py`: `--check`; her başlatma adımı `[başlatma]` satırı; `_run` hatası günlüğe + pencereye.
- Python 3.11 ile tam test turu yapıldı.

## v0.15.2 (03.12.2026): onnxruntime çökme koruması
- Kullanıcının Windows'unda (Python 3.11, onnxruntime 1.32, PyQt5-Qt5 5.15.2) `import onnxruntime` analiz iş
  parçacığında access violation ile süreci düşürdü. `core/startup_check.prepare_onnxruntime` PyQt5'ten önce:
  ayrı süreçte dener → başarılıysa ana süreçte önceden içe aktarır, çökerse `block_onnxruntime` (OpenCV dnn).
- `onnxruntime_blocked()` denetimi: `ai/yolo_runtime._OnnxModel`, `ocr/engine.get_engine`, `training/classifier.onnx_cpu_latency_ms`.
- `CVA_NO_ONNXRUNTIME=1` elle kapatır. `--check` ayrı süreç denemesini de yapar.

## v0.18 (14.12.2026): CVA 1.0 Faz 1 + ölçüm çekirdeği
- Faz 1: `CameraWorker` kopunca otomatik yeniden bağlanır (`CameraConfig.auto_reconnect`, gecikmeler
  1/2/4/8 s, en çok 15 deneme) ve uygulanmış ayarları geri yükler; `camera/profiles.py` (JSON, Faz 6'da
  DB'ye taşınacak); `interface/camera_settings.py`; görüntü dondurma; durum çubuğunda analiz hızı;
  `interface/navigation.py` 13 sayfa haritası (VAR/KISMI/PLANLI — planlı sayfa "henüz yok" der, gizlemez).
- Paket döngüleri kaldırıldı: `ScaleCalibration`/`ShapeKind` → `calibration/scale_model.py`
  (`live_diameter` yeniden dışa verir); `ai/yolo_dataset.py` → `simulation/yolo_dataset.py`;
  `straighten_patch` → `ai/patches.py`; `last_training_time` → `training/registry.py`. `interface` `tools`'u
  içe aktarmaz. Yeni kodda paketler arası döngü kurma.
- Ölçüm çekirdeği: `measurement/edge_subpixel.py` (Gauss ESF + LM, vektörel `fit_esf_batch`, komşu kenar
  ayırma, gürültü tabanlı ışın eleme, eğrilik düzeltmesi R≈r50+σ²/2r50), `measurement/circle_fit.py`
  (Kåsa/Taubin/geometrik LM/RANSAC, kovaryans belirsizliği). Canlı uç kesit, yan görünüş, kesit damar ve
  iletken çapları bunu kullanır; `live_diameter.USE_ESF_EDGES` ile kapatılabilir.
- Kesit DIŞ kılıf çapı: ince halka = iki basamak; v0.19 iki basamaklı ESF (`neighbour_side=-1`) ile ölçülür
  (tek basamak modeli bu halkada sentetikte kötüydü; iki basamaklı modeli kaldırma).
- Önce/sonra: `python -m tools.benchmark_measurement_core --tohum 5 --md çıktı.md` (SENTETİK; gerçek
  doğruluk diye sunma). `tests/unit/test_v18_measurement_core.py` yeni çekirdeğin eskiden kötü olmadığını denetler.
- Canlı karede çekirdek maliyeti ≈ +20 ms (640×480, iki çember). Işın döngüsünü Python'a geri çevirme.

## v0.19 (14.12.2026): CVA 1.0 Faz 2 (metroloji)
- `calibration/charuco.py` (BoardSpec, PDF, detect, calibrate_charuco), `calibration/plane.py`
  (PlaneCalibration: homografi, X/Y ölçek, eğiklik, kapsama, `distance_mm`). Düzlem homografisi MERCEK
  DÜZELTİLMİŞ piksel koordinatlarında tanımlıdır (canlı kare kayıtta iç kalibrasyon varsa zaten düzeltilir);
  ölçüm yolunda ikinci kez düzeltme yapma. Thresholds piksel cinsinden (RMS_GOOD_PX/RMS_MAX_PX).
- `CalibrationRecord`: regression VEYA plane zorunlu; method PIN_REGRESSION / +PLANE / PLANE_HOMOGRAPHY;
  format_version 2. `calibration/validity.py` assess → YOK/GECERSIZ/UYARI/GECERLI; MainWindow
  `activate_calibration` GECERSIZ'i reddeder (CALIBRATION_INVALID). Bu kapıyı gevşetme.
- `uncertainty/engine.py` GUM bütçesi (olcek, kenar, mercek, perspektif, konum); bilinmeyen bileşen 0 sayılmaz,
  "eksik" notu yazılır. AI güveni belirsizliğe girmez.
- `measurement/roundness.py` (ISO 1101; filtre YOK — ISO 12181 süzgeci uygulanmadı), `measurement/diameter_profile.py`
  (Theil–Sen ile aykırı kesit), `measurement/manual.py` + `interface/manual_measure.py`.
- Kesit dış kılıfı iki basamaklı ESF (`fit_esf2_batch`) — vektörel kalmalı.
- Testler: `tests/unit/test_v19_metrology.py`, `tests/integration/test_v19_faz2_ui.py` (görüntüler SENTETİK).

## v0.20 (14.12.2026): CVA 1.0 Faz 3 (AI, küçültülmüş — YOLO yükseltmesi YOK, kullanıcı kararı)
- `ai/onnx_backend.py` (OnnxModel, select_providers, letterbox, available_providers), `ai/yolo_postprocess.py`
  (SegDetection, decode_seg); `ai/yolo_runtime` eski adları yeniden dışa verir (testler `yr.USER_DIR`,
  `yr._SEG`, `yr._CLS` üzerinde monkeypatch yapar — `_SEG/_CLS` artık dict önbellek, None = temizle).
- `ai/assignment.py`: profiller KESIT (kablo_uc+damar, round_detector) / DIS_YUZEY (kablo_yan, winding_cls);
  kaynak otomatik/yerlesik/kullanici/kapali; `kullanici` seçiliyken model yoksa yerleşiğe SESSİZCE düşme.
  Etkin atama modül düzeyinde (`active()/set_active()`), MainWindow açılışta `results/model_atama.json` yükler.
- `ai/model_card.py`: durum YOK/EGITILMEDI/ADAY_SENTETIK/ADAY/DOGRULANDI; DOGRULANDI yalnız meta'da
  registry_version varsa (model kaydı kuralı). Metrik her zaman kapsamıyla. Yeni model eklerken KNOWN_LIMITS yaz.
- AI skoru arayüzde yüzde olarak yazılmaz (0–1 "skor", olasılık/ölçüm doğruluğu değil).
- Testler: `tests/unit/test_v20_ai_faz3.py`, `tests/integration/test_v20_model_cards_ui.py`.

## v0.21 (14.12.2026): CVA 1.0 Faz 4 (ileri analiz)
- `measurement/radial_thickness.py`: `ring_thickness` (iletken merkezinden 360 ışın, iç kenar +1 / dış kenar −1
  komşu tarafı, eğrilik düzeltmesi, telli iletkende üst %40 zarf çemberi, MAD aykırı ışın, <%50 ışın → ThicknessError);
  t_min/t_max 3 ışınlık kayan ortalamadan. `thickness_in_mm` → `uncertainty.engine.length_uncertainty`
  (FARK uzunluğu: pim regresyonunun b'si EKLENMEZ).
- `cross_section/conductor.py`: açısal FFT ile dış katman tel sayısı (n%6==0 → 3L(L+1)+1); DOLU iken metal alanı
  temeli kullanılmaz (bulanık ince telli ile karışır). `CoreMeasurement.insulation/conductor_structure` dict.
- `surface/defects.py`: kabloyu düzleştir, otokorelasyonla periyot, 5 kaydırmalı medyan model, MAD z>5 → ADAY.
- `measurement/manual.py`: measure_polyline / measure_circle / line_profile / compare_with_auto (En).
  `interface/manual_measure.py` modları IKI_NOKTA/COK_NOKTA/CEMBER/PROFIL, sağ tık son noktayı siler.
- `image_processing/robust_locator.py`: takip penceresi düşük kare hızında en az 5 ölçüm için en çok 6 s'e uzar
  (yoksa ~2 kare/s'de "kararlı" hiç oluşmuyor, üretim modu otomatik kaydı tetiklenmiyordu).
- Sentetik üreticiler: `cross_section.synthetic.render_insulated_core`, `surface.synthetic.render_side_cable`.
- Testler: `tests/unit/test_v21_faz4.py`, `tests/integration/test_v21_faz4_ui.py`.

## v0.22 (15.12.2026): CVA 1.0 Faz 5 (kalite kararı)
- `quality_control/qc.py`: QcStatus PASS/WARNING/FAIL/UNVERIFIED; `CalibrationGate.from_scale(scale, validity)`
  (validated = scale.is_validated ve geçerlilik GECERLI); `apply_gate`: mm yok → UNVERIFIED, doğrulanmamış → PASS
  yerine UNVERIFIED, FAIL yerine WARNING. `from_comparison` (catalog.compare.Verdict eşlemesi), `from_production`,
  `evaluate` (FAIL > zorunlu UNVERIFIED > WARNING > PASS; zorunlu olmayan UNVERIFIED PASS'i engellemez), QcCounters.
- `quality_control/evaluate.py`: `product_comparisons` / `evaluate_product` (dış çap zorunlu; ovalite/damar/kalınlık
  sınır varsa zorunlu). `quality_control/rules.py`: kaynaklı kalınlık kuralı a·t_n − b, kaynak boşsa RuleError.
  Standart sayıları koda YAZILMAZ (kaynak doğrulanamadı); kullanıcı girer.
- `catalog/compare.py`: compare_core_count (otomatik sayım düşük güvenli → en iyi UYGUN_BELIRSIZLIKSIZ),
  compare_min_thickness (kural yoksa SINIR_YOK).
- `measurement/radial_thickness.py`: `_summarize` ortak; `sheath_thickness` (dıştan içe ilk basamak, w=4 px ortalama
  farkı; u > max(10·medyan, 1 px) ışınlar atılır). `CrossSectionResult.sheath` (dict).
- Üretim modu etiketi artık QcStatus; hızlı ölçekle "DOĞRULANMADI" (test_v17 buna göre güncellendi).
- Testler: `tests/unit/test_v22_faz5.py`, `tests/integration/test_v22_faz5_ui.py`.

## v0.23 (15.12.2026): CVA 1.0 Faz 6 (veri ve raporlar)
- `database/`: `models.py` (SQLAlchemy 2 bildirimsel, mevcut tabloların aynası + measurement.qc_status),
  `migrations/` (Alembic; 0001 = v0.17 şeması + denetim tetikleyicileri, 0002 = qc_status + JSON'dan doldurma +
  indeksler; render_as_batch), `migrate.upgrade(path)`: güncel → işlem yok; alembic_version yok → sqlite .backup
  yedeği, 0001 damgası, head; geride → yedek + head; hata → MigrationError (yedek yolu ile).
  PyInstaller'da script_location sys._MEIPASS altındadır (cva.spec datas).
- `ProjectDB` YAZMA yolu hâlâ ham sqlite3 (dosya DB'de __init__ upgrade çağırır; :memory: göç yapmaz).
  Okuma/rapor: `database/repository.py` (HistoryFilter, HistoryRow, stats; qc_status None → "YOK").
- `database/worker.py`: DatabaseWorker = tek iş parçacıklı QThreadPool + QRunnable (QThread değil: kapanışta
  "running thread destroyed" çökmesi). Her iş kendi repository'sini açar. Kapanışta shutdown() (clear + waitForDone).
- `interface/trend_panel.py` (pyqtgraph DateAxisItem, ErrorBarItem); sekme "Geçmiş Grafiği" alt sekmelerin
  SONUNA eklenir (basit mod 3. indeksteki yakalama sekmesine güvenir). Yalnız dosya çalışma alanında oluşturulur.
- `reports/excel_report.py` (openpyxl), `reports/pdf_report.py` `_thickness_chart` / `_thickness_table`.
- Testler: `tests/unit/test_v23_faz6.py`, `tests/integration/test_v23_faz6_ui.py`.

## v0.24 (15.12.2026): CVA 1.0 Faz 7 (doğrulama)
- `validation/gage.py`: `reference_expanded_u(refs)` (çözünürlük r/√12 + ortalamanın std hatası, k=2; ikisi de yoksa
  None, 0 uydurulmaz), GageReport `en_rate` (|e| ≤ √(U² + U_ref²), hedef EN_TARGET 0.95), `n_without_u`,
  `by_calibration` (scale_id → n, bias, max|e|). Validation dialog çözünürlük alanı; PDF'de iki yeni satır.
- `validation/performance.py` + `tools/benchmark_performance.py`: BUDGET_MS, sentetik kareler, veritabanı/Excel/göç
  süreleri; md/json çıktı.
- `docs/V024_DOGRULAMA_VE_KABUL.md`: kampanya ve Windows kabul listesi.
- Testler: `tests/unit/test_v24_faz7.py`.

## v0.25 (15.12.2026): ORM yazma yolu, grafik büyüklükleri, kurulum öz-denetimi
- `ProjectDB`: `self.engine = create_engine("sqlite://", creator=lambda: self.conn, poolclass=StaticPool)` —
  ORM AYNI sqlite3 bağlantısını kullanır (bellek içi DB de çalışır). log/create_project/create_sample/update_sample/
  create_session/add_reference/add_measurement/delete_measurement ORM ile; ölçüm/referans/numune/silme + Audit
  satırı tek `s.begin()` içinde. add_user ve okuma sorguları ham sqlite3. close() önce engine.dispose().
  Kayıt ~1.8 ms (önce ~1.0 ms).
- `database/quantities.py`: QUANTITIES (dis_cap, ic_cap, ovalite, yalitim_min, kilif_min), `series`,
  `series_stats`. TrendPanel `quantity_combo`; history sonucu `(with_data, rows)` çifti (JSON gerekiyorsa yeniden
  sorgu, döngü olmaz). Katalog sınır çizgisi yalnız dış çapta.
- `core/self_test.py` + `main.py --self-test` (logs/oz_denetim.txt). cva.spec: pyqtgraph examples/opengl/jupyter/
  canvas ve alembic.testing ALINMAZ (pyqtgraph.examples toplanırken PyInstaller alt süreci çöküyordu).
  Linux PyInstaller derlemesi --self-test geçti, GUI --fake-camera ile açıldı (465 MB onedir).
- Testler: `tests/unit/test_v25_orm_quantities.py`, test_v23_faz6_ui'ye büyüklük testi.

## v0.26 (16.12.2026): Hat hesabı (line_sizing/)
- `line_sizing/` Qt'siz çekirdek: tables.py (JSON yükleyici, kaynak meta zorunlu, lru_cache), calc.py
  (LineInput.validate Türkçe hata, evaluate_section/size_line, CheckStatus GEÇ/KAL/VERİ YOK/KONTROL EDİLMEDİ),
  report.py (PDF, reports.pdf_report yardımcıları). Arayüz: interface/line_sizing_window.py (6 sekme),
  main_window.open_line_sizing, navigation PageSpec "line_sizing" (14 sayfa).
- KURAL: sayısal veri yalnız line_sizing/data/*.json'dan (kaynak, erişim, durum alanlarıyla). Ara değer/dış değer
  yok; düzeltme katsayısında daha kötü yöndeki değer; tablo dışı → None/VERİ YOK. Opsiyonel kontrol girilmezse
  KONTROL EDİLMEDİ (GEÇ sayılmaz). R iletken çalışma sıcaklığında.
- Sapmalar: A1 PVC 2/3 sütunları değiştirildi; B.52.18 16 devre/0,5 m (0,38) çıkarıldı. Resmi IEC metni ile
  karşılaştırılmadı. cva.spec line_sizing/data'yı içerir; self_test "Hat hesabı tabloları" adımı.
- Testler: tests/unit/test_v26_line_sizing.py, tests/integration/test_v26_line_sizing_ui.py.

## v0.27 (16.12.2026): Hat hesabında kablo tipleri
- `line_sizing/cable_types.py` (data/cable_types.json, 15 tip; find_type eski/yeni kod; suitability_errors
  engelleyici), `line_sizing/manufacturer.py` (CSV/XLSX içe aktarma, kaynak zorunlu, hepsi-ya-da-hiçbiri;
  ManufacturerStore results/hat_uretici_verisi.json, bozuk dosyanın üzerine yazmaz).
- Tipe özel tablolar `amp_*.json` (TAB_MODELS); düzeltme: kendi sıcaklık tablosu + IEC B.52.17 (group_methods
  eşlemesi). IEC ve tipe özel tablo/katsayı ASLA çaprazlanmaz; üretici akımı yalnız referans koşulları aynıysa.
- LineInput: cable_type, cores, layout, product; system "DC"; conductor_class None = tip varsayılanı.
  resolve_input tipi uygular. SizingResult: cable, suitability, confidence, assumptions, sensitivity, marginal,
  robust_section. Reaktans önceliği kullanıcı > üretici > CT158 dizilim (F → TREFOIL).
- Testler: tests/unit/test_v27_cable_types.py, tests/integration/test_v27_line_sizing_types_ui.py.

## v0.28 (16.12.2026): Tahmini kablo + genişletilmiş katalog
- `measurement/cable_estimate.py` (Qt'siz): estimate_cable(check, ranked, family_filter) → CableEstimate
  (AYIRT_EDICI / BELIRSIZ / KATALOGDA_YOK / OLCEK_YOK / OLCUM_YOK); aynı aile+yapı (3G1,5 = 3x1,5) üreticiler
  arası tek satır; DISTINCT_MARGIN 0,25 varsayım. EstimateTracker: 3 ardışık aynı tahmin = kararlı.
- Arayüz: est_box (basit modda görünür), family_filter_combo, ImageView.estimate_text → draw_overlay çerçeve
  altına yazar; yakalamada catalog_check["cable_estimate"]; PDF "Tahmini kablo" satırları.
- Katalog: tohum CSV'leri hes_katalog_ag_2026.csv (HES Katalog.pdf PDF s.7–154, 1693 kayıt) ve
  icem_harmonize_2026.csv (28, H05VV-F min/maks). open_default_db dolu veritabanına load_new_seeds ile yalnızca
  işlenmemiş dosyaları ekler (meta "seed:<ad>"; var olan kimliğe dokunmaz, silinen geri gelmez). CatalogEntry.source
  = "belge (PDF s.N); veri kaynağı". Yeni aileler schema.FAMILIES'te ("HES kataloğundan eklendi").
- Düzeltmeler: _show_matches'te getattr(c,"combined",c.score) RankedCandidate'te AttributeError veriyordu
  (uç kesit analizinden sonra); "± 0,00" yerine "± <0,01".
- Testler: tests/unit/test_v28_cable_estimate.py, tests/integration/test_v28_estimate_ui.py.

## v0.29 (16–17.12.2026): Sade arayüz (KabloSeç düzeni)
- Dock'lar kaldırıldı. `interface/shell.py`: make_accent_line, make_panel, StepIndicator(set_state/is_done/hint),
  StatCard, nav_tile, DashboardPage(refresh), SettingsPage(refresh). MainWindow._build_pages(): başlık +
  step_indicator + banner + `self.pages` (QTabWidget#mainPages), `page_widgets` sırası home, measure, analysis,
  catalog, line_sizing, history, production, settings. show_page(key, control_tab=None), current_page(),
  start_measuring() (_live_after_open: tara→aç→canlı), update_steps() (state/scale/last_result/kayıt
  değişince çağrılır). Ölçüm sayfası = QSplitter[canlı görüntü, self.tabs (Kamera/Ölçüm/Yapay Zekâ)];
  Analiz = analysis_panel + capture_page; Geçmiş = project_panel + bottom_tabs (Ölçüm Geçmişi, Geçmiş Grafiği,
  Bildirimler, Olay Günlüğü). LineSizingWindow sayfa olarak gömülü (Qt.Widget), open_line_sizing sayfayı açar.
- navigation.PAGES hedefleri: "page:<anahtar>[/<öznitelik>]", "tab:<i>" (Ölçüm kontrol sekmesi), "call:"; artık
  PLANLI sayfa yok. show_settings_help → Ayarlar sayfası. Üretim sayfası basit modda da görünür.
- theme.py KabloSeç paleti (#0F172A/#1E293B/#243244, vurgu #00B8A9). QSS'te sekmeye font-size/bold verme:
  Qt sekme genişliğini eski yazı tipiyle hesaplayıp metni kırpıyor; büyük yazı tipi kodda tabBar().setFont ile.
- catalog_panel.py: özet kartları (stat_records/families/makers/matches), family + conductor süzgeci,
  clear_filters, add_record/update_record/delete_record (+ on_add/on_edit/on_delete onaylı), CatalogEntryDialog
  (normalize_record ile denetler; aile combo verisi kod), select_id/selected_id, on_make_expected. COLUMNS
  sadeleşti (Kablo adı, Aile, Yapı, Kesit, Damar, Dış çap, Eşleşme aralığı, Skor, Gerilim, İletken, Üretici,
  Doğrulama). Vurguda koyu yazı (koyu temada okunur).
- Testler: tests/integration/test_v29_pages_ui.py, test_catalog_panel.py v29 testleri; dock testleri sayfa düzenine
  çevrildi. 748 passed / 15 skipped.

## v0.30–v0.32 (17.12.2026): "Birleşik Teknik Analiz" PDF görevleri
- Kural: PDF'teki sayılar kaynağa karşı kontrol edildi; doğrulanamayan (eşmerkezlilik %70/80, tava %40–60,
  poliamid/pirinç rakor aralıkları, IEC 60502'ye atfedilen bükme) KODA KONMADI → kullanıcı kuralı / VERİ YOK.
- v0.30: `calibration/vblock.py` (V-blok eksen kayması, yalnız TOP görünüşte; ≥2 farklı pim çapı regresyonu
  varsa atlanır; belirsizlik bütçesinde "vblok"), `installation/` (rakor EN 62444 metrik + pano deliği, bükülme
  yarıçapı üretici kuralları, boru %53/31/40 ve kanal %45 doluluk, 360° dirsek), `line_sizing/transfer.py`
  (ölçüm → hat hesabı, IEC 60228 uyarısı, R20'den kesit), LineInput.let_through_i2t_a2s (S ≥ √I²t / k).
  UI: Hat Hesabı "7. Tesisat", tahmin kutusunda rakor/bükme özeti + "Hat hesabına gönder", ölçekte V-blok kutusu.
- v0.31: `cross_section/core_code.py` (HD 308 S2 3G/3X…), `cross_section/six_point.py` (IEC 60811 6 nokta),
  `catalog/conductor_class.py` (HD 361 kodundan sınıf + DIN 46228 yüksük notu), `ocr/unwrap.py` (silindir şerit açma).
- v0.32: `line_sizing/advanced.py` + `data/earth_fault.json`: zs_check (Zs·Ia ≤ U0, R 70/90 °C, Ia MCB üst
  çarpanı veya elle), rcd_tt_check (RA·IΔn ≤ 50 V), pe_section, harmonic_neutral (%33 üstü nötr akımı),
  economic_section (basitleştirilmiş; IEC 60287-3-2 tam formül değil), AcceptanceRecord/AcceptanceStore
  (results/kabul_testleri.sqlite). UI `interface/earthing_panel.py` → "8. Topraklama ve Kabul".
- Ölçüm sayfası üç sütun: measure_split = [self.tabs, live_center, _scroll(result_column)]; result_column =
  conformity_panel + est_box + cat_box. reset_layout() → [360, 660, 470].
