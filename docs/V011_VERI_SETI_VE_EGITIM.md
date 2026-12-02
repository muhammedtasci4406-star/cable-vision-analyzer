# v0.11 — P0 düzeltmeleri ve Aşama 4: veri seti ve eğitim altyapısı (02.12.2026)

Kaynak: kullanıcının "Advanced AI Engineering & Codebase Improvement" isteği, Aşama 1–3 raporu
(`rapor/TEKNIK_DURUM_RAPORU_v010_ASAMA1-3.md`) ve onayı (02.12.2026). Bu sürümde **hiçbir model eğitilmedi**
ve **hiçbir gerçek veri yok**: aşağıdakiler gerçek veri geldiğinde kullanılacak altyapıdır, sentetik/küçük
test verileriyle doğrulanmıştır.

## 1. P0 düzeltmeleri

| Sorun | Düzeltme |
|---|---|
| Analiz sekmesi (sargı/kesit/OCR) GUI iş parçacığında çalışıp arayüzü donduruyordu (1080p sargı ≈5 s) | Hesap `QThread`'de (`interface/analysis_panel.py`: `compute_*` Qt'siz, `_apply_*` GUI'de). Sürerken düğmeler kapalı, hata kullanıcıya yazılır, bu sırada yeni kare yakalanırsa eski sonuç atılır. Pencere kapanırken analiz beklenir. |
| YOLO modelinin `.json` sınıf listesi yoksa varsayılan sıra kullanılıyordu (Ultralytics alfabetik sıralar → etiketler sessizce karışabilirdi) | Meta yoksa model yüklenmez; çıktı sınıf sayısı meta ile uyuşmazsa `ModelMetaError`. |
| onnxruntime yalnızca CPU | `CUDAExecutionProvider` varsa önce o, açılamazsa CPU. `CVA_ONNX_DEVICE=cpu/cuda/auto`. Motor adı `onnxruntime-CPU` / `onnxruntime-CUDA`. GPU için `onnxruntime-gpu` ayrıca kurulmalı (bu ortamda GPU yok, CUDA yolu yalnızca birim testle sınandı). |
| Ölü kod, pyflakes uyarıları | `_metal_candidates` (v1) ve kullanılmayan değişken/importlar kaldırıldı; davranış aynı. |

## 2. Veri seti (`dataset_tools/`, veri `dataset/`)

```
dataset/
  raw/{spiral,braided,parallel,parallel_ring,crossed,plain,twisted_pair,concentric,foil_shield,unknown,cross_section}/
  annotated/images/            annotated/labels/<görev>/      annotated/masks/<görev>/
  defects/{normal,scratch,deformation,broken_strand,insulation_damage,irregular_braid}/
  synthetic/   external/   metadata/{images.csv,numuneler.csv,measurements.csv,split.csv,dataset_info.json}
```

* Kurulum: `python -m tools.dataset_qc dataset --olustur` (var olan hiçbir şeye dokunmaz; eski
  `dataset/round_objects` yerinde kalır).
* **Kaynak ayrımı:** `images.csv`'de `kaynak` = `GERCEK` / `SENTETIK` / `HARICI`. Harici görüntüde
  `lisans` + `kaynak_url` zorunlu; harici veri eğitime otomatik karışmaz (konfigürasyonda açıkça izin gerekir).
* `numuneler.csv` ve `measurements.csv` sütunları `validation/sablonlar` ile aynıdır (kumpas/mikrometre
  ölçümleri = ground truth; `validation.dataset.load_validation_set` ile okunur).
* `cable_catalog.json` ayrı bir dosya olarak tutulmaz: tek doğruluk kaynağı SQLite katalogdur; JSON dışa
  aktarma Aşama 6'da katalog modülüne eklenecek.
* Yeni görüntüleri manifeste ekleme: `--kaydet` (sha256, boyut, klasörden kaynak/görev/etiket önerisi;
  **numune_id ve oturum kullanıcı tarafından doldurulur**).

## 3. Kalite kontrolü (`dataset_tools/qc.py`, `python -m tools.dataset_qc dataset`)

| Kontrol | Kod(lar) | Önem |
|---|---|---|
| Bozuk görüntü | `BOZUK_GORUNTU` | HATA |
| Tekrar | `TEKRAR_BIREBIR` (sha256), `TEKRAR_YAKIN` (64 bit dHash ≤ 4 bit) | HATA / BİLGİ |
| Yanlış etiket | `ETIKET_SINIF`, `ETIKET_KOORDINAT`, `ETIKET_BICIM`, `ETIKET_ALAN` | HATA |
| Boş anotasyon | `BOS_ANOTASYON`, `ETIKET_YOK`, `GORUNTU_YOK` | UYARI / HATA |
| Sınıf dağılımı | `AZ_ORNEK`, `DENGESIZ`, `SINIF_ORNEKSIZ` + istatistik | UYARI / BİLGİ |
| Eğitim/test sızıntısı | `SIZINTI_YAKIN_KOPYA` (birebir/yakın kopya farklı bölümde), `SIZINTI_OTURUM`, `BOLUMSUZ_NUMUNE` | HATA / UYARI |
| Test bölümünde gerçek olmayan veri | `TESTTE_GERCEK_DISI` | HATA |
| Çözünürlük | `DUSUK_COZUNURLUK` (< 480 px), `BOYUT_UYUSMAZ` | UYARI |
| Eksik metadata | `METADATA_YOK`, `DOSYA_YOK`, `NUMUNE_YOK`, `OTURUM_YOK`, `LISANS_YOK`, `KAYNAK_GECERSIZ` | HATA / UYARI |

HATA varsa araç 2 ile çıkar ve veri seti "eğitime uygun değil" sayılır. Görüntüler tek tek okunur.

## 4. Bölme (`dataset_tools/split.py`)

Projedeki tek bölme uygulaması. `validation.split_by_sample` ve `ai.training.split_groups` buna yönlendirildi;
aynı tohumla v0.10 sonuçlarını birebir verir (test). Varsayılan: aynı **oturumu** paylaşan numuneler
birleşik birim olur (union-find) → bir oturum hiçbir zaman iki bölüme dağılmaz. Aileye göre katmanlı.
`python -m tools.dataset_qc dataset --bol 0.3 --tohum 0` → `metadata/split.csv` (var olanı ezmez).

## 5. CVAT / COCO → YOLO (`dataset_tools/cvat.py`, `python -m tools.cvat_to_yolo`)

* CVAT for images 1.1 XML: polygon, box, ellipse (→ 64 köşeli poligon; yuvarlak uç kesit için), tag.
* COCO JSON: poligon segmentasyon, bbox; RLE maske desteklenmez → uyarı.
* Görev bazlı sınıf sözlükleri (`dataset_tools/tasks.py`): `cable_seg` (mevcut YOLO11n-seg ile aynı:
  kablo_yan/kablo_uc/damar; `cable_body` vb. eşlenir), `section_seg` (outer_boundary/insulation/conductor/
  inner_boundary), `winding_cls` (9 sınıf: mevcut 6 + TWISTED_PAIR, CONCENTRIC, FOIL_SHIELD),
  `defect_seg` (surface_defect), `defect_cls`. "UNKNOWN" eğitim sınıfı değildir: düşük güvende karar verilmez.
* Göreve ait olmayan etiketler sayılarak raporlanır; segmentasyonda kutu maske sayılmaz.

## 6. Augmentation politikaları (`dataset_tools/augment.py`)

| Politika | İzinli | Yasak | Neden |
|---|---|---|---|
| `measurement` | parlaklık, kontrast, gama, gürültü, bulanıklık (σ ≤ 1,2), yatay/dikey çevirme, 90° döndürme | serbest döndürme, kırpıp büyütme, perspektif | px→mm etiketi ve kalibrasyon geçerli kalmalı (testte ölçüm uç noktaları arası uzaklık birebir korunuyor) |
| `winding_cls` | fotometrik, çevirme, ±8° döndürme, kırpma (≥ %85) | 90° döndürme, perspektif | 90° döndürme eksenel ↔ halka sınıflarını karıştırır; çevirme sarım yönünü (S/Z) çevirir (kayıtta işaretlenir) |
| `segmentation` | hepsi | — | maske (en yakın komşu) ve poligon noktaları aynı matrisle taşınır; perspektifte `px_scale=None` |

## 7. Eğitim çerçevesi (`training/`)

* `config.TrainConfig`: görev, mimari, epoch, batch, öğrenme oranı, optimizer, weight decay, imgsz, tohum,
  erken durdurma (sabır, metrik, yön), cihaz (auto/cpu/cuda), augmentation politikası, bölme ayarları,
  harici kaynak izin listesi. JSON'a yazılır/okunur; bilinmeyen alan reddedilir.
* `metrics`: karışıklık matrisi (+ KARARSIZ sütunu), sınıf başına precision/recall/F1, makro ortalamalar,
  accuracy, kapsama (coverage), IoU, Dice, MAE, RMSE, bias. Ölçülemeyen tahmin 0 sayılmaz, ayrıca sayılır.
* `history`: epoch geçmişi, `EarlyStopping`, `CheckpointTracker` (last/best), kayıp grafiği (matplotlib
  varsa; yoksa atlanır).
* `registry.ModelRegistry`: `models/<görev>/v001/` … sürümleri; `meta.json` durum geçmişi, model sha256,
  veri özeti, lisans notu. Durumlar **EGITILMEDI → ADAY → DOGRULANDI**. `DOGRULANDI` yalnızca test seti
  tamamen GERÇEK, boş değil, QC hatasız ve numune/oturum bazlı bölünmüşse verilir. `export_for_runtime`
  seçilen sürümü mevcut çalışma zamanı yoluna (`models/yolo_*.onnx` + `.json`) kopyalar.
* Eğitim döngüsü (torch) bu sürümde yok: Aşama 5'te ResNet18/MobileNetV3/U-Net eğiticisi bu parçaları
  kullanacak. Bu ortamda torch kurulu değil.

## 8. Testler

Yeni: `tests/integration/test_analysis_async.py` (3), `tests/unit/test_v11_onnx_runtime.py` (4),
`tests/unit/test_v11_dataset_tools.py` (17), `tests/unit/test_v11_training.py` (8).

## 9. Sınırlar / kalan işler

* Gerçek görüntü, kumpas ölçümü ve kalibrasyon verisi hâlâ yok; QC ve bölme araçları gerçek veriyle
  ilk kez çalıştırıldığında eşikler (min. kenar 480 px, sınıf başına 20 örnek, dHash 4 bit) gözden geçirilmeli.
* Sentetik deneme (90 sargı yaması, 3 sınıf): QC 12,6 s'de bitti; 4 BRAIDED ↔ CROSS_WOUND çifti "yakın kopya"
  çıktı. 8×9 dHash ince doku desenini kaybettiği için dokusu baskın yamalarda yanlış alarm verebiliyor; bu
  yüzden yakın kopya yalnızca BİLGİ, farklı bölümdeyse HATA. Gerçek veride eşik/hash boyutu ayarlanmalı.
* CUDA yolu GPU'suz ortamda yalnızca sağlayıcı seçimi düzeyinde test edildi.
* GUI'ye veri seti/eğitim/model performansı sekmeleri Aşama 7'de eklenecek; şimdilik komut satırı.
