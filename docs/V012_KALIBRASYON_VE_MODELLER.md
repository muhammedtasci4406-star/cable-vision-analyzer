# v0.12 — Aşama 5: kalibrasyon, ovalite, sargı kararı, sınıflandırıcı ve anomali altyapısı

**Önemli:** Bu sürümde gerçek kamera, gerçek kablo veya gerçek kalibrasyon tahtası kullanılmadı. Tüm testler
sentetik verilerle yapıldı ve yalnızca yazılımın doğru hesapladığını gösterir. Gerçek ölçüm doğruluğu
kullanıcının numuneleri, kumpas / pim seti ve basılı satranç tahtasıyla ayrıca doğrulanmalıdır.
Hiçbir model eğitilip pakete eklenmedi.

## 1. Kalibrasyon (`calibration/`)

| Dosya | İşlev |
|---|---|
| `intrinsics.py` | Satranç tahtası ile iç parametre (K) ve mercek bozulması (OpenCV `calibrateCamera`). Kalite: RMS < 0,5 px İYİ, ≤ 1,0 px KABUL, üstü RED; tahta kapsaması < %50 uyarı. `undistort_image`, `undistort_points`. |
| `scale.py` | Pim regresyonu `D_mm = a·D_px + b` (en az 3 farklı çaplı pim, önerilen 5+). Parametre kovaryansı, pim sertifika belirsizliği, aralık dışı (ekstrapolasyon) uyarısı. |
| `budget.py` | GUM belirsizlik bütçesi. Hesaplanmamış bileşen 0 sayılmaz, "eksik" olarak raporlanır. U = 2·u_c. Yan görünüş perspektif sınırı `D·(1/√(1−(R/Z)²) − 1)`. |
| `record.py` | Kalibrasyon kaydı (JSON): görünüş, kamera, çözünürlük, odak, regresyon, iç parametre, mesafe, operatör, referans alet. `check_match`: çözünürlük / kamera / odak / görünüş farklıysa `CALIBRATION_MISMATCH` (mm üretilmez). |

`ScaleCalibration` (canlı ölçüm) iki alan kazandı: `offset_mm` ve `regression`. Regresyonlu ölçekte
belirsizliğe regresyon parametreleri de katılır ve kalibrasyon aralığı dışındaki ölçüm `LOW_CONFIDENCE` olur.
Eski hızlı ölçek (tek referans) davranışı değişmedi.

**Bilinen sınır:** sargı adımı ve kesit analizleri hâlâ yalnızca `mm_per_px` (eğim `a`) kullanır; regresyonun
sabit terimi `b` bu modüllerde uygulanmaz. Adım ve aralık gibi farklarda `b` zaten sadeleşir; kesit
çaplarında küçük bir sapma kalabilir (Aşama 6/7'de ele alınacak).

Komut satırı (arayüz sekmesi Aşama 7'de):

```bat
python -m tools.calibrate ic tahta\ --desen 9x6 --kare 20.0 --cikti kalibrasyon\ic.json
python -m tools.calibrate pim pimler.csv --gorunus SIDE --genislik 1280 --yukseklik 720 --odak 30 ^
       --mesafe 150 --alet "pim seti, sertifika no ..." --ic kalibrasyon\ic.json --klasor kalibrasyon
```

`pimler.csv`: `ref_mm;olculen_px;u_ref_mm` (her pim birden çok kez ölçülebilir).

Sentetik test (`tests/unit/test_v12_calibration.py`): bilinen K (f = 600 px) ve fıçı bozulmasıyla
(k1 = −0,18) çizilen 14 tahta görüntüsünden RMS 0,09 px, odak uzaklığı ≈ %1 sapmayla bulundu. Odak uzaklığı
640×480'de bozulma katsayılarıyla ilişkili olduğundan asıl ölçüt düzeltme sonrası doğrusallıktır: düz
çizgilerin sapması 3,7 px'ten 0,08 px'e indi.

## 2. Ovalite ve biçim (`diameter/shape.py`)

* Uç kesit: kenar noktalarına elips → D_max, D_min, D_mean, ovalite (D_max − D_min) ve
  % ovalite ((D_max − D_min) / D_mean). Feret çapları (elips varsayımı yok) ve daireden tepe-tepe sapma.
  Bu tanımlar programındır; bir standarda uygunluk iddia edilmez.
* Kesim yüzünün kameraya dikliği doğrulanmadıkça (`face_perpendicular=True`) sonuç `LOW_CONFIDENCE`:
  eğik bakış daireyi elipse çevirir ve görüntüden ayırt edilemez.
* Yan görünüş: tek görüntüden ovalite `NOT_APPLICABLE`; boyuna çap değişimi raporlanır. Ovalite için kablo
  kendi ekseni etrafında ≥ 3 açıda ölçülür → `ovality_from_rotations`.
* Fark değerleri yalnızca eğimle (`a`) mm'ye çevrilir; yüzde ölçekten bağımsızdır.
* `LiveDiameterResult.shape` ve `as_dict()["shape"]` yeni alan. Hesap hatası canlı ölçümü bozmaz (loglanır).

## 3. Sargı sınıfları ve BELİRSİZ kararı

* `WindingClass` + `TWISTED_PAIR`, `CONCENTRIC`, `FOIL_SHIELD` (eski değerler aynı). Klasik FFT
  sınıflandırıcı bu sınıfları üretmez; yalnızca bu sınıflarla eğitilmiş bir model önerebilir.
* `winding/decision.py`: en yüksek skor < eşik (0,60) **veya** ilk iki skor farkı < 0,15 → `UNKNOWN`
  (`LOW_CONFIDENCE`). `PLAIN` → etiket yok, `NOT_VISIBLE`. Doğrulanmamış modelde sonuç en fazla
  `LOW_CONFIDENCE`. Eşikler başlangıç değeridir; `choose_threshold` gerçek doğrulama setinde kabul edilen
  hata oranına göre eşik seçer.
* `ai.yolo_runtime.winding_assist` artık `decision` alanı döndürür; kararsızsa not "BELİRSİZ" der.

## 4. Sınıflandırıcı eğitimi ve karşılaştırma (`training/classifier.py`)

* torchvision `resnet18`, `mobilenet_v3_small`, `mobilenet_v3_large`. Ön-eğitimli ağırlık yalnızca açıkça
  istenirse (`--onegitimli` indirir; veya yerel .pth). Bu ortamdan ağırlık indirilemediği için testler
  rastgele başlangıçla yapıldı.
* ONNX dışa aktarımında ImageNet normalizasyonu ve softmax grafiğin içindedir; giriş mevcut YOLO
  sınıflandırıcıyla aynıdır (RGB 0–1). `ModelRegistry.export_for_runtime` ile uygulamaya verilebilir.
* Erken durdurma doğrulama (yoksa eğitim kaybı) üzerinden; TEST bölümü yalnızca en sonda bir kez kullanılır.
* `items_from_dataset`: test yalnızca GERÇEK; sentetik yalnızca eğitimde; harici yalnızca `--harici` ile
  izin verilen URL önekinde. Atılan satırlar sayılır ve raporlanır.
* Karşılaştırma: aynı veri, tohum ve epoch bütçesi; doğruluk, makro-F1, parametre sayısı, CPU gecikmesi,
  ONNX boyutu → `karsilastirma.json`.

```bat
python -m tools.train_classifier dataset --gorev winding_cls --mimari resnet18,mobilenet_v3_small --epoch 30 ^
       --cikti egitim\k01 --kaydet models\kayit
```

YOLO11n-cls karşılaştırması bu araca bağlanmadı: Ultralytics ayrı (AGPL) bir eğitim yoludur
(`tools/train_yolo.py`); aynı test bölümüyle değerlendirilip sonuç tabloya elle eklenebilir.

## 5. PatchCore-lite anomali tespiti (`ai/anomaly.py`)

* Yalnızca normal görüntülerle kurulur; yama öznitelikleri → coreset bellek bankası → en yakın komşu
  uzaklığı. Çıktı yalnızca **"anormal bölge"**: kusur türü adlandırılmaz.
* Öznitelik çıkarıcı: `HandcraftedExtractor` (OpenCV, torch gerekmez) veya `TorchvisionExtractor`
  (ResNet/WideResNet layer2+layer3; anlamlı sonuç için ImageNet ağırlıkları gerekir).
* Eşik, eğitimde kullanılmamış normal görüntülerden (`calibrate_threshold`). Eşik yoksa karar verilmez.
* Sentetik deneme (eğik çizgili doku, 12 normal ile kurulum, 6 normal ile eşik, 8 tekrar): parlak lekeli
  görüntülerin 8/8'i işaretlendi ve ısı haritası tepesi 8/8 lekede; ancak 80 normal görüntünün **12'si
  (%15) yanlış alarm** verdi. Eşik için 6 normal görüntü azdır; gerçek kullanımda en az 50–100 normal
  doğrulama görüntüsü önerilir. Bu sayılar sentetik dokuya özgüdür.

## 6. Test

`tests/unit/test_v12_calibration.py` (9), `test_v12_shape.py` (6), `test_v12_winding_decision.py` (7),
`test_v12_classifier.py` (4, torch yoksa atlanır), `test_v12_anomaly.py` (4).
