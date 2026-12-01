# v0.10 — YOLO11 tabanlı yapay zekâ ve uçtan uca simülasyon

İstek (01.12.2026): "sistemi YOLO sistemi üzerine çıkar, mevcut öğrenilmiş yapay zekâyı bir üst modele
geçir, sistemleri yüksek doğrulukta çalıştır ve bir simülasyon hazırla: kablo kameraya okutulup kablonun
analizini yapsın."

> **Bu sürümdeki bütün başarım sayıları SENTETİK / SİMÜLASYON sonuçlarıdır.** Modeller ve analiz hattı
> gerçek bir kablo fotoğrafıyla doğrulanmadı. Gerçek doğruluk yalnızca referans cihazlarla (mikrometre,
> kalibre pim) yapılacak Faz 2 doğrulamasıyla belirlenir.

## 1. Ne değişti (özet)

| Konu | v0.9 | v0.10 |
|---|---|---|
| Öğrenilmiş model | ≈0,5 M parametreli, tek sınıflı, kendi yazdığımız dedektör ("yuvarlak nesne") | **YOLO11n-seg** (Ultralytics, ≈2,8 M parametre, COCO ön eğitimli, 3 sınıf, **maske**) + **YOLO11n-cls** (sargı türü, 6 sınıf) |
| Sınıflar | yuvarlak nesne | `kablo_yan` (yan görünüş gövdesi), `kablo_uc` (kesit dış kılıfı), `damar`; sargı: `PLAIN`, `SPIRAL`, `PARALLEL_AXIAL`, `PARALLEL_RING`, `CROSS_WOUND`, `BRAIDED` |
| Yan görünüş | AI kabloyu bulamıyordu (negatif örnekti) | maske → kablo merkezi, eksen açısı, yaklaşık çap → sargı analizine konum |
| Çalıştırma | OpenCV dnn | onnxruntime varsa o, yoksa OpenCV dnn (torch/ultralytics gerekmez) |
| Simülasyon | yok | sanal kamera + sanal kablo + gerçek analiz hattı + gerçek/ölçülen karşılaştırma + PDF + toplu tarama + canlı sanal kamera |

Görev ayrımı değişmedi: **YOLO yalnızca nerede/ne olduğunu önerir; mm değeri her zaman klasik alt-piksel
kenar ölçümünden gelir.** Sınıflandırıcı skoru kalibre edilmemiş model skorudur, olasılık değildir.

## 2. "Mevcut yapay zekâyı üst modele geçirme" nasıl yapıldı

v0.9 modelinin ağırlıkları YOLO mimarisine birebir aktarılamaz (katman yapıları farklı). Bunun yerine:

1. **Transfer öğrenme:** YOLO11n-seg ve YOLO11n-cls, COCO / ImageNet üzerinde ön eğitilmiş ağırlıklardan
   başlatıldı (genel kenar/doku bilgisi hazır gelir).
2. **Bilgi aktarımı veri üzerinden:** v0.9'un sentetik sahne üreticileri (uç kesit, gerçekçi çok damarlı
   kesit, sargı yüzeyi) yeni simülasyon modülünün içine alındı ve genişletildi (renkli kılıf, tel malzemesi,
   arka/ön ışık, perspektif, mercek bozulması, JPEG, kenar kararması, hareket, yanıltıcı nesneler, %15 gri
   kare). YOLO bu genişletilmiş veriyle eğitildi.
3. v0.9 dedektörü silinmedi: kablo dışı yuvarlak nesneler (yüzük, pim) için **yardımcı** aday kaynağı
   olarak YOLO'nun yanında çalışır (`ai/yolo_runtime.CombinedProposer`).

Daha büyük model (`yolo11s-seg`, ≈10 M parametre) aynı araçla eğitilebilir; CPU'da yaklaşık 3 kat yavaştır
(bkz. §6).

## 3. Eğitim ve sentetik doğrulama sonuçları

Eğitim: bu geliştirme ortamında **yalnızca CPU** (4 çekirdek). Veri tamamen sentetik.

### 3.1 Sargı sınıflandırıcı (YOLO11n-cls, 224 px)

* Veri: sınıf başına 700 eğitim + 120 doğrulama yaması (toplam 4 920), kablo ekseni yatay olacak şekilde
  düzleştirilmiş yüzey; konum/çap/açı tahmini hataları (±%8 çap, ±3°) bilerek eklendi.
* 12 tur, 17,5 dk. **Sentetik doğrulama top-1: %96,5** (top-5 %99,7).
* Ayrı tohumlarla 90 yamalık ek kontrol: %97,8 (onnxruntime ve OpenCV dnn aynı sonuç). Karışanlar:
  spiral→çapraz (1), eksenel→çapraz (1).

### 3.2 Kablo segmentasyonu (YOLO11n-seg, 416 px)

* Veri: 4 000 eğitim + 500 doğrulama sentetik sahne (yan görünüş, uç kesit, %6 kablosuz sahne, dikkat
  dağıtıcı nesneler, %15 gri tonlu). Sınıflar: `kablo_yan`, `kablo_uc`, `damar`.
* COCO ön eğitimli `yolo11n-seg.pt`'den başlandı; 8 tur, ≈70 dk (CPU).
* **Sentetik doğrulama:** kutu mAP50 0,9997, kutu mAP50-95 0,956; maske mAP50 0,944, maske mAP50-95 0,697.
* Sınıf başına maske mAP50-95: `kablo_yan` 0,989, `damar` 0,840, `kablo_uc` 0,262.
* `kablo_uc` maskesi zayıf (damarlarla örtüşme); uygulama bu sınıfın yalnızca **kutusunu** aday olarak
  kullanır, çap yine klasik ölçümden gelir.

### 3.3 v0.9 dedektörü ile karşılaştırma (aynı sahneler)

Her set 150 sahne, `python -m tools.compare_detectors`. (Sentetik; gerçek kamera başarımı değildir.)

| Set | Dedektör | Bulma (recall) | Kesinlik (precision) | Süre/kare (CPU) |
|---|---|---|---|---|
| A: v0.9'un kendi üreticisi | v0.9 | %100 | %94,9 (8 yanlış) | 5,6 ms |
| A: v0.9'un kendi üreticisi | YOLO11n-seg | %100 | %100 | 30,8 ms |
| B: simülasyon uç kesitleri | v0.9 | %100 | %74,3 (52 yanlış) | — |
| B: simülasyon uç kesitleri | YOLO11n-seg | %100 | %100 | 29,4 ms |
| B: simülasyon yan görünüşleri | YOLO11n-seg (`kablo_yan`) | %100 | — | — |

v0.9'da yan görünüş sınıfı yoktu. YOLO daha yavaştır (≈30 ms) ama canlı akışta her karede değil, aday
üretimi için kullanılır; v0.9 dedektörü `CombinedProposer` içinde yardımcı olarak kaldı.

## 4. Simülasyon

### 4.1 Model

* **Sanal kamera** (`simulation/virtual_camera.py`): iğne deliği geometrisi (f = 3,6 mm, piksel 3 µm →
  1280 px'te yatay görüş ≈56°), `px/mm = f_px / Z`. Odak dışı bulanıklık, radyal bozulma (k1), kenar
  kararması, pozlama, atış + okuma gürültüsü, MJPEG/JPEG, hareket bulanıklığı. Ön ayarlar: web kamerası
  720p/1080p, bulanık dizüstü kamerası, ideal kamera. Belirli bir ürünün ölçülmüş değerleri değildir.
* **Yan görünüş perspektifi:** silindir, teğet ışınlar yüzünden eksen düzlemindeki ölçeğe göre
  `1/√(1−(R/Z)²)` kat geniş görünür. Simülasyon bunu bilerek korur (Z = 61 mm, D = 12 mm → +%0,49).
* **Sanal kablo** (`simulation/cable_model.py`): mm cinsinden dış çap, sargı türü/açısı/tel sayısı/tel
  oranı/malzeme, kılıf rengi, damar sayısı/çapları, boru iç çapı. Hazır 10 örnek **simülasyon girdisidir,
  katalog verisi değildir**.
* **Işık:** şartname v1.0'a uygun olarak yan görünüşte varsayılan "arka + ön": aynı pozda arka ışıklı kare
  (çap, siluet) ve ön ışıklı kare (sargı). "Yalnızca ön ışık" zor durum olarak seçilebilir.
* **Kameraya gösterme:** `simulation/live_scene.py` kabloyu kadraja sokar (yan görünüşte yukarıdan iner, uç
  kesitte sağdan gelir), durdurur; "elde tutuluyor" seçilirse küçük titreme ekler. Hareket sırasında hareket
  bulanıklığı uygulanır.

### 4.2 Analiz hattı

Simülasyon, uygulamanın canlı görüntüde kullandığı fonksiyonların **aynısını** çalıştırır: `LiveLocator`
(dış/iç çap), `analyze_winding` (sargı), `analyze_cross_section` (damarlar), YOLO11 (konum + sargı türü
önerisi). Ölçek sanal kameradan bilinir (`SIMULATION_IDEAL`, Faz 2 kalibrasyonunun kusursuz hâli);
"Kalibrasyon hatası %" ile bilerek hata eklenebilir. Her satır: gerçek (girdi), ölçülen, hata, hedef
(±0,1 mm veya ±%1; açı için ±1° varsayımı), durum kodu. Ölçülemeyen değer "—" (None), asla 0.

### 4.3 Hazır kablolarla sonuç (720p sanal web kamerası, kablo kadrajın ≈1/3'ü)

Tam çıktı: `python -m tools.simulate --hepsi --pdf out.pdf` (PDF'in her sayfasında SİMÜLASYON bandı var).

| Hazır kablo | Dış çap hatası | Sargı / damar | YOLO |
|---|---|---|---|
| Düz kılıf Ø6, arka ışık | +%0,17 ✔ | — | kablo_yan ✔ |
| Düz kılıf Ø6, yalnızca ön ışık (zor) | −%28,4 ✘ (4,29 mm) | kural "eksenel" ✘ | PLAIN ✔ |
| Spiral Ø12, α=30°, 24 tel | +%0,56 ✔ | spiral ✔, α 30,000°, 24 tel ✔ | SPIRAL ✔ |
| Örgü Ø8, α=35° | +%0,41 ✔ | örgü ✔, α 35,001°, 24 tel ✔ | BRAIDED ✔ |
| Çapraz Ø15, α=40°, 30 tel | +%0,56 ✔ | çapraz ✔, α 40,000°, 30 tel ✔ | CROSS_WOUND ✔ |
| Eksenel paralel Ø10, 36 tel | +%0,56 ✔ | eksenel ✔, 36 tel ✔ | PARALLEL_AXIAL ✔ |
| Halka Ø10 | +%0,55 ✔ | halka ✔, α 89,996° | PARALLEL_RING ✔ |
| 3 damar Ø9,8 | −%0,01 ✔ | 3/3 damar, renkler ✔, damar Ø +%0,3 | kablo_uc, 3 damar ✔ |
| 5 damar Ø14 | +%0,02 ✔ | 5/5 damar, renkler ✔, damar Ø −%0,2 | kablo_uc, 5 damar ✔ |
| Hortum Ø12 / iç Ø8 (beyaz kılıf) | +%0,01 ✔ | iç çap −%0,03 ✔ | kablo_uc ✔ |

Notlar:
* Yan görünüşte kalan +%0,4–0,6, bölüm 4.1'deki fiziksel perspektif etkisidir (Faz 2 pim regresyonu sabit
  mesafede bunun çoğunu alır, tamamını değil).
* **Tel arası boşluk** her durumda +%40–100 sapmalı; hedef dışı sayılmalı, şimdilik yalnızca bilgi amaçlı.
* 3 damarlı kesitte **kesit modülünün kendi dış çapı** 8,08 mm (gerçek 9,8) buldu; asıl dış çap satırı
  (canlı dedektör) doğru. Raporlanan dış çap canlı dedektörden gelir.
* Hortum hazır örneği beyaz kılıfa çevrildi; gri/turuncu kılıf gri zeminde hâlâ başarısız (bölüm 5, madde 3).

### 4.4 Toplu tarama (rastgele sanal kablolar)

60 rastgele sanal kablo (kamera, mesafe, çap, sargı, renk, ışık rastgele), YOLO açık,
`python -m tools.simulate --tarama 60`.

| Büyüklük | Hedef içinde | Not |
|---|---|---|
| Dış çap | 54/59 | MAE 0,176 mm; 1 sahnede ölçülemedi (—) |
| Sargı açısı α | 21/21 | MAE 0,004° |
| Dik periyot | 21/21 | MAE 0,003 mm |
| Tel sayısı | 18/18 | |
| Sargı türü (kural) | 19/21 | düz kılıflarda hatalı |
| Sargı türü (YOLO11n-cls) | 29/29 | düz kılıflar dahil |
| YOLO kablo tespiti | 55/60 | |
| Damar sayısı (klasik) | 19/26 | <1,3 mm küçük damarlar güvenilmez |
| Damar sayısı (YOLO önerisi) | 19/26 | |
| Damar çapı | 20/21 | |
| İletken çapı | 18/19 | |
| İç çap (boru) | 3/3 | |

Bunlar **simülasyon** sonuçlarıdır; gerçek kamera, ışık ve kabloyla doğrulama Faz 2 kalibrasyonu ve
etiketli gerçek karelerle yapılmalıdır.

## 5. Simülasyonun bulduğu ve düzeltilen hatalar

1. **Ön ışıkta sargının yeri yanlış bulunuyordu.** Sargı modülünün kendi bant bulucusu ön ışıklı, zemine
   yakın parlaklıkta kabloda kenarları kaçırıyordu: çapraz sargıda α = 0,05° (gerçek 40°), spiralde 14,9°
   (gerçek 30°). Kablo konumu (merkez, eksen, çap) aynı pozdaki arka ışıklı karenin klasik ölçümünden veya
   YOLO maskesinden verilince α hatası ≤ 0,01°, tel sayısı doğru (5/5 hazır sargılı kablo).
   Uygulamada: Analiz sekmesi → Sargı analizi artık YOLO maskesini kullanır (model varsa).
2. **Sargılı kablonun dış çapı ön ışıklı karede %18–28 yanlıştı** (yüzey deseni kenar sanılıyor). Çözüm
   şartnamedeki gibi: çap arka ışıklı kareden. Simülasyonda arka ışıkla hata +%0,4–0,6 (çoğu fiziksel
   perspektif etkisi).
3. **Hortum/boru kesitinde iç çap dış çap sanılıyordu** (koyu delik güçlü kenar, açık renkli kılıfın zemine
   karşı kenarı zayıf; zayıf dış kenar eş merkezli sayılmıyordu). Canlı dedektörde, tam çevrili ya da
   aday üreticisinin de gördüğü zayıf dış çember artık dış kenar sayılır; deliği kendi iç kenarı olan nesne
   birincil yapılır. Sonuç: beyaz/mavi kılıfta dış 12,00 / iç 8,00 mm. **Gri ve turuncu kılıfta, gri zeminde
   hâlâ başarısız** (kılıf–zemin farkı ≈ 30 gri düzey, kenarın ancak %55'i görünüyor) → koyu zemin önerilir.
   Bu gevşetme yalnızca canlı yuvarlak nesne dedektöründe açık; damar ölçümünde kapalı (komşu damar dış
   çember sanılmasın; ilk denemede bir kesit testi bunu yakaladı).
4. **Düz (sargısız) kılıf "eksenel paralel sargı" sanılıyordu** (7/7). Silindir gölgelemesi artığının
   alçak geçiren sınırdaki sahte tepesi artık sargı sayılmıyor (2/7 düzeldi). Kalanlarda parlama şeridi
   periyodik desen gibi görünüyor: **kural tabanlı sınıflandırıcının bilinen zayıflığı**. YOLO11-cls'in
   `PLAIN` sınıfı bunu ayırıyor; Analiz sekmesi ikisi uyuşmadığında uyarı yazar.

## 6. Kullanım

* **Simülasyon penceresi:** menü **Simülasyon → Simülasyon penceresi…** Hazır kablo seçin veya
  parametreleri değiştirin → **▶ Kabloyu kameraya göster ve analiz et**. Kablo sanal kameranın kadrajına
  girer, durur; analiz arka planda çalışır; tablo gerçek/ölçülen/hata/hedef gösterir. **PDF rapor…** son
  10 simülasyonu rapora yazar. **Toplu doğruluk taraması** N rastgele kabloyla istatistik verir.
* **Canlı sanal kamera:** `python main.py --sim-camera` — her hazır sanal kablo bir kamera indeksidir;
  uygulamanın canlı analizi (F5), YOLO aday önerici ve yakalama bu kamerayla gerçek kameradaki gibi çalışır.
* **Komut satırı:**
  ```bat
  python -m tools.simulate --liste
  python -m tools.simulate --hepsi --pdf simulasyon.pdf
  python -m tools.simulate --tarama 60 --json tarama.json
  python -m tools.compare_detectors --n 150
  ```
* **YOLO'yu yeniden eğitmek** (yalnızca eğitim için torch + ultralytics gerekir):
  ```bat
  pip install torch ultralytics onnx
  pip uninstall -y opencv-python & pip install --force-reinstall --no-deps opencv-python-headless
  python -m tools.train_yolo --uret --seg --cls --builtin          :: pakettekini yeniden üretir
  python -m tools.train_yolo --seg --model yolo11s-seg.pt --epochs 30 :: daha büyük model → models\
  python -m tools.train_yolo --seg --ek-veri dataset\yolo_seg_gercek  :: kendi gerçek karelerinizle
  ```
  Ultralytics, GUI'li `opencv-python` paketini çeker; PyQt5 ile çakışmaması için ikinci satır şarttır.
  `models\yolo_cable_seg.onnx` / `models\yolo_winding_cls.onnx` varsa yerleşik modellerin önüne geçer.

## 7. Lisans notu (önemli)

Ultralytics YOLO **AGPL-3.0** lisanslıdır; YOLO11 ağırlıkları da bu lisansla gelir. Uygulama kapalı kaynak
olarak dağıtılacak/satılacaksa Ultralytics kurumsal lisansı gerekir (çelişki listesindeki E-15 PyQt5
lisans sorusuyla birlikte karara bağlanmalı). Çalışma zamanı ultralytics paketini kullanmaz, ama ONNX'e
aktarılmış ağırlıklar yine YOLO11 türevidir.

## 8. Bilinen sınırlar

* Modeller gerçek kablo görmedi. Gerçek webcam görüntüsünde (yansıma, toz, farklı zemin, kılıf baskısı)
  başarım daha düşük olabilir. Gerçek kareleri etiketleyip `--ek-veri` ile yeniden eğitmek gerekir.
* Simülasyon hatası ≠ gerçek ölçüm belirsizliği: sanal kamera ideal kalibrasyonla çalışır; gerçek
  sistemde ölçek, mesafe değişimi, kenar yanlılığı ve mercek bozulması belirsizlik bütçesine girer.
* Yan görünüşte perspektif yanlılığı (`1/√(1−(R/Z)²)`) sabit mesafede çapla karesel değişir; tek doğrulu
  pim regresyonu (D = a·Dpx + b) bunu tam yok etmez. Faz 2'de ya mesafe büyütülmeli (Z/R ≥ 20 → < %0,13) ya
  da telesentrik mercek / perspektif düzeltmesi kullanılmalı.
* Tel arası boşluk ölçümü bulanıklığa çok duyarlıdır (yuvarlak telin kenarı koyu görünür): simülasyonda
  boşluk sistematik olarak %40–100 büyük ölçüldü. Hedef kontrolüne alınmadı.
* Küçük kesitlerde (dış çap < 5 mm, damar < 1,3 mm, ≈ 25 px) damar sayısı güvenilmez → kamerayı yaklaştırın.
* İki damarlı kesitte dış kılıf bazen damar zarfı sanılıyor (rastgele taramada 1 örnek).
