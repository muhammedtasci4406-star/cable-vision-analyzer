# v0.14: arayüz entegrasyonu (Aşama 7)

Bu sürümde v0.11–v0.13'te yazılan kalibrasyon, ovalite, katalog sınırı, eğitim, model kaydı ve anomali
modülleri arayüzden kullanılabilir hâle geldi. Uzun işler (mercek kalibrasyonu, kalite kontrolü, eğitim,
anomali modeli) `interface/task_runner.py` ile arka planda çalışır; pencere donmaz.

Var olan paneller ve iş parçacıkları değiştirilmedi; yeni pencereler eklendi.

## 1. Kalibrasyon sihirbazı

Açma: **Ölçüm → Kalibrasyon…** veya Ölçüm sekmesindeki "Kalibrasyon sihirbazı" düğmesi.
Kayıtlar `results/kalibrasyon/` altındadır (`ic_*.json` mercek, `KAL-*.json` ölçek kaydı).

1. **Mercek (satranç tahtası):** "Canlı kareyi tahta klasörüne ekle" ile 15–25 farklı açıdan kare toplanır
   (görüntü ham olmalı: mercek düzeltmesi açıkken kare eklenmez). "Hesapla" arka planda çalışır; RMS ve
   kapsama gösterilir, sonra `ic_*.json` olarak kaydedilir.
2. **Ölçek (pimler):** Çapı sertifikalı en az 3 pim (önerilen 5+), kablonun konacağı yerde ölçülür.
   "Canlı ölçümden ekle" seçili görünüşle (yan / uç kesit) aynı görünüşte ölçüm ister.
   Mercek kalibrasyonu seçilirse canlı görüntüye **önizleme** olarak düzeltme uygulanır. Bu durumda
   pimlerin düzeltilmiş görüntüde ölçülmesi gerekir. Her pim satırı hangi düzeltmeyle ölçüldüğünü
   saklar; karışık pimlerle kayıt yapılmaz.
3. **Kayıtlar:** Bir kayıt seçilip etkinleştirilir. Ana pencere etkinleştirmeden önce `check_match`
   ile şunları denetler: çözünürlük, kamera kimliği, odak ve zoom.
   - Bunlardan biri farklıysa kayıt etkinleşmez ve mm değeri üretilmez.
   - Kamera özellikleri sonradan değişirse kalibrasyon kendiliğinden devre dışı kalır ve uyarı bandı
     çıkar.

Etkin kayıt olduğu sürece:
- **Ölçek:** Pim regresyonu D = a·D_px + b kullanılır ("PIN_REGRESSION").
- **Durum çubuğu:** Kayıt kimliği ve mercek düzeltmesinin durumu yazar.
- **Hızlı ölçek:** Etkin kaydın üzerine yazamaz. Önce "Ölçeği sil" ile kayıt kapatılmalıdır.

## 2. Canlı mercek düzeltmesi

- **Çalışma şekli:** `calibration/undistort.py` remap tablolarını bir kez hesaplar. Kamera iş
  parçacığı her kareyi düzeltir; önizleme, canlı analiz ve yakalanan kare aynı düzeltilmiş görüntüyü
  kullanır.
- **Çözünürlük farklıysa:** Kare değiştirilmez ve bir kez `UNDISTORT_SIZE_MISMATCH` uyarısı verilir.
- **Kayıtta iz:** Yakalanan karenin meta verisinde `undistortion` alanı (kaynak, boyut, RMS) bulunur.
  Düzeltme yoksa alan `null` olur.

## 3. Biçim ve katalog sınırı paneli

Ölçüm sekmesinin altındadır ve "Beklenen kablo" seçimini izler.

- **Uç kesit:** Canlı elips uydurmasından D_max, D_min, ovalite ve Feret çapları gösterilir. Kesim
  yüzünün kameraya dikliği yazılımca doğrulanamadığı için durum en fazla LOW_CONFIDENCE olur; panel
  bunu yazar.
- **Yan görünüş:** Tek görüntüden ovalite ölçülmez. Kablo kendi ekseni etrafında çevrilip en az 3 açıda
  "Bu açıdaki çapı ekle" ile ölçülür (`ovality_from_rotations`). Açılar düzensizse uyarı verilir.
- **Katalog karşılaştırması:** `catalog.compare` kullanılır.
  - Sonuç UYGUN, UYGUN DEĞİL, BELİRSİZ, SINIR YOK veya ÖLÇÜM YOK olur.
  - Sınırın kaynağı tabloda yazılır.
  - Mevcut HES kayıtları yalnızca yaklaşık değer verdiği için sonuç "Sınır yok" olur.
- **Ölçüm kaydı:** Kaydedilen ölçümün JSON'ına `conformity` alanı eklenir. Bu alan ürün, kararlar,
  biçim ve açıları içerir.

## 4. Model atölyesi

Açma: **Yapay Zekâ → Model atölyesi…**. Klasörler:

| | Konum |
|---|---|
| Veri seti | `results/../dataset` |
| Model kaydı | `models/kayit` |
| Eğitim çıktıları | `results/egitim` |
| Anomali modelleri | `models/anomali` |

- **Veri seti:**
  - Düğmeler: klasör yapısı, manifeste ekleme, numune+oturum bazlı bölme, kalite kontrolü.
  - Mevcut `tools.dataset_qc` fonksiyonları kullanılır.
  - Var olan bölmenin üzerine yazmak için ayrı onay kutusu işaretlenmelidir.
- **Eğitim:**
  - Görev, mimariler, epoch, batch, öğrenme oranı, görüntü boyu ve cihaz seçilir. Cihaz "Otomatik"
    seçilirse CUDA varsa GPU, yoksa CPU kullanılır.
  - Ön-eğitimli ağırlık ve sentetik verinin eğitime katılması isteğe bağlıdır. Test seti her zaman
    yalnızca gerçek görüntülerden oluşur.
  - Komut satırıyla aynı `training/workflow.py` akışı kullanılır.
  - "Durdur" geçerli epoch bitince durdurur ve **durdurulan eğitim kayda eklenmez**.
  - torch kurulu değilse "Eğit" düğmesi kapalıdır ve kurulum komutu yazar.
- **Model kaydı:**
  - Tablo sürüm, mimari, durum, test kaynakları, makro-F1 ve lisans/başlangıç bilgisini gösterir.
  - "Doğrulandı olarak işaretle" gerekçe ister ve `promote_validated` kurallarına tabidir: gerçek ve
    ayrılmış test seti, hatasız QC, numune/oturum bazlı bölme.
  - "Çalışma zamanına ver" yalnızca `winding_cls` içindir.
    - Onay ister ve var olan `models/yolo_winding_cls.onnx` dosyasını `.bak` olarak saklar.
    - Sargı sınıflandırıcısı yeniden yüklenir.
    - ADAY model verildiğinde "doğrulanmadı" uyarısı gösterilir.
- **Anomali:**
  - "Normal modeli kur" PatchCore-lite modelini yalnızca kusursuz görüntülerle kurar (varsayılan
    `dataset/defects/normal`).
  - Görüntülerin dörtte biri eşik için ayrılır.
  - "Yakalanan karede anormal bölgeleri göster" ısı haritasını Yakalanan kare sekmesinde gösterir.
  - Çıktı yalnızca "anormal bölge"dir; kusur türü belirtilmez. Karar düşük güvenli olarak etiketlenir.

## Testler

| Dosya | Test sayısı | Kapsam |
|---|---|---|
| `tests/integration/test_v14_calibration_ui.py` | 5 | Sihirbaz, etkinleştirme, uyumsuzluk, önizleme, boyut uyarısı |
| `tests/integration/test_v14_conformity_ui.py` | 3 | Yan görünüş, döndürerek ovalite, uç kesit, ana pencere bağlantısı |
| `tests/integration/test_v14_model_workshop.py` | 5 | QC, eğitim, kayıt, doğrulama kuralı, dışa aktarım, durdurma, anomali |

Testlerdeki pimler, ürünler ve görüntüler test verisidir; gerçek ölçüm veya doğruluk iddiası yoktur.

## Bilinen sınırlar

- **Pim regresyonu sabiti b:** Ovalite yüzdesi elips eksenlerinin piksel oranından hesaplanır.
  Regresyonun sabit terimi b sıfır değilse mm cinsinden oran küçük ölçüde farklıdır. Dikliği
  doğrulanmış fikstürle ölçüm yapılınca yeniden değerlendirilmeli.
- **Sargı ve kesit analizi:** Hâlâ yalnızca mm_per_px (a) kullanıyor; b uygulanmıyor. Bu v0.12'den
  kalan bir sınırdır.
- **Dik fikstür:** Arayüzde "dik fikstür doğrulandı" seçeneği yok; uç kesit ovalitesi LOW_CONFIDENCE kalır.
- **Anomali sonucu:** Ölçüm kaydına yazılmıyor; yalnızca görüntü üzerinde gösteriliyor.
- **Windows:** Gerçek Windows ve gerçek kamera ile denenmedi.
