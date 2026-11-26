# Faz Bazlı Test Planı

**Sürüm:** 1.0 — 26.11.2026
**Dayanak:** Şartname v1.0 Bölüm 11 ve 12

## Genel kurallar

* Dört test grubu: **B** birim, **S** sentetik görüntü, **G** gerçek numune, **M** referans cihazla metrolojik karşılaştırma.
* `tests/unit` ve `tests/integration` her commit'te çalışır, donanım gerektirmez.
* `tests/hardware` yalnızca `pytest --run-hardware` ile kullanıcının bilgisayarında çalışır; elle müdahale gerektirenler ayrıca `--manual` ister.
* Sentetik testlerde gerçek değer (çap, açı, adım) **bilinir**; algoritma hatası doğrudan ölçülür.
* Bir faz, tüm B/S testleri geçmeden ve kullanıcı G/M testlerini onaylamadan kapanmaz.
* Kabul eşiklerinde [VARSAYIM] yazanlar kamera ve düzenek bilinince kesinleşecek; doğrulanmadan başarı olarak raporlanmaz.
* Sınıflandırma verisi numune kimliğine göre bölünür; aynı fiziksel numunenin görüntüleri hem eğitimde hem testte bulunamaz (test ile zorlanır).

Hata tanımları: E_abs = |D_ölçülen − D_referans|, E_rel = E_abs / D_referans × 100.

---

## Faz 1 — Kamera prototipi ✅ (B/S tamam, G bekliyor)

| Grup | Test | Kabul ölçütü |
|---|---|---|
| B | Durum kodları, `MeasuredValue` kuralları (None≠0, mm için kalibrasyon kimliği) | Tümü geçer |
| B | Unicode yol + kayıpsız PNG geri okuma | Piksel piksel eşit |
| B | `CameraManager` sahte kamera ile: tarama, açma, kapama, kopma, özellik destek durumu, ayar doğrulama | Tümü geçer |
| B | QThread: hiçbir kamera çağrısı GUI iş parçacığında çalışmaz | Tümü geçer |
| B | Arayüz uçtan uca (ekransız) | Tümü geçer |
| G | `tools/camera_probe.py` raporu | Kamera bulunur, rapor üretilir |
| G | 90 kare okuma | ≥ 30 kare; FPS kaydedilir (eşik yok) |
| G | USB çıkarma | Uyarı ≤ 5 s, uygulama donmaz, yeniden açılabilir |
| G | 30 dk sürekli önizleme | Bellek artışı yok, kare kaybı günlüğü |

## Faz 2 — Kalibrasyon

| Grup | Test | Kabul ölçütü |
|---|---|---|
| S | Bilinen K, bozulma katsayılarıyla üretilmiş satranç tahtası görüntüleri | Yeniden projeksiyon hatası < 0,1 px; K parametreleri %1 içinde |
| S | Bilinen ölçekte sentetik pim silüetleri, D_mm = a·D_px + b | a, b gerçek değerin belirsizlik aralığında |
| S | V-yuva eksen yüksekliği etkisi (E-03) eklenmiş sentetik veri | Artık analizi eğriliği yakalar |
| B | Kalibrasyon parmak izi: çözünürlük/odak/pozlama değişince `CALIBRATION_MISMATCH` | Tümü geçer |
| B | Kalibrasyon yokken mm üretilemez | Tümü geçer |
| G | Gerçek satranç tahtası, ≥ 15 poz | Yeniden projeksiyon RMS < 0,5 px [VARSAYIM] |
| M | Sertifikalı pimler (3, 8, 15, 25 mm), her biri 10 yeniden yerleştirme | Pim regresyon artıkları ve tekrarlanabilirlik raporlanır |
| G | MJPG ve YUY2 kenar genişliği karşılaştırması (E-02) | Karar için ölçüm raporu |

## Faz 3 — Görüntü kalitesi ve segmentasyon

| Grup | Test | Kabul ölçütü |
|---|---|---|
| S | Bilinen Gauss bulanıklığı, gürültü, pozlama ile bozulmuş görüntüler | Kalite metrikleri monoton; eşik altında `QUALITY_FAILED` |
| S | Farklı açılarda, farklı arka planda sentetik kablolar | Eksen açısı hatası < 0,2°; maske IoU > 0,98 |
| S | Görüntüde kablo yok / iki kablo / kenara değen kablo | `CABLE_NOT_FOUND` / kullanıcı seçimi / uyarı |
| G | Siyah, beyaz, şeffaf, parlak, örgülü numuneler (SORU-8) | Her yüzey için başarı/başarısızlık tablosu |

## Faz 4 — Dış çap

| Grup | Test | Kabul ölçütü |
|---|---|---|
| S | Alt-piksel kenar: bilinen kenar konumu, bulanıklık σ, gürültü | Kenar yanlılığı < 0,05 px, standart sapma raporlanır |
| S | Bilinen çapta sentetik silindir (2–30 mm eşdeğeri), eğim, gürültü | Çap hatası < 0,1 px (gürültüsüz), belirsizlik kapsama oranı ≈ %95 |
| S | Örgülü yüzey simülasyonu | Ortalama/medyan/min/maks/zarf/σ ayrı ve tutarlı |
| B | Ölçülemeyen kesitler `None`, aykırı değer ayıklama | Tümü geçer |
| M | Referans protokolü: 3 konum × 0°/90°, mikrometre/kumpas | E_abs, E_rel, tekrarlanabilirlik raporu; hedef ±0,1 mm veya ±%1 ile **karşılaştırma** |
| G | Aynı numune 10 kez yeniden yerleştirme | Tekrarlanabilirlik standart sapması raporlanır |

## Faz 5 — İç çap

| Grup | Test | Kabul ölçütü |
|---|---|---|
| S | Bilinen iç/dış çaplı halka kesitleri, eliptiklik, eğik kesim | D_eq ve büyük eksen hatası < 0,2 px; dairesellik doğru |
| S | İç sınır görünmeyen kesit | `None` + `NOT_VISIBLE` (asla tahmin yok) |
| M | Kesit numuneleri, iç çap mastarı veya ölçüm mikroskobu ile | E_abs raporu |

## Faz 6 — Sargı geometrisi

| Grup | Test | Kabul ölçütü |
|---|---|---|
| S | Helis modelinden üretilmiş görüntüler: α, P, n, S/Z bilinen | α hatası < 0,5°, p hatası < %1 [VARSAYIM] |
| S | Ayna görüntüsü | S ve Z yer değiştirir |
| S | n bilinmeyen çok telli sarım | P raporlanmaz veya "tahmini n" işaretli |
| S | Çapraz sarım: iki aile | İki ayrı (α, p) |
| G/M | Adımı bilinen numuneler (cetvel/mikroskopla ölçülmüş) | Hata raporu |

## Faz 7 — Sargı sınıflandırma

| Grup | Test | Kabul ölçütü |
|---|---|---|
| B | Numune kimliğine göre veri bölme | Eğitim/test kesişimi boş |
| S | Sentetik her sınıf + belirsiz örnekler | Belirsizlerde `UNKNOWN` (reddetme çalışıyor) |
| G | Sınıf başına ≥ 10 fiziksel numune, numune bazlı çapraz doğrulama | Karışıklık matrisi; doğrulanana kadar etiket `LOW_CONFIDENCE` |
| B | Kural skoru `RULE_SCORE` olarak, olasılık gibi gösterilmez | Tümü geçer |

## Faz 8 — Arayüz entegrasyonu

| Grup | Test | Kabul ölçütü |
|---|---|---|
| B | pytest-qt ile her panel; uzun analiz sırasında GUI tepki süresi | Ana iş parçacığı bloklanmaz (olay döngüsü gecikmesi < 100 ms) |
| B | Ölçülmeyen değerlerin "—" + neden ile gösterimi | 0 hiçbir yerde görünmez |
| G | Operatör akışı: numune → iki görüntü → analiz → sonuç | Kullanıcı onayı |

## Faz 9 — Kayıt ve raporlama

| Grup | Test | Kabul ölçütü |
|---|---|---|
| B | SQLite: NULL saklama, geçişler (migrations), eşzamanlı okuma | Tümü geçer |
| B | PDF: Türkçe karakterler (ğ, ş, ı, İ), gömülü font, ölçülmeyen alan nedenleri | Metin çıkarımıyla doğrulama |
| B | Kayıt → geri okuma → aynı `AnalysisResult` | Eşit |

## Faz 10 — Sistem doğrulama

| Grup | Test | Kabul ölçütü |
|---|---|---|
| M | Tüm çap aralığında numune seti, referans protokolü | Nihai E_abs, E_rel, belirsizlik bütçesi; hedefle karşılaştırma |
| G | Tekrarlanabilirlik ve yeniden üretilebilirlik (farklı operatör/gün) | Gage R&R benzeri rapor |
| G | Sınıflandırma bağımsız test seti | Nihai karışıklık matrisi |
| — | Sonuç | Doğrulanmış performans değerleri; doğrulanmamış iddia yok |
