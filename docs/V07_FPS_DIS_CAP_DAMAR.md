# v0.7 — FPS, canlı dış çap ve çoklu damar (3x2,5) düzeltmeleri

Tarih: 28.11.2026. Kaynak: kullanıcının 3x2,5 kablo denemesi (1920×1080 webcam, ~13 FPS, bulanıklık
uyarısı kenar 7,7–13 px, uç kesitte 1 damar: "damar Ø 593,88 px", dış Ø 1053,65 px).

> Bu sürümdeki tüm sayısal sonuçlar **sentetik** görüntülerle elde edildi. Gerçek kamera doğruluğu
> değildir; gerçek kablo görüntüsüyle doğrulama gerekir (bkz. "Kullanıcıdan beklenen deneme").

## 1. Kök nedenler

| Belirti | Kök neden |
|---|---|
| Okuma hızı ~13 FPS | (a) Kameradan görüntü formatı istenmiyordu. USB kameralar 1920×1080'de sıkıştırmasız YUY2 ile çoğunlukla 5–15 FPS verir; 30 FPS için MJPG gerekir. (b) Canlı çap analizi ve kalite hesabı, kare okuma ile **aynı iş parçacığında** çalışıyordu. 1080p'de tam tarama ~435 ms sürüyor, bu sürede kamera okunmuyordu. |
| Dış çap "zar zor" | (a) Yuvarlak nesne dedektörü en belirgin kenarı birincil seçiyordu; uç kesitte bu çoğu zaman bir **damar**dı, kılıf değil. (b) Kablo 1053 px; varsayılan çerçeve %90 → 972 px yükseklik: kablo çerçeveye **sığmıyordu**. (c) Kamera kabloya çok yakın → odak dışı (kenar 8–13 px). |
| Damarlar bulunamadı (1 damar, 593 px) | 593/1053 ≈ 0,56: bu, üç damarı **saran zarf** (dolgu/yatak sınırı) çemberidir. Seçim açgözlüydü (en güçlü çember önce) ve "başka bir damarın içinde kalan çember iletkendir" kuralı, zarfın içindeki üç gerçek damarı sildi. Ayrıca bulanık görüntüde kenar tepe eşiği sabit 4 ve gürültü medyanla ölçülüyordu; kenar profilin büyük kısmını kapladığında tepeler eşiğin altında kalıyordu. |

## 2. Değişiklikler

### FPS
* `config.CameraConfig.preferred_fourcc = "MJPG"`, `preferred_fps = 30`. Format çözünürlükten **önce**
  istenir (DirectShow sırası). Kamera MJPG'de kare vermezse formatsız yeniden açılır ve uyarı verilir;
  kamera başka format kullanıyorsa kamera özelliklerinde uyarı görünür.
* Yeni `camera/analysis_worker.py`: canlı analiz + kalite ayrı `QThread`'de. Kamera iş parçacığı her
  karede `offer()` çağırır; analiz meşgulse kare **atlanır** (kuyruk ve gecikme birikmez).
  Görev oranı ≤ %50 (analiz T ms sürerse iki analiz başlangıcı arası ≥ 2T) — kamera ve arayüz GIL'i paylaşır.
* `round_detector`: ışın tepe bulma ve RANSAC örnekleme vektörel hale getirildi.
  1920×1080 tam karede tam tarama 435 → ~170 ms, takip karesi ~40 ms (bu makinede, sentetik).
* Test: analiz 0,3 s sürse de kare okuma > 25 FPS kalır (`tests/integration/test_v07_performance.py`).

### Canlı dış çap
* `promote_container`: başka nesneleri tamamen içine alan, kenar desteği ≥ 0,6 olan büyük yuvarlak
  birincil yapılır → uç kesitte kılıf ölçülür, damar değil.
* Çerçeve kabloyu kesiyorsa (tam karede, küçültülmüş hızlı aramayla, birincil yuvarlağı içine alan ve
  çerçeveden taşan daha büyük yuvarlak varsa) sonuç `LOW_CONFIDENCE` olur ve uyarı verilir:
  "ölçülen yuvarlak, kablonun İÇİNDEKİ bir damar olabilir…".
* Çerçeve seçeneklerine **%100 (tüm kare)** eklendi.
* Silüet dört kenara da taşıyorsa (nesne çerçeveden büyük) ölçüm yapılmaz, açıklayıcı mesaj verilir.

### Uç kesit (çoklu damar)
* Damar analizi, kablo çapı ≈ 520 px olacak şekilde küçültülmüş kırpıntıda yapılır, sonuçlar tam
  çözünürlüğe çevrilir (1053 px kesitte daha hızlı ve bulanıklık px olarak küçülür).
* Aday kaynakları: Hough, **iletken lekeleri** (beyaz dengesi düzeltilmiş Lab: bakır tonu / alüminyum),
  **renk kümeleri** (k-ortalamalar, yalıtım renkleri), **yoğun dizilim hipotezleri** (n = 2…5 birbirine
  değen eşit damar; zarf yarıçapı × açı taraması, en zayıf damarın kenar skoru), dedektörün iç nesneleri.
* **Zarf reddi:** içinde birbirine binmeyen en az iki aday çember bulunan çember damar sayılmaz.
* Bulanık görüntü için damar ölçümünde kenar tepe eşiği 2,0 ve gürültü düzeyi 25. yüzdelik.
* Yalıtım sınırı görünmeyen damarda (iletken bulundu, yalıtım rengi dolguyla aynı) damar çapı, damarların
  birbirine değdiği varsayımıyla **komşu damar merkez uzaklığından** çıkarılır; yöntem
  `kesit_damar_komsu_mesafe_v1`, not "TAHMİNİ…", çizimde kesikli turuncu çember.
* Renk adı artık Lab **ton açısına** göre (kahverengi, mavi, yeşil-sarı, siyah, gri, beyaz, kırmızı);
  kılıf halkası nötr kabul edilerek beyaz dengesi düzeltilir. Yalnızca bilgi amaçlıdır.

## 3. Sentetik doğrulama

`cross_section.synthetic.render_realistic_section`: 1920×1080, bulanıklık σ 1,5–6 px, kenar kararması,
yandan ışık eğimi, kesim dokusu, gürültü, tel/dolu iletken, damarlar birbirine değiyor, isteğe bağlı
zarf gölgesi ve donuk renkler.

| Ölçüt (150 rastgele kesit, 2/3/4/5 damar, dış çap 350–1050 px) | Sonuç |
|---|---|
| Damar sayısı doğru | 148 / 150 (kaçan 2: çok bulanık, küçük 5 damarlı kesit → 4) |
| Damar çapı bağıl hata | medyan %0,3, %90'lık %1,0 |
| Renk adı | 501 / 501 |
| Süre (1920×1080, uç kesit analizi) | medyan ~0,55 s |

Eski v0.6 aynı zarf gölgeli 3x kesitte 2 damarı iletken çapıyla (156 px yerine 284 px) ölçüyor ve
renkleri "gri" veriyordu.

Testler: 318 → **334 geçti**, 8 atlandı (donanım 5, OCR paketi kurulu değil 3).

## 4. Sınırlar (dürüst)
* Gerçek 3x2,5 görüntüsüyle henüz denenmedi; kullanıcının ekranındaki hata türü sentetik olarak
  yeniden üretilip düzeltildi.
* Sektör (dilim) biçimli iletkenler, ekranlı/zırhlı kesitler desteklenmez.
* Esnek kablolarda (H05VV-F) damarlar bükülü olduğundan kesim düz değilse damarlar elips/kısmi görünür.
* mm değeri hâlâ yalnızca hızlı ölçekle ve TAHMİNİ etiketiyle verilir (kalibrasyon, Faz 2, ertelendi).

## 5. Kullanıcıdan beklenen deneme (kamera)
1. Kamerayı kabloya biraz **uzaklaştırın**: kesit görüntü yüksekliğinin yaklaşık **1/3–1/2**'sini
   kaplasın (1080 px'te 350–550 px). Webcam'ler yakın mesafede odaklayamaz; 1053 px'lik kesit bu yüzden
   bulanıktı. Kalite göstergesi "kenar ≤ 4 px" olana kadar odak/mesafeyi ayarlayın.
2. Kesiti **düz ve dik** kesin (maket bıçağı), kabloyu V-blokta/sabit tutun, önden yaygın ışık verin.
3. Ölçüm sekmesinde çerçeveyi **%90 veya %100** yapın; canlı analizde sarı çerçeve tüm kabloyu içine almalı.
4. Kare hızı: durum çubuğundaki "Okuma hızı" 25–30 FPS olmalı. Hâlâ düşükse kamera özelliklerinde
   FOURCC'ye bakın (MJPG olmalı) ve DSHOW arka ucunu deneyin; ışık azsa bazı kameralar otomatik
   pozlama yüzünden 15 FPS'e iner (ışığı artırın).
5. "Görüntü yakala" → "Uç kesit analizi". Sonucu ve yakalanan PNG'yi paylaşın; gerçek görüntüyle
   eşikler ayarlanacak ve gerçek kesit test verisine eklenecek.
