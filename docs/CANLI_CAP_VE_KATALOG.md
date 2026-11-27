# Canlı Çap Analizi ve Kablo Kataloğu

**Tarih:** 27.11.2026
**İstek:** Kamera açıkken ekrana bir çerçeve çizilmesi, çerçeveye gelen kablonun algılanıp (yuvarlaksa daire içine alınarak) çapının canlı olarak gösterilmesi, Türkiye'de kullanılan kablolar için bir referans dosyası eklenmesi ve ölçümün bu katalogla iki yönlü doğrulanması.

> **Faz sırası notu:** Bu istek, şartnamedeki sıranın (Faz 2 kalibrasyon, Faz 3 segmentasyon, Faz 4 dış çap) önüne geçiyor. Bu yüzden ortaya çıkan özellik **canlı ön ölçüm**dür. Doğrulanmış kalibrasyonun ve referans cihazla karşılaştırmanın yerini tutmaz. mm sonuçları her yerde **TAHMİNİ** olarak işaretlenir.

![Yan görünüş](canli_cap_yan_gorunus.png)
![Uç kesit](canli_cap_uc_kesit.png)

*(Ekran görüntüleri sahte kamerayla alındı; görüntüdeki sayılar sentetik veriye aittir.)*

## 1. Nasıl kullanılır

1. **Kamera** sekmesinde kamerayı açın.
2. **Canlı Çap ve Katalog** sekmesinde *Canlı çap analizi* kutusunu işaretleyin. Görüntünün ortasında sarı, kesikli bir çerçeve çıkar. Boyutunu %30, %50, %70 veya %90 olarak seçebilirsiniz.
3. Kabloyu çerçeveye yerleştirin:
   * **Kablo yandan görünüyorsa** (çerçeveyi boydan boya geçiyorsa), iki kenarı yeşil çizgi ve noktalarla işaretlenir.
   * **Kablonun ucu kameraya bakıyorsa** (çerçevenin içinde yuvarlak bir kesit varsa), kesit yeşil bir daire içine alınır ve ölçülen çap çizgisi çizilir.
4. Çap, çerçevenin üstünde ve panelde saniyede yaklaşık 10 kez güncellenir. Renkler: **yeşil** başarılı, **turuncu** düşük güven, **kırmızı** ölçülemedi.
5. **Hızlı ölçek (mm için):** Çapı kumpasla ölçülmüş bir pimi veya kabloyu, ölçeceğiniz kabloyla aynı yere koyun. Gerçek çapını girip *Ölçeği bu referansla al* düğmesine basın. Bundan sonra mm değeri "TAHMİNİ" etiketiyle gösterilir.
6. **Katalog:** Uyan tipler listede görünür. İsterseniz *Beklenen kablo* seçerek ölçümün o tipe uyup uymadığını görebilirsiniz.
7. *Görüntü Yakala* ve ardından *PNG Kaydet* ile kaydettiğinizde, PNG'nin yanındaki JSON dosyasına şunlar da yazılır: canlı analiz sonucu, kullanılan ölçek ve katalog karşılaştırması.

## 2. Algoritma (`image_processing/live_diameter.py`)

| Adım | Yöntem |
|---|---|
| Nesne bulma | Çerçeve içinde Otsu eşikleme. Arka plan, çerçeve kenar piksellerinin çoğunluğunun sınıfıdır, bu yüzden koyu kablo/açık zemin ve açık kablo/koyu zemin aynı şekilde çalışır. Ardından morfoloji uygulanır ve en büyük bileşen alınır. **Maske yalnızca konum ve eksen için kullanılır.** |
| Görünüş ayrımı | Nesne çerçevenin kenarına değmiyorsa ve dairesellik (4πA/P²) ≥ 0,75 ise **uç kesit**. En az iki kenara değiyorsa **yan görünüş**. İkisi de değilse ölçülmez ("kabloyu çerçeveye tam yerleştirin"). |
| Yan görünüş çapı | Önce PCA ile eksen bulunur. Eksene dik 21 kesitte gri seviye profili 0,25 px adımla örneklenir. Her kesitte iki kenar, %50 eşik geçişinde doğrusal ara değerlemeyle **alt-piksel** doğrulukla bulunur. Kenar noktalarından eksen yönü düzeltilip ikinci bir geçiş yapılır (çerçeve köşesi PCA yönünü saptırabiliyor). Aykırı kesitler 3·MAD kuralıyla ayıklanır ve sonuç medyandır. |
| Uç kesit çapı | Merkezden 90 yönde ışınsal profil alınır. Kenar dışarıdan içeri doğru aranır, böylece iç boşluk varsa dış sınır yanlışlıkla iç sınır sanılmaz. Noktalara en küçük kareler çemberi uydurulur. Elips oranı < 0,93 ise "kesim eğik veya kamera dik değil" uyarısı verilir ve sonuç düşük güven sayılır. |
| Belirsizlik | Görüntü içi istatistik: medyanın standart hatası, k = 2. **Kenar yanlılığı, ölçek belirsizliği ve mesafe etkisi dahil değildir.** Bu durum her sonuçta not olarak yazılır. |
| mm | Yalnızca ölçek varsa üretilir. Hızlı ölçek tek referanslıdır ve doğrulanmamıştır, bu yüzden mm durumu en iyi ihtimalle `LOW_CONFIDENCE` olur, asla `OK` olmaz. Yan görünüşte alınan ölçek uç kesitte kullanılamaz (`CALIBRATION_MISMATCH`), çünkü iki görünüşte kamera–nesne mesafesi farklıdır. |

### Sentetik doğrulama sonuçları (gerçek değer bilinen görüntüler)

| Durum | Sonuç |
|---|---|
| Yan görünüş, 12–150 px çap, 0–135° açı, bulanıklık σ = 1,2 px, gürültü σ = 2 | Tüm 32 durumda hata < 0,25 px |
| Uç kesit, 30–250 px çap, iç boşluklu ve boşluksuz | Çap hatası < 0,25 px, merkez hatası < 0,2 px |
| Koyu/açık kutup | Her ikisi de < 0,2 px |
| Elips, boş görüntü, düşük kontrast, yarısı çerçeve dışında nesne | Doğru durum kodu ve değer üretilmemesi |
| 1080p görüntüde süre | < 100 ms (test eşiği). Sahte kamerada 1280×720 için yaklaşık 70 ms ölçüldü. |

Bunlar **algoritmanın** piksel doğruluğudur. **Ölçüm sisteminin** mm doğruluğu kamera, optik, ışık ve kalibrasyonla birlikte, gerçek pimler ve referans cihazla ölçülmeden bilinemez.

## 3. Kablo kataloğu (`catalog/data/kablo_katalogu_tr.json`, `.csv`)

19 aile ve 102 giriş içerir. Her girişte nominal, minimum ve maksimum dış çap, standart, gerilim, kategori, aralığın kaynağı ve `verified` alanı bulunur.

| Aile | Giriş | Standart |
|---|---|---|
| NYA (H07V-U/R), NYAF (H07V-K), H05V-K | 17 | TS EN 50525-2-31 |
| H05VV-F (TTR), H03VV-F | 15 | TS EN 50525-2-11 |
| H05RR-F, H07RN-F | 10 | TS EN 50525-2-21 |
| NYM (NVV), NHXMH | 17 | VDE 0250-204 / -215, üretici |
| NYY, N2XY, N2XH | 22 | TS IEC 60502-1 |
| H1Z2Z2-K (güneş) | 2 | TS EN 50618 |
| Koaksiyel RG-174/58/59/6/11/213 | 6 | MIL-C-17 / TS EN 50117 |
| LAN Cat5e/6/6A/7 | 5 | TS EN 50288 / ISO/IEC 11801 |
| J-Y(St)Y, JE-H(St)H FE180, LIYY, LIYCY | 8 | VDE 0815 / 0812 |

**Önemli sınırlamalar:**

* **Eksiksiz değildir.** "Türkiye'de kullanılan tüm kablolar" binlerce üretici ve yapı demektir. Katalog, en yaygın tiplerle başlıyor.
* **Değerler doğrulanmamıştır** (`verified: false`). Ağ erişimi olmadan, genel standart sınırlarından ve tipik üretici katalog değerlerinden hafızadan derlendi. NYM, NYY ve N2XH gibi tiplerde aralık "nominal ±%8–10" varsayımıdır ve bu, `range_source` alanında açıkça yazılıdır.
* Kabul kararından önce, kullandığınız kablonun **üretici veri sayfasındaki** min/maks dış çapı girilmeli ve `verified: true` yapılmalıdır. Dosya elle düzenlenebilir. `python -m catalog.cable_catalog` komutu CSV'yi yeniden üretir.

## 4. İki yönlü doğrulama (`measurement/catalog_check.py`)

Ölçüm aralığı: **değer ± U (k = 2) ± ek tolerans** (ek tolerans varsayılan 0,10 mm, arayüzden değiştirilebilir).

| Yön | Soru | Durum kodları |
|---|---|---|
| Ölçüm → katalog | Bu çapa hangi tipler uyuyor? | `UNIQUE_MATCH`, `MULTIPLE_MATCH`, `NO_MATCH`, `NOT_CALIBRATED`, `NOT_MEASURED` |
| Katalog → ölçüm | Seçtiğim tip bu ölçümle tutarlı mı? | `CONSISTENT` (UYGUN), `BORDERLINE` (SINIRDA), `INCONSISTENT` (UYGUN DEĞİL), `NOT_SELECTED`, `NOT_CALIBRATED` |

* Adaylar sıralanırken önce tamamen aralık içinde olanlar, sonra nominale en yakın olanlar gelir. Ayrıca seçilen tipin aday listesinde olup olmadığı da raporlanır.
* Ölçüm doğrulanmış kalibrasyona dayanmıyorsa sonuç "TAHMİNİ:" önekiyle verilir.
* Piksel değeri veya ölçeksiz ölçüm katalogla **asla** karşılaştırılmaz.
* **Dış çap eşleşmesi kablo tipini kanıtlamaz.** Örneğin 10,3 mm'ye NYM 5×1,5, H05VV-F 3G2,5, RG-11 ve başka tipler aynı anda uyar. Tip ayrımı için iletken sayısı, kesit, renk ve baskı gibi ek bilgiler gerekir.

## 5. Değişen ve eklenen dosyalar

| Dosya | Değişiklik |
|---|---|
| `image_processing/live_diameter.py` | Yeni: canlı çap algoritması, hızlı ölçek |
| `catalog/cable_catalog.py`, `catalog/data/kablo_katalogu_tr.{json,csv}` | Yeni: katalog ve yükleyici |
| `measurement/catalog_check.py` | Yeni: iki yönlü doğrulama |
| `tools/make_synthetic.py` | Yeni: bilinen geometrili sentetik görüntüler |
| `camera/camera_worker.py` | Analiz kamera iş parçacığında, 10 Hz ile sınırlı. Yakalama üstverisine analiz ve ölçek eklendi |
| `camera/fake_capture.py` | Uç kesit deseni (`pattern="round"`) |
| `interface/camera_widget.py` | Çerçeve, daire, kenar ve çap metni çizimi (QPainter, Türkçe karakter destekli) |
| `interface/main_window.py` | "Canlı Çap ve Katalog" sekmesi |
| `main.py` | `--fake-camera`: Kamera 0 yan görünüş, Kamera 1 uç kesit |

## 6. Testler

```
pytest  →  151 passed, 5 skipped (donanım)   ~14 s ; art arda 3 çalıştırmada aynı sonuç
```

| Dosya | Test |
|---|---|
| tests/unit/test_live_diameter.py | 54 (yeni) |
| tests/unit/test_catalog.py | 10 (yeni) |
| tests/integration/test_camera_worker.py | 15 (+3: canlı analiz, hız sınırı, yakalama üstverisi) |
| tests/integration/test_main_window.py | 12 (+2: arayüz akışı ölçek + katalog, çizim katmanı) |
| Önceki testler | 60, değişmedi |

## 7. Sizin kameranızda denenmesi gerekenler

1. Yan görünüş: kabloyu arkadan aydınlatılmış (veya düz, kontrast oluşturan) bir zeminde çerçeveye boydan boya yerleştirin. Kenar çizgileri kablonun gerçek kenarına oturuyor mu?
2. Uç kesit: kablo ucunu düz kesip kameraya dik tutun. Daire kesite oturuyor mu, eliptik uyarısı çıkıyor mu?
3. Hızlı ölçek: 2–3 farklı çaplı pimi veya kumpasla ölçülmüş kabloyu sırayla ölçün. Biriyle ölçek alıp diğerlerinin hatasını not edin. Bu, Faz 2 kalibrasyonu için ilk gerçek veridir.
4. Gerçek ortamda kenar tespitini en çok bozacak etkenler: parlak PVC'de yansıma, gölge, kablonun ölçek referansından farklı yükseklikte olması (≈ R/Z oranında hata) ve odak değişimi.
