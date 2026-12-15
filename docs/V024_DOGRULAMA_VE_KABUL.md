# v0.24 Doğrulama ve Kabul Kılavuzu (CVA 1.0 Faz 7)

Bu belge programın **gerçek** doğruluğunu ölçmek ve Windows'ta kabul testi yapmak içindir. Şimdiye kadar verilen
bütün doğruluk sayıları SENTETİK görüntülerden gelir; gerçek doğruluk ancak aşağıdaki kampanyayla bilinir.

## 1. Gereken malzeme
- Basılı ChArUco tahtası (Kalibrasyon penceresinden PDF), kare kenarı **kumpasla ölçülmüş** (ör. 10 kare toplamı / 10).
- Çapı bilinen pimler veya mastar (en az 3 farklı çap, kablo aralığını kapsayan: ör. 3, 10, 25 mm).
- Kumpas (0,01 / 0,02 mm) ve mümkünse mikrometre (0,001 mm).
- 30 farklı kablo numunesi (2–30 mm aralığına yayılmış), her biri etiketli. Mümkünse katalogda olanlar.
- Sabit tezgâh: V-blok, arkadan ışık (dış çap), ön dağınık ışık (sargı), kamera sabit yükseklikte.

## 2. Kalibrasyon (her kamera / yükseklik / odak değişiminde)
1. Ölçüm → Kalibrasyon… → kamera iç parametreleri (ChArUco, 15–25 farklı açı).
2. Düzlem kalibrasyonu (ChArUco tahtası ölçüm düzleminde).
3. Pim regresyonu: her pim 3 kez; D = a·Dpx + b.
4. Geçerlilik GECERLI olmadan mm sonucu verilmez; doğrulanmamış ölçekle kalite kararı DOĞRULANMADI olur.
5. Kalibrasyon kimliğini not edin; doğrulama raporu yanlılığı kalibrasyon kimliğine göre ayrı gösterir.

## 3. Doğrulama kampanyası (30 kablo × 5 tekrar, 2 gün)
1. Her kablo için Proje panelinde bir numune açın (kod = etiket). Katalog tipi biliniyorsa numuneye bağlayın.
2. Ölçüm → Doğrulama sihirbazı… → numuneyi seçin, **referans Ø** ve aletin **çözünürlüğünü** girin
   (kumpas 0,01–0,02 mm, mikrometre 0,001 mm). Mümkünse 3 farklı yerden okuyun, üçünü de girin.
   Uç kesitte damar sayısını da referans olarak girin.
3. 1. gün: her kablo için yeni oturum, kabloyu her seferinde **çıkarıp yeniden koyarak** 5 ölçüm kaydı.
4. 2. gün (mümkünse başka operatör): aynı işlem, yeni oturum.
5. Sihirbazda Hesapla → PDF rapor.

## 4. Sonuçları okuma
| Satır | Anlamı | Hedef |
|---|---|---|
| Tolerans içinde | \|ölçüm − referans\| ≤ max(0,1 mm, %1) oranı, Wilson %95 aralığı | ≥ %90 ve alt sınır ≥ %85 |
| Yanlılık / doğrusallık | sistematik hata; çapa bağlı mı | yanlılık ≈ 0, eğim ≈ 0 |
| Belirsizlik beyanı tutarlılığı (En ≤ 1) | \|hata\| ≤ √(U² + U_ref²) oranı | ≈ %95; çok düşükse program U'yu küçük beyan ediyor |
| Kalibrasyona göre yanlılık | farklı kalibrasyonlar arasında fark | farklar U'dan küçük |
| Gage R&R | tekrarlanabilirlik / üretilebilirlik, %GRR, ndc | %GRR < %10 iyi, %10–30 koşullu; ndc ≥ 5 |
| Katalog top-1 / top-3, damar sayısı | tanıma doğruluğu | ≥ %90 |

YETERSİZ VERİ: en az 30 ölçüm yok. BELİRSİZ: daha çok ölçüm gerekir. ~150 bağımsız ölçüm %90 iddiası için gerekir.

## 5. Performans (Windows bilgisayarında)
```
.venv\Scripts\python -m tools.benchmark_performance --md results\performans.md
```
Bütçe dışı bir iş varsa çıkış kodu 1 olur ve tabloda **HAYIR** yazar. Görüntüler sentetiktir.

## 6. Windows kabul testi (işaretleyin)
- [ ] BASLAT.bat ilk açılış: `logs\kurulum.log` hatasız, program açılıyor.
- [ ] Eski çalışma alanı varsa yanında `*.yedek-eski-*.sqlite` oluştu, eski ölçümler duruyor.
- [ ] Kamera taranıyor, açılıyor, kablo çekilip takılınca yeniden bağlanıyor.
- [ ] Kalibrasyon (2. bölüm) tamamlanıyor, geçerlilik GECERLI.
- [ ] Yan görünüş dış çap, uç kesit (damar sayısı, yalıtım kalınlığı), sargı analizi çalışıyor; arayüz donmuyor.
- [ ] Manuel ölçüm (iki nokta) ve otomatik ölçüm karşılaştırması.
- [ ] Kalite kuralı girildi (kaynağıyla); uygunluk panelinde GEÇ/UYARI/KAL/DOĞRULANMADI görünüyor.
- [ ] Geçmiş Grafiği noktaları gösteriyor; Dosya → Excel raporu ve PDF rapor açılıyor.
- [ ] Doğrulama sihirbazı PDF'i; performans tablosu.
- [ ] Program kapanırken çökme yok (`logs\cokme_kaydi.log` boş).
- [ ] İsteğe bağlı: PAKETLE.bat ile kurulum dosyası, kurulu sürüm aynı testleri geçiyor.

Sorun olursa `logs\` klasörünü (kurulum.log, cokme_kaydi.log, uygulama günlüğü) gönderin.
