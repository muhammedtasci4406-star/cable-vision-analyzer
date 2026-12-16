# v0.28 — Ölçülen çaptan tahmini kablo ve genişletilmiş kaynaklı katalog

Tarih: 16.12.2026

## 1. Ne yapıldı

### 1.1 Tahmini kablo ekranda

Canlı çap analizi açıkken ve mm ölçeği varken, ölçülen dış çapa uyan kablo üç yerde gösterilir:

| Yer | Gösterilen |
| --- | --- |
| Canlı görüntü (sarı çerçevenin hemen altı) | `Tahmini kablo: NYM 3x2,5 RE  (+4 olası tip)` |
| Görüntünün altındaki ölçüm satırı | çap + aynı tahmin satırı |
| Ölçüm sekmesi → **Tahmini Kablo** kutusu (basit modda da görünür) | ad, durum, katalog dış çapı ve aralığı, skor, gerilim, üretici, kaynak belge ve sayfa, aynı çaptaki diğer tipler |

Kutu rengi durumu gösterir: yeşil **Tek belirgin aday**, turuncu **Aynı çapta birden çok kablo tipi var**,
kırmızı **Katalogda bu çapa uyan kablo yok**. mm ölçeği yoksa "mm ölçek yok: tahmin için önce ölçek alın"
yazılır ve tahmin yapılmaz.

- **Aile süzgeci:** "Tümü" ya da katalogdaki bir aile (ör. yalnızca NYM). Üretim hattında hangi aile
  ölçüldüğü biliniyorsa tahmin o ailenin kesitleri arasından yapılır.
- **Damar sayısı:** yakalanan karede uç kesit analizi yapılınca sayılan damar sayısı aday listesini daraltır
  (ör. 10,5 mm'de 59 tipten 3 damarlı 11 tipe).
- **Kararlılık:** aynı tahmin art arda 3 güncelleme gelmeden "(değişiyor…)" yazılır.
- **Kayıt ve rapor:** ölçüm kaydedilince tahmin üstveriye (`catalog_check.cable_estimate`) ve PDF ölçüm
  raporuna ("Tahmini kablo", "Tahmin durumu", "Üretici / kaynak") yazılır.

Skor yalnızca dış çap tutarlılığıdır (ipucu varsa ipuçlarıyla çarpılır); olasılık değildir. Aynı aile ve
yapıdaki farklı üretici kayıtları tek satırda birleşir (`3G1,5` ile `3x1,5` aynı yapı sayılır).

### 1.2 Katalog gerçek verilerle genişletildi

| Kaynak | Kayıt | İçerik |
| --- | --- | --- |
| HES föyleri 152/153/161/166 (v0.4) | 174 | N2XY, N2XRY, N2XBY |
| HES Enerji Kabloları Ürün Kataloğu, https://hes.com.tr/assets/doc/Katalog.pdf, PDF s.7–154 | 1.693 | NYA, NYAF, H07V2-U/K, NYM, TTR (H05VV-F), H05V2V2-F, H07VV-F, NYY, NYCY, NYRY, NYFGY, NYBY, NAYY, NAYCY, NAYRY, NAYFGY, NAYBY, N2XCY, N2XFGY, NA2XY, NA2XCY, NA2XRY, NA2XBY, NA2XFGY, H07Z1-U/K, H07Z-U/K, NHXMH, H05Z1Z1-F, N2XH, N2XFGH, N2XRH, N2XCH, NA2XH, NHXMH FE180, N2XH FE180 |
| ICEM ürün sayfaları (H05VV-F, H07V-K) | 28 | H05VV-F min/maks ortalama dış çap (EN 50525-2-11 tablosu), H07V-K ortalama dış çap |
| **Toplam** | **1.895** | **41 aile** |

Her kayıtta üretici, belge adresi ve PDF sayfa numarası vardır. HES değerleri "Dış Çap (Yaklaşık)" sütunundan
alınmıştır; eşleştirmede ±%5 (en az 0,3 mm) aralık kullanılır. ICEM H05VV-F kayıtları üreticinin verdiği
min/maks aralıkla eşleşir. Yassı kablolar (ör. H07VVH6-F) dairesel çap ölçümüne uymadığı için alınmadı.

Yeni tohum dosyaları kullanıcının mevcut katalog veritabanına program açılırken kendiliğinden eklenir; kullanıcının
düzenlediği kayıtlara dokunulmaz, sildiği kayıt geri gelmez (her dosya bir kez işlenir).

### 1.3 Düzeltilen hatalar

- Uç kesit analizinden sonra canlı katalog güncellemesi `AttributeError` ile duruyordu (çoklu ipucu sıralaması
  etkin olduğunda). Düzeltildi.
- Doğrulanmış ölçekte çok küçük belirsizlik "± 0,00" diye yazılıyordu; artık "± <0,01".
- Kurulum öz-denetimine "Kablo kataloğu ve tahmin" adımı eklendi.

## 2. Testler

- `tests/unit/test_v28_cable_estimate.py` (8 test): tohum kaynak alanları, kayıt/aile sayısı, NYM 3x2,5 RE =
  10,5 mm (HES s.11), ICEM 3G1,5 = 7,4–9,4 mm, eski veritabanına ekleme (düzenleme korunur, silinen geri gelmez),
  tahmin durumları, aile süzgeci ve üretici birleştirme, doğrulanmamış ölçek uyarısı, kararlılık sayacı.
- `tests/integration/test_v28_estimate_ui.py` (2 test): ana pencerede ölçeksiz/ölçekli tahmin, basit mod,
  aile süzgeci, görüntü üstü satır, kayıt üstverisi; tahmin satırının görüntüye çizilmesi.

## 3. Ekran görüntüleri

`rapor/v028_tahmini_kablo/` (simülasyon kamerası; ölçek sanal kamera geometrisinden):

- `v028_tahmini_kablo_yan.png` — yan görünüş, Ø 10,55 mm, aynı çapta 59 tip (turuncu).
- `v028_tahmini_kablo_aile_suzgeci_nym.png` — aile süzgeci NYM: tahmin NYM 3x2,5 RE.
- `v028_tahmini_kablo_uc.png` — uç kesit, canlı.
- `v028_tahmini_kablo_uc_damar_sayisi.png` — uç kesit analizi 3 damar saydıktan sonra 11 tipe daralma.
