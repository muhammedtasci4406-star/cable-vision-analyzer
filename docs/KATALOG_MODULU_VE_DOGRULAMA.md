# Kablo katalog modülü, bildirim sistemi ve gerçek numune doğrulama altyapısı

Tarih: 27.11.2026. Bu belge kullanıcının "Kablo Katalog Modülü" isteğinin 1. adımını anlatır.

## 1. Önemli değişiklik: eski 102 kayıt kaldırıldı

Önceki katalogdaki 102 kayıt hafızadan derlenmişti ve hiçbirinin kaynağı yoktu. Yeni kural şöyle:
"Hiçbir teknik ölçüyü tahmin ederek gerçek katalog verisi gibi kaydetme." Bu kurala uymadıkları
için uygulamadan çıkarıldılar.

* Dosyalar `catalog/data/arsiv/` klasöründe, adında `HAFIZADAN_KAYNAKSIZ` geçen dosyalar olarak
  duruyor.
* Eşleştirmede kullanılmıyorlar.

## 2. Veritabanı (`catalog/catalog_db.py`, `catalog/schema.py`)

* **Konum:** SQLite. Varsayılan dosya `results/kablo_katalogu.sqlite`. Veritabanı ilk açılışta
  `catalog/data/kaynakli/*.csv` dosyalarından doldurulur.
* **Kategoriler:**
  * A. Alçak gerilim
  * B. Orta gerilim
  * C. Yüksek gerilim
  * D. Ek kategoriler

  CAT, RG, LIYY, H1Z2Z2-K, H07RN-F ve yangın alarm kabloları D grubundadır. Bir aile yanlış
  kategoriyle kaydedilmek istenirse veritabanı kaydı reddeder.
* **Aileler:** İstediğin listenin tamamı tanımlı. Bunlara ek olarak, HES föylerinde çıkan
  N2XRY (YXZ2V) ve N2XBY (YXZ4V) aileleri de var. Bunlar senin listende yoktu ve
  "listede yok, üretici föyünden eklendi" notuyla işaretli.
* **Gerilim sınıfları:**
  * Orta gerilim: 3,6/6, 6/10, 8,7/15, 12/20, 18/30 ve 20,3/35 kV.
  * Yüksek gerilim: yalnızca üretici kataloğunda bulunan ürünler için tanımlanır.
* **Alanlar:** İstediğin 21 alanın hepsi var. Bunlara ek olarak şu alanlar bulunuyor:
  * yapı (ör. 3x16+10)
  * dış çap min/maks
  * dış çap türü (yaklaşık, nominal ya da min–maks)
  * alt kategori
  * aile
  * doğrulama durumu
  * notlar
* **Kurallar:**
  * Her kayıt bir üreticiye aittir. Aynı kablo kodu ve kesiti farklı üreticilerde ayrı kayıt
    olarak tutulur. Tek bir "evrensel" çap yoktur.
  * Belgede olmayan alan boş bırakılır ve ekranda ya da dışa aktarmada **VERİ YOK** olarak
    görünür.
  * Bir kayıtta herhangi bir ölçü varsa üretici, teknik doküman ve veri kaynağı alanları
    zorunludur. Kaynaksız ölçü kaydı reddedilir.
* **İçe/dışa aktarma:** CSV (UTF-8, `;` ayraçlı, Türkçe başlıklar) ve Excel (.xlsx) destekleniyor.
  * Katalog ekranındaki düğmelerle yapılır.
  * İçe aktarmada hatalı satırlar atlanır ve satır numarasıyla raporlanır.
  * Dışa aktarıp geri içe aktarınca veri değişmeden kalır. Bunu test ettim.

## 3. Şu an veritabanında olan kaynaklı veri

174 kayıt var, hepsi HES Kablo'nun 0,6/1 kV XLPE kablo föylerinden alındı:

| Aile | Yapılar | Kaynak |
|---|---|---|
| N2XY (YXV) | 1x1,5 … 1x630; 2x, 3x, 3x…+…, 4x | hes.com.tr ürün PDF 152 (s.62–64, 66), 153 (s.65) |
| N2XRY (YXZ2V, SWA zırhlı) | 3x, 3x…+…, 4x | PDF 161 (s.72–74) |
| N2XBY (YXZ4V, DSTA zırhlı) | 3x, 3x…+…, 4x | PDF 166 (s.81–83) |

* **Alınan alanlar:** Föylerden yalnızca **yaklaşık dış çap**, damar sayısı, kesit, malzemeler,
  zırh ve standart alındı.
* **VERİ YOK kalanlar:** İletken çapı, damar dış çapı ve ekran föyde yazmadığı için VERİ YOK.
* **Doğrulama durumu:** Bütün kayıtlar "Kaynaktan aktarıldı (görsel kontrol bekliyor)" olarak
  işaretli. Değerler PDF'in metin katmanından okundu, henüz PDF sayfasıyla satır satır
  karşılaştırılmadı.
* **Kaynakta fark edilen tutarsızlık:** N2XBY 3x2,5 için föyde 13,5 mm basılı. Bu değer 3x1,5'in
  14,0 mm'sinden küçük. Kaynakta olduğu gibi aktardım ve not düştüm.
* **Henüz kaynaklı verisi olmayan aileler:** Bunlar ekranda listelenir. Şu an 44 ailenin 41'i boş.

## 4. Eşleştirme ve skor

* **Eşleşme aralığı:** Üretici yalnızca "yaklaşık" çap verdiğinde eşleşme aralığı şöyle
  hesaplanır: `değer ± max(%5, 0,3 mm)`. Bu bir **eşleştirme varsayımıdır**, katalog verisi
  değildir. Ekranda ve ipucunda böyle yazılır. Gerçek numune testleriyle ayarlanması gerekiyor.
* **Skor (çap tutarlılığı):** `exp(-½·(Δ/σ)²)` ile hesaplanır.
  * Ölçüm nominal değere eşitse skor %100 olur.
  * Ölçüm aralığın sınırındaysa skor yaklaşık %14 olur.
  * Bu skor **olasılık değildir.** Aynı dış çaptaki başka kablolar da yüksek skor alır.
    Örneğin 20,5 mm'de üç farklı HES kaydı %100 alıyor.

## 5. Ayrı bildirim sistemi (`notifications/`, `interface/notification_panel.py`)

* **Panel:** Bildirimler sonuç ekranından ayrıdır ve **Bildirimler** sekmesinde görünür. Sekme
  okunmamış bildirim sayısını gösterir. Yüksek eşleşme ve uyarı bildirimleri ayrıca **işletim
  sistemi masaüstü bildirimi** olarak gönderilir. Bunun için Qt'nin sistem tepsisi kullanılır,
  ek paket gerekmez, ve bu bildirimler kapatılabilir.
* **Kurallar:**
  * **YÜKSEK EŞLEŞME:** Skor %80 veya üzerindeyse gönderilir. Mesaj şu biçimdedir: "Görüntülenen
    kablo, katalogdaki N2XY 4×16 (HES Kablo) ürün kaydıyla %86 eşleşme gösteriyor (yalnızca dış
    çap tutarlılığı). N başka kayıt da %80 üzerinde… Kesin ürün doğrulaması için fiziksel ölçüm
    kontrolü gereklidir."
  * **UYARI: Kesit görüntüsü yok.** Mesaj: "…kesit görüntüsü bulunmadığı için damar sayısı ve
    damar çapları doğrulanamadı."
  * Diğer uyarılar: mm ölçek yok, tahmini ölçek, katalogda karşılık yok, beklenen tiple uyumsuz.
* **Tekrar engelleme:** Bir durum kesintisiz sürdükçe tekrar bildirilmez. Durum en az 5 sn
  kesilir ve sonra geri gelirse, ve son bildirimden bu yana 5 dk geçtiyse yeniden bildirilir. Önem
  düzeyi artarsa bildirim hemen gönderilir.
* **Geçmiş:** Bildirim geçmişi `results/bildirim_gecmisi.sqlite` dosyasında tutulur. İlk ve son
  zaman ile tekrar sayısı kaydedilir. Panelde "Geçmiş" sekmesinden görülür.

## 6. Gerçek numune doğrulama altyapısı (`validation/`, `tools/evaluate_validation.py`)

Altyapı hazır ama **veri sende**. Gerçek kablo, kumpas ve mikrometre olmadan bu sayıları ben
üretemem.

1. `validation/sablonlar/` klasöründeki dört CSV'yi bir klasöre kopyala ve doldur:
   * **numuneler.csv:** Her fiziksel kablo parçası bir satır. Katalog kaydı ID'sini de yaz.
     Katalogda olmayan kabloları da ekle, çünkü yanlış alarm oranı ancak bunlarla ölçülür.
   * **referans_olcumler.csv:** Mikrometre ya da kumpasla, her numune için en az 3 tekrar. Dış
     çap, damar sayısı ve damar çapı ölçülmeli.
   * **goruntuler.csv:** Hangi görüntünün hangi numuneye ait olduğu, görünüş (YAN veya KESIT) ve
     oturum bilgisi.
   * **sistem_sonuclari.csv:** Yazılımın her görüntü için verdiği sonuç.
2. Raporu çalıştır: `python -m tools.evaluate_validation <klasör>`
3. Rapor şu metrikleri **ayrı ayrı** verir:
   * dış çap hatası: bias, MAE, RMSE, maksimum, P95 ve ±0,1 mm içinde kalanların oranı
   * damar sayısı başarısı (%95 güven aralığıyla)
   * damar çapı hatası
   * ürün ve aile düzeyinde sınıflandırma başarısı
   * %80 eşiğin kapsaması, kesinliği ve yanlış pozitif oranı, katalog dışı numunelerde yanlış
     alarm oranı
   * 0,5–0,95 arası eşik taraması
   * tekrarlanabilirlik (s_r ve r = 2,8·s_r; sistem ve referans alet için ayrı)
4. **Veri sızıntısı önlemi:** Eğitim ve test bölmesi görüntü düzeyinde değil, **fiziksel numune**
   düzeyinde yapılır. Bir numunenin bütün görüntüleri aynı gruba düşer. Bölme her aileden
   dengelidir ve test raporu yalnızca test numuneleriyle hesaplanır.
5. Henüz uygulanmamış ölçümler (damar sayısı, damar çapı) için rapor **0 değil**, "veri yok"
   açıklaması yazar.

## 7. Senden gerekenler

* **Numuneler:** En az 10–15 farklı kablo, mümkünse aynı aileden farklı üreticilere ait parçalar.
  Bunlara 3–5 tane katalogda olmayan kablo da eklenmeli.
* **Referans ölçümler:** Her numunede dış çap 3 farklı noktadan, mikrometreyle tercihen. Uçtan
  kesitte damar sayısı ve damar çapları da ölçülmeli.
* **Kablonun üretici ve tipi:** Kablonun üstündeki baskı yazısının fotoğrafı yeterli. Kataloğa
  önce o üreticinin föyünü ekleriz.
* **Kalibrasyon:** Gerçek mm ölçümü için Faz 2 kalibrasyonu gerekiyor. Hızlı ölçekle yapılan
  testler yalnızca TAHMİNİ sonuç verir.

## 8. Sonraki adımlar (onayına bağlı)

1. Diğer ailelerin kaynaklı verisi eklenecek. Kaynak olarak HES, Prysmian (Türk Prysmian),
   Öznur, Nexans, Erse ve Demirer föyleri kullanılacak. Önce senin kullandığın üreticiler
   gelecek.
2. HES kayıtları PDF sayfalarıyla görsel olarak karşılaştırılacak ve durumları "Kaynak sayfasıyla
   kontrol edildi"ye çekilecek.
3. Görüntülerden `sistem_sonuclari.csv` dosyasını otomatik dolduran toplu analiz aracı yazılacak.
   Bu adım Faz 2 kalibrasyonundan sonra gelir.
4. Damar sayısı ve damar çapı analizi yazılacak. Bunun için kesit görüntüsü gerekiyor.
