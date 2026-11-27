# AI nesne doğrulayıcı ve mühendislik çalışma alanı (v0.5)

Tarih: 27.11.2026. Bu belge "AI desteğini hazırla, arayüzü yeni nesil ve sistematik bir mühendis
çalışma ortamı yap" isteğini anlatır.

Ekran görüntüleri:
* `docs/calisma_alani_koyu.png`: koyu tema, ölçüm sekmesi ve ölçüm geçmişi
* `docs/calisma_alani_acik_ai.png`: açık tema, yapay zekâ sekmesi ve katalog

## 1. Önceki durum ve değişiklik

Eski AI paneli "Model dosyası yok: round_detector.onnx" yazıyordu. Bunun nedeni şuydu: YOLO modeli
eğitmek için `ultralytics` ve etiketli gerçek görüntüler gerekiyor, ikisi de yoktu.

Şimdi uygulama **hazır bir modelle** geliyor ve model **uygulamanın içinden** yeniden eğitilebiliyor.
Ek paket gerekmiyor, yalnızca NumPy kullanılıyor.

## 2. AI ne yapar, ne yapmaz

| | |
|---|---|
| **Yapar** | Klasik dedektörün bulduğu her yuvarlak adayın gerçek bir nesne olup olmadığına karar verir. Gerçek nesneler kablo kesiti, halka, yüzük ve pimdir. Yanıltıcı adaylar ise yazı, gölge, parlama, kâğıt dokusu, yarım yay ve altıgendir. |
| **Yapmaz** | Çap ölçmez. Çap her zaman klasik alt-piksel kenar ölçümünden gelir. AI yalnızca hangi adayın kalacağını seçer, ölçülen değeri değiştirmez. Bu bir testle denetleniyor. |
| **Çıktı** | 0 ile 1 arası bir **sınıflandırma skoru**. Bu skor ölçüm belirsizliği değildir ve olasılık olarak da yorumlanmamalıdır. |

* **Model:** 19 öznitelikli küçük bir sinir ağı (MLP, 32+16 nöron). Kod: `ai/verifier.py`.
* **Öznitelikler:** kenar desteği, kenar düzgünlüğü, eliptiklik, iç/dış kontrast, açısal tutarlılık,
  dört çeyrekte kenar bulunması, adayı kaç yöntemin bulduğu ve benzerleri.
* **Kapatma:** AI kapatılırsa klasik dedektör tek başına eskisi gibi çalışır.

## 3. Yerleşik model ve dürüst başarım

* **Dosya:** `ai/builtin/round_verifier_synthetic.npz`, 12 KB.
* **Eğitim verisi:** **Yalnızca sentetik** veri: 1500 üretilmiş sahne, 7392 aday. Kod:
  `ai/synthetic_scenes.py`. Sahnelerin içeriği:
  * kâğıt zemin, ışık gradyanı, gürültü, bulanıklık ve JPEG izi
  * dolu kesitler, açısal parlaklığı olan halkalar, damarlı kesitler, eğik elipsler
  * yanıltıcı nesneler
* **Test verisi:** Eğitimde hiç kullanılmamış 300 ayrı sahne (ayrı tohumlar).

| Ölçüt (sentetik test) | Klasik | Klasik + AI |
|---|---|---|
| Aday düzeyi kesinlik / duyarlılık | — | %97,5 / %97,0 (AUC 0,998) |
| Sahne düzeyi nesne kesinliği | %46,4 | **%98,1** |
| Sahne düzeyi duyarlılık | %88,1 | %91,6 |

**Tek gerçek kare:** Kullanıcının yüzüğü (`tests/data/yuzuk_kucuk.png`).
* AI açıkken yüzük hâlâ bulunuyor. AI skoru %100.
* Dış çap 80,9 px ölçülüyor. Bu değer AI'sız ölçümle aynı.
* Gözle tahmin edilen değer yaklaşık 87 px idi. Aradaki fark klasik kenar ölçümüne ait açık bir
  konu, AI ile ilgisi yok. Faz 2 kalibrasyonunda ve gerçek numunelerle incelenmeli.

**Sınırlar:**
* Sentetik sahneler gerçek kamera görüntüsü değildir. Model gerçek görüntülerde daha kötü
  çalışabilir.
* Tablodaki sayılar gerçek başarımı göstermez. Gerçek başarım ancak sizin etiketleyeceğiniz
  numunelerle ölçülebilir. Akış aşağıda.
* Model, klasik dedektörün **hiç bulamadığı** bir nesneyi bulamaz. Yalnızca var olan adayları
  ayıklar.

## 4. Veri toplama → etiketleme → eğitim → değerlendirme

1. **Numune:** Sol paneldeki **+ Numune** ile fiziksel kablo parçasını tanımlayın. Örnek kod: N01.
   Katalog kaydı seçerseniz beklenen tip otomatik ayarlanır.
2. **Kare yakalama:** Kamerayı açın. Farklı ışık, konum ve arka planla kare yakalayın (Boşluk tuşu).
3. **Etiketleme:** Araç çubuğundaki **Etiketle** düğmesine basın. Pencerede her aday numaralı daire
   olarak görünür. Gerçek nesneleri işaretli, yazı/gölge/parlamayı işaretsiz bırakıp kaydedin.
   * **Kayıt yeri:** `dataset/round_objects/`
   * **Dosyalar:** `images/*.png`, `labels/*.txt` (YOLO biçimi) ve `labels/*.json`. JSON dosyası
     numune kodunu, oturumu ve reddedilen kutuları tutar.
4. **Eğitim:** Yapay Zekâ sekmesindeki **Modeli eğit ve değerlendir** düğmesine basın.
   * **Süre:** Eğitim arka planda yaklaşık 20–60 sn sürer (veri miktarına göre). Kamera bu sırada çalışmaya devam eder.
   * **Veri:** Sentetik veri ve sizin verileriniz birlikte kullanılır. Gerçek verinin ağırlığı 3'tür.
   * **Sonuç:** Yeni model `models/round_verifier_user.npz` dosyasına yazılır ve hemen etkin olur.
5. **Değerlendirme:**
   * Kullanıcı görüntüleri **numune düzeyinde** bölünür (%30 test). Aynı kablonun görüntüleri hem
     eğitimde hem testte bulunmaz.
   * Numune bilgisi olmayan görüntü varsa rapor "sızıntı riski" uyarısı yazar.
   * En az 2, tercihen 5'ten fazla farklı numune gerekir.
6. **Geri alma:** **Yerleşik modele dön** düğmesi kullanıcı modelini tarihli bir yedeğe taşır ve
   yerleşik model yeniden etkin olur.

Komut satırından aynı işlem:

```bat
python -m tools.train_verifier --veri dataset\round_objects
python -m tools.train_verifier --sentetik --sahne 1500 --onbellek-yenile --is-parcacigi 4   :: yerleşik modeli yeniden üret
```

## 5. Çalışma alanı: proje → numune → oturum → ölçüm

Veriler `results/calisma_alani.sqlite` dosyasında tutulur. Kod: `workspace/project_db.py`.

* **Numune:** Fiziksel kablo parçası. Katalog kaydına bağlanabilir veya "katalog dışı" olarak
  işaretlenebilir.
* **Oturum:** Aynı kamera, ışık, mesafe ve ölçekle yapılan ölçüm grubu. Tekrarlanabilirlik bu
  grupla hesaplanır.
* **Referans ölçüm:** Kumpas veya mikrometre değerleri (dış çap, damar çapı, damar sayısı). Tekrar
  numarası otomatik verilir.
* **Ölçüm:** Araç çubuğundaki **Ölçümü kaydet** düğmesi (Ctrl+M) şunları yapar:
  * tam çözünürlüklü kare yakalar
  * kareyi `results/captures/<numune>/` klasörüne kaydeder
  * canlı sonucun tamamını JSON olarak veritabanına yazar
  * kaydı etkin oturuma ekler; oturum yoksa yenisini açar
  * Kayıtta mm değeri yalnızca ölçek varken bulunur. Ölçek yoksa alan NULL kalır, asla 0 yazılmaz.
* **Numune özeti:** Sol panelin altında görünür:
  * ölçüm sayısı
  * sistem ortalaması ve standart sapması
  * referans ortalaması
  * fark (sistem − referans)
* **Ölçüm geçmişi:** Alttaki sekmede bulunur.
  * Etkin numuneye göre filtrelenir.
  * Seçili ölçüm silinebilir.
  * Satıra çift tıklayınca görüntü açılır.
  * Kayıtlar CSV olarak dışa aktarılabilir.
  * **Doğrulama klasörüne aktar** düğmesi `validation/` aracının beklediği dört CSV'yi üretir.
    Rapor için `python -m tools.evaluate_validation <klasör>` komutunu çalıştırın.

## 6. Arayüz

* **Sol panel, Çalışma Alanı:** Proje → numune → oturum ağacı. Numune ekleme, oturum ekleme,
  referans ölçüm ekleme ve düzenleme buradan yapılır.
* **Orta alan, Canlı görüntü:** Bindirmeli görüntü ve altında büyük ölçüm satırı.
* **Sağ panel, Kontrol:** Kamera, Ölçüm ve Yapay Zekâ sekmeleri. Ölçüm sekmesinde canlı çap, ölçek
  ve katalog bulunur.
* **Alt panel, Veri:** Kablo Kataloğu, Bildirimler, Ölçüm Geçmişi, Yakalanan Kare ve Olay Günlüğü
  sekmeleri.
* **Araç çubuğu:**
  * Kamera: Tara, Aç, Kapat
  * Analiz: Canlı analiz (F5), Yeniden tara
  * Kayıt: Yakala (Boşluk), PNG (Ctrl+S), Ölçümü kaydet (Ctrl+M), Etiketle
  * Genel: Numune (Ctrl+N), Tema, Yerleşim
* **Menüler:** Dosya, Kamera, Ölçüm, Yapay Zekâ, Görünüm (tema ve panelleri aç/kapat), Yardım.
* **Durum çubuğu:**
  * durum
  * etkin numune ve oturum
  * ölçek ("TAHMİNİ" etiketiyle)
  * AI doğrulayıcının açık/kapalı durumu ve eşiği
  * kare boyutu
  * FPS
* **Tema:** Koyu veya açık. Seçim `results/arayuz.json` dosyasında saklanır.
* **Panel yerleşimi:** Paneller sürüklenip ayrılabilir. **Yerleşim** düğmesi varsayılan düzene
  döndürür.

## 7. Testler

* **Toplam:** 228 test geçti, iki kez çalıştırıldı. Donanım gerektiren 5 test atlandı.
* **Yeni testler:**
  * `tests/unit/test_ai_verifier.py`, `tests/unit/test_ai_training.py` ve
    `tests/unit/test_project_db.py`. Bunlar şunları denetliyor:
    * sentetik sahneler
    * öznitelikler
    * model kaydetme ve geri yükleme
    * uyumsuz modelin reddedilmesi
    * yerleşik modelin raporu
    * AI'nın çapı değiştirmemesi
    * gerçek yüzüğün bulunması
    * numune düzeyinde bölme ve sızıntı uyarısı
    * veritabanı kayıtları ve doğrulama dışa aktarımının `validation` aracıyla okunması
  * `tests/integration/test_workbench.py`. Bu test şunları denetliyor:
    * panel yerleşimi
    * temanın kaydedilmesi
    * yerleşik modelin varsayılan olarak etkin olması
    * numune olmadan kaydın engellenmesi
    * ölçüm kaydının geçmişe düşmesi
    * etiketlenen karenin veri setine yazılması
    * numunenin beklenen tipi ayarlaması
  * `tests/integration/test_camera_worker.py` içinde: doğrulayıcının kamera iş parçacığında
    çalışması.

## 8. Senden gerekenler

1. Programı Windows'ta açıp yeni arayüzü dene: `python main.py`.
2. Gerçek kablolarla 3–5 numune oluştur. Her birinden farklı ışıkta 5–10 kare yakala, etiketle ve
   modeli eğit. Rapordaki "Test numunelerinde" satırı, AI'nın gerçek kameranda ne kadar iyi
   çalıştığını gösteren ilk ölçüdür.
3. Faz 2 (doğrulanmış kalibrasyon) için onayın gerekiyor. O olmadan mm değerleri TAHMİNİ kalır.
