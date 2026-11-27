# Yuvarlak nesne tespiti, 2 saniyelik tarama, AI desteği ve katalog tablosu

Tarih: 27.11.2026. Kullanıcı isteği: "yüzüğümü bile ölçmüyor… en gelişmiş sistem olarak hazırla,
yapay zeka desteğini de ekle, kataloğu ekranda net göster, yuvarlak nesneleri her 2 sn'de bir
yeniden tarayarak yeni nesneler arasın."

Bu çalışma faz sırasının dışında, kullanıcı isteğiyle yapıldı. Doğrulanmış kalibrasyon (Faz 2)
hâlâ yok: mm değerleri yalnızca hızlı ölçekle ve **TAHMİNİ** etiketiyle gösterilir.

## 1. Yüzük neden bulunamıyordu (kök neden)

Eski yöntem çerçevedeki görüntüyü Otsu ile ikiye bölüp en büyük lekeyi alıyordu. Kullanıcının
karesinde (gri kâğıt üzerinde gümüş yüzük):

* yüzüğün aydınlık tarafı kâğıtla neredeyse aynı parlaklıktaydı,
* koyu taraf ve gölge tek bir **hilal** biçimli leke oluşturuyordu.

Hilalin dairesellik değeri 0,18 çıktı (eşik 0,80). Sonuç olarak nesne "yuvarlak değil" sayıldı
ve hiçbir şey ölçülmedi. Bu durum sentetik bir görüntüyle (`tools/make_synthetic.py:
metal_ring_on_paper`) yeniden üretildi, ardından düzeltildi.

## 2. Yeni yöntem (`image_processing/round_detector.py`)

Parlaklık eşiği yerine **kenar** kullanılıyor. Parlak ya da gölgeli bir yüzükte de kenarın büyük
kısmı görünür.

1. **Aday üretimi.** Görüntü en çok 800 px'e küçültülür, ardından CLAHE kontrast artırma ve
   gürültü süzme uygulanır. Adaylar dört kaynaktan toplanıp birleştirilir:
   * iki farklı Hough çember dönüşümü,
   * Canny kenarlarından kontur ve elips uydurma,
   * Otsu lekeleri,
   * (isteğe bağlı) AI modelinin önerileri.
2. **Işınsal kenar ölçümü.** Aday merkezden 120 ışın çıkar. Her ışın boyunca gradyan tepeleri
   alt piksel duyarlılıkla bulunur.
3. **Sağlam uydurma.** RANSAC ile çember bulunur, ardından elipse büyütülür. Aykırı noktalar
   MAD ile atılır. Aynı merkezli ikinci bir kenar varsa iç çap (halka/yüzük) olarak raporlanır.
4. **Eleme.**
   * Aynı nesnenin gölgesi ikinci bir nesne sayılmaz.
   * Görüntüdeki küçük yuvarlaklar (yazıdaki "O" harfi, toz) birincil nesne olmaz. Sınır,
     çerçevenin kısa kenarının %4'üdür.
   * Düşük güvenli bir yuvarlak ile çerçeveyi boydan boya geçen net bir kablo aynı anda
     görülürse yan görünüş ölçümü önceliklidir.
5. **Durum kodları.** Aşağıdaki durumlarda sonuç `LOW_CONFIDENCE` olur ve nedeni uyarı olarak
   yazılır:
   * kenarın %75'inden azı bulunduysa,
   * nesne eliptik görünüyorsa (kamera dik değil). Bu durumda çap olarak büyük eksen
     raporlanır.
   * nesne 100 px'ten küçük ve kenarı kesintiliyse.

   İç sınır bulunamazsa iç çap `NOT_VISIBLE` olur. Değer tahmin edilmez.

Ekranda her nesnenin dış kenarı düz, iç kenarı kesikli elips olarak çizilir ve bir numara alır.
Ana nesne durum renginde (yeşil, sarı ya da kırmızı), diğerleri mavi gösterilir.

## 3. Her 2 saniyede bir yeniden tarama (`RoundTracker`)

* **Tam tarama:** varsayılan olarak 2 saniyede bir yapılır ve yeni nesneleri bulur. Aralık
  ekrandan 0,5–30 sn arasında ayarlanabilir. "Şimdi yeniden tara" düğmesi taramayı hemen yapar.
* **Takip:** aradaki karelerde yalnızca bilinen nesneler yeniden ölçülür ve nesne numaraları
  korunur.
* **Nesne kaybolursa** bir sonraki karede beklemeden tam tarama yapılır.

| Ölçülen süre (geliştirme makinesi, 4 çekirdek) | Değer |
|---|---|
| Tam tarama, 1152×648 px çerçeve | ≈ 160–210 ms |
| Tam tarama, 640×480 görüntü | ≈ 200–320 ms |
| Takip karesi | ≈ 15–20 ms |

Analiz kamera iş parçacığında çalışır. Arayüz donmaz.

## 4. Doğruluk (sentetik test, gerçek kamera değil)

Gri dokulu kâğıt üzerinde gölgeli metal halka kullanıldı: 4 boyut (60/100/160/240 px) × 3 eğiklik
(1,00 / 0,97 / 0,94) × 4 konum, toplam 48 görüntü.

| Durum | Sonuç |
|---|---|
| Tespit | 48/48 (kaçırılan yok) |
| Dış çap ≥ 100 px, dik bakış | hata ≤ 0,9 px |
| Dış çap ≥ 100 px, eğik | hata ≤ 1,15 px |
| Dış çap 60 px | 4–9 px'e varan hata. Bu nedenle `LOW_CONFIDENCE` ve "kamerayı yaklaştırın" uyarısı verilir. |
| Dolu disk 30–250 px | hata ≤ 0,25 px |
| Kullanıcının gerçek yüzük karesi (`tests/data/yuzuk_kucuk.png`) | bulundu, dış çap ≈ 87–88 px. İç kenar dış kenarla eş merkezli değil, bu yüzden iç çap `NOT_VISIBLE`. |

İç kenarın eş merkezli çıkmaması yüzüğün yüksekliğinden kaynaklanan bir perspektif etkisidir:
kamera iç duvarı da görür.

**Öneri:** Ölçülecek nesne görüntüde en az **100 px** çapında olmalı. Kamera nesneye **dik**
tutulmalı. Yüzük ya da kesit için düz, mat ve nesneden belirgin farklı bir zemin seçilmeli. En iyi
sonuç arkadan aydınlatmayla alınır.

## 5. Yapay zeka (AI) desteği — isteğe bağlı

* `ai/learned_detector.py`, `models/round_detector.onnx` dosyasını OpenCV DNN ile çalıştırır.
  Model YOLOv8/YOLO11 biçiminde olmalıdır. Ek paket gerekmez.
* AI **yalnızca nesnenin yerini önerir**. Çap her zaman yukarıdaki klasik kenar ölçümüyle
  hesaplanır. Bir model çapı "tahmin etmez".
* **Model dosyası projeyle gelmiyor.** Gerçek görüntüler olmadan eğitilmiş bir model güvenilir
  olmaz. Dosya yoksa ekranda "Model dosyası yok — klasik yöntem kullanılıyor" yazar
  (`MODEL_UNAVAILABLE`) ve sistem klasik yöntemle tam çalışır.
* **Kendi modelinizi oluşturma:**
  1. Kamerayı açın, nesneyi gösterin, **Görüntü Yakala** → **Yakalanan kareyi AI veri setine ekle**.
     Bulunan nesnelerin kutuları YOLO etiketi olarak `dataset/round_objects/` klasörüne yazılır.
     Etiketleri gerekirse bir etiketleme aracıyla düzeltin.
  2. Birkaç yüz çeşitli görüntü toplandıktan sonra eğitim paketini kurun ve modeli eğitin:

     ```bat
     pip install -r requirements-ml.txt
     python -m tools.train_round_detector --epochs 80
     ```

     Model `models/round_detector.onnx` olarak dışa aktarılır.
  3. Programı yeniden açın ve "Yapay zekâ önerilerini kullan" kutusunu işaretleyin.

## 6. Kablo kataloğu ekranı (`interface/catalog_panel.py`)

Alt bölümdeki **Kablo Kataloğu** sekmesi 102 tipin tamamını tablo olarak gösterir.

* **Sütunlar:** tanım, nominal/min/maks dış çap, aile, kategori, standart, gerilim, açıklama,
  doğrulama durumu. Başlığa tıklanınca tablo sıralanır.
* **Arama:** örneğin "NYM 3x2,5", "koaksiyel", "Cat6". **Kategori filtresi** ve
  **Yalnızca ölçüme uyanlar** kutusu da var.
* **Renkler:**
  * yeşil: ölçüm tipin aralığında,
  * sarı: sınırda,
  * kalın: beklenen tip.
* Ölçüm değişince tablo ilk uyan tipe kendiliğinden kayar. Satıra çift tıklanınca o tip
  "beklenen kablo" olarak seçilir.
* Katalog değerleri nominaldir ve doğrulanmamıştır (`verified=false`). Uyarı metni tablonun
  altında sürekli görünür.

## 7. Test sırasında bulunan ve düzeltilen hatalar

* Sahte kameradaki "SAHTE KAMERA" yazısının **O harfi** yuvarlak nesne sanılıyor, kablo ölçümünün
  yerine geçiyordu (karelerin %13'ünde). Bölüm 2'deki küçük nesne sınırı ve yan görünüş önceliği
  bunu düzeltti.
* Katalog vurgusu her ölçümde tabloyu yeniden ölçtürüyordu. Bu, arayüzü kilitliyor ve analiz
  süresini 6 saniyeye çıkarabiliyordu. Artık yalnızca durumu değişen satırlar boyanıyor.
  Entegrasyon testleri 14 sn'den 6 sn'ye indi.
* Ekranda tek noktalı (TAHMİNİ) ölçekte "± 0,00 mm" gösteriliyordu. Bu değer yalnızca kenar
  saçılımıdır ve ölçek hatasını içermez, bu yüzden TAHMİNİ değerlerde ± artık gösterilmiyor.
  Değer JSON üstverisinde açıklamasıyla duruyor.
* Nesne yokken izleyici her karede tam tarama yapıyordu. Artık 2 saniyelik aralığı bekliyor.

## 8. Testler

179 test geçiyor, 5 donanım testi atlanıyor. Yeni testler:

* `tests/unit/test_round_detector.py`:
  * metal halka (3 boyut), iç ve dış çap, gölge,
  * eğik halka, dolu disk, gerçek yüzük karesi, boş kâğıt,
  * yan görünüş, yazı harfi hatası, küçük halka uyarısı,
  * takip: 2 sn tarama, kimlik koruma, kayıpta yeniden tarama, nesne yokken bekleme,
    AI aday kaynağı.
* `tests/unit/test_learned_detector.py`:
  * model yok ya da bozuk dosya → klasik yöntem,
  * YOLO çıktısı çözme ve NMS,
  * veri seti yazma.
* `tests/integration/test_catalog_panel.py`: arama, kategori, vurgulama, çift tık.
* `tests/integration/test_camera_worker.py`: yuvarlak nesnede tam tarama/takip döngüsü,
  "Şimdi yeniden tara", AI yokken geri düşme.

## 9. Gerçek kamerada sizin denemeniz gerekenler

1. `python main.py`, ardından **Canlı Çap ve Katalog** sekmesi → **Canlı çap analizi**.
2. Yüzüğü kâğıda koyun. Kamera dik olsun ve yüzük görüntüde en az 100 px çapında görünsün.
   Yeşil ya da sarı elips çiziliyor mu, nesne listesine düşüyor mu, bakın.
3. Yüzüğü çıkarıp başka bir yuvarlak nesne koyun. En geç 2 sn içinde bulunmalı.
4. Sonuç yanlışsa **Görüntü Yakala → PNG Kaydet** ile kareyi bana gönderin. O kare test verisine
   eklenir.

`python main.py --fake-camera` ile kamerasız deneme yapılabilir. Kamera 2, gri kâğıt üzerinde
gölgeli yüzük gösterir.

Ekran görüntüleri: `docs/yuzuk_tespiti_ve_katalog.png`, `docs/yan_gorunus_katalog_tablosu.png`.
