# CABLE VISION ANALYZER

## Proje Gereksinimleri ve Mühendislik Şartnamesi

**Belge adı:** `PROJE_GEREKSINIMLERI.md`\
**Proje adı:** Cable Vision Analyzer -- Kablo Çapı ve Sargı Analiz
Sistemi\
**Belge sürümü:** 1.0\
**Durum:** İlk teknik gereksinim taslağı

------------------------------------------------------------------------

## 1. Projenin Tanımı

Cable Vision Analyzer; normal bir USB kamera veya bilgisayarın dahili
kamerasından alınan görüntüler üzerinden kabloların gözlemlenebilir
geometrik özelliklerini analiz etmek amacıyla geliştirilecek masaüstü
yazılımıdır.

Sistem, kullanıcı tarafından kameranın görüş alanına yerleştirilen
kablonun görüntüsünü alacak; uygun optik koşullar sağlandığında kablonun
dış çapını ve görüntüde iç sınırları görülebiliyorsa iç çapını ölçecek;
kablonun sargı/desen türünü sınıflandırmaya ve sargı geometrisini
hesaplamaya çalışacaktır.

Yazılım yalnızca nesne tanıma uygulaması değildir. Hedef; kalibrasyonu
yapılabilen, ölçüm sonuçları doğrulanabilen, belirsizlikleri
raporlayabilen ve modüler biçimde geliştirilebilen bir bilgisayarlı görü
mühendislik aracıdır.

### 1.1 Temel hedefler

1.  Kamera üzerinden canlı görüntü almak.
2.  Görüntüde analiz edilecek kablo bölgesini tespit etmek.
3.  Uygun görüntü koşullarında dış çapı milimetre cinsinden ölçmek.
4.  İç sınır optik olarak görünür olduğunda iç çapı ölçmek.
5.  Birden fazla sargı/desen türünü sınıflandırmak.
6.  Uygun desenlerde sargı açısı, adımı ve aralığı gibi geometrik
    özellikleri hesaplamak.
7.  Analiz sonuçlarını görüntü üzerinde görselleştirmek.
8.  Analizleri kaydetmek ve raporlamak.
9.  Her ölçümün kalibrasyon ve güvenilirlik durumunu açıkça göstermek.

### 1.2 Kapsam dışı veya henüz doğrulanmamış hedefler

Aşağıdaki kabiliyetler, gerekli görüntüleme donanımı ve numune koşulları
doğrulanmadan garanti edilmiş özellikler olarak kabul edilmemelidir:

-   Kablonun dışından bakarak görünmeyen iç çapı belirlemek.
-   Tek bir normal kamera görüntüsünden her yönde ve her derinlikte
    doğru fiziksel ölçüm çıkarmak.
-   Görüntüde ayırt edilemeyen sargı türlerini kesin biçimde
    sınıflandırmak.
-   Eğitim verisi olmadan eğitilmiş bir yapay zekâ modeli varmış gibi
    sonuç üretmek.
-   Kalibrasyon yapılmadan piksel ölçüsünü milimetre olarak sunmak.

Bu durumlarda yazılım ölçüm üretmek yerine neden ölçüm yapamadığını
açıklamalıdır.

------------------------------------------------------------------------

## 2. Kullanıcı ve Kullanım Senaryosu

### 2.1 Temel kullanım akışı

1.  Kullanıcı kamerayı bilgisayara bağlar.
2.  Yazılım kamerayı seçer ve canlı görüntüyü başlatır.
3.  Kullanıcı kabloyu kameranın görüş alanına yerleştirir.
4.  Sistem görüntü kalitesini ve kablonun analiz için uygunluğunu
    kontrol eder.
5.  Kullanıcı tek kare yakalar veya destekleniyorsa canlı analiz modunu
    seçer.
6.  Görüntü ön işleme ve kablo segmentasyonu yapılır.
7.  Dış çap analizi gerçekleştirilir.
8.  İç sınır görünüyorsa iç çap analizi denenir.
9.  Sargı deseni analiz edilir ve desteklenen sınıflardan biri atanır.
10. Ölçüm ve sınıflandırma sonuçları arayüzde gösterilir.
11. Kullanıcı isterse sonucu kaydeder ve PDF raporu oluşturur.

### 2.2 İlk sürüm için çalışma modu

İlk sürümde **tek kare üzerinden analiz** temel çalışma modu olmalıdır.
Canlı kamera görüntüsü gösterilebilir; ancak ölçüm, kullanıcı tarafından
yakalanan sabit kare üzerinde yapılmalıdır. Bu yaklaşım hareket
bulanıklığı ve değişken görüntü koşullarının etkisini azaltır.

Canlı/ardışık analiz, tek kare analizinin doğruluğu doğrulandıktan sonra
eklenebilir.

------------------------------------------------------------------------

## 3. Teknik Platform ve Teknolojiler

### 3.1 Ana platform

-   Programlama dili: Python 3.12
-   Masaüstü arayüzü: PyQt5
-   Kamera ve görüntü işleme: OpenCV
-   Sayısal hesaplama: NumPy
-   Bilimsel hesaplama: SciPy
-   İleri görüntü işleme: scikit-image
-   Veri saklama: SQLite
-   Veri analizi: Pandas
-   Grafikler: Matplotlib
-   Test: Pytest

### 3.2 Makine öğrenmesi ve derin öğrenme

Gerekli olduğu doğrulandıktan sonra aşağıdaki araçlar kullanılabilir:

-   PyTorch
-   Ultralytics YOLO
-   scikit-learn

YOLO her problem için varsayılan çözüm olarak kullanılmamalıdır. Kablo
sınırlarının ve ölçüm geometrisinin çıkarılmasında klasik görüntü işleme
daha basit, açıklanabilir ve yeterli olabilir. Derin öğrenme; özellikle
karmaşık arka plan, değişken görünüm veya sargı sınıflandırması gibi
alanlarda veri ve test sonuçlarıyla gerekçelendirilmelidir.

### 3.3 Bağımlılık yönetimi

-   Bağımlılıklar `requirements.txt` dosyasında listelenmelidir.
-   Paket sürümleri kullanılan Python sürümüyle uyumlu olmalıdır.
-   Kullanılmayan paketler projeye eklenmemelidir.
-   Sanal ortam kullanımı README dosyasında açıklanmalıdır.
-   Kurulum ve çalıştırma komutları belgelenmelidir.

------------------------------------------------------------------------

## 4. Sistem Mimarisi

Yazılım aşağıdaki bağımsız modüllere ayrılmalıdır:

1.  Kamera yönetimi
2.  Kamera kalibrasyonu
3.  Görüntü ön işleme
4.  Kablo tespiti ve segmentasyonu
5.  Dış çap ölçümü
6.  İç çap ölçümü
7.  Sargı özellik çıkarımı
8.  Sargı sınıflandırması
9.  Geometrik hesaplama
10. Sonuç değerlendirme
11. Kullanıcı arayüzü
12. Veritabanı
13. Raporlama
14. Loglama ve test

### 4.1 Modüller arası veri akışı

`Kamera → Kare yakalama → Görüntü kalite kontrolü → Ön işleme → Kablo ROI/segmentasyon → Kalibrasyon ve geometri → Çap ölçümü + sargı analizi → Sonuç doğrulama → Arayüz → Kayıt/Rapor`

Modüller arası veri aktarımı açık veri yapılarıyla yapılmalıdır. Görüntü
işleme algoritmaları doğrudan arayüz bileşenlerine bağımlı olmamalıdır.

### 4.2 Ortak analiz sonucu veri yapısı

Her analiz, en azından aşağıdaki alanları içeren standart bir sonuç
nesnesi döndürmelidir:

-   `analysis_id`
-   `timestamp`
-   `image_path` veya görüntü referansı
-   `camera_id`
-   `calibration_id`
-   `outer_diameter_mm`
-   `inner_diameter_mm`
-   `winding_class`
-   `winding_confidence`
-   `winding_angle_deg`
-   `winding_pitch_mm`
-   `winding_spacing_mm`
-   `measurement_status`
-   `warnings`
-   `processing_time_ms`

Ölçülemeyen sayısal alanlar için uydurma değer kullanılmamalı;
`None`/`NULL` ve açıklayıcı durum kodu kullanılmalıdır. Alanlar, ilgili
algoritma doğrulanana kadar opsiyonel olmalıdır.

------------------------------------------------------------------------

## 5. Kamera Yönetimi

Kamera modülü OpenCV üzerinden USB veya dahili kameraya erişmelidir.

### 5.1 Gereksinimler

-   Kullanılabilir kamera aygıtlarını deneme yoluyla listeleme/seçme.
-   Kamera bağlantısını açma ve kapatma.
-   Çözünürlük ayarlama ve gerçek desteklenen çözünürlüğü doğrulama.
-   Kare yakalama.
-   Canlı görüntüyü arayüze iletme.
-   FPS ve kare boyutu bilgilerini gösterme.
-   Kamera bağlantısı kesilirse kontrollü hata üretme.
-   Kamera kaynaklarını uygulama kapanırken serbest bırakma.

### 5.2 İş parçacığı yönetimi

Kamera okuma ve görüntü işleme işlemleri PyQt5 ana arayüz iş parçacığını
bloke etmemelidir. `QThread`, sinyal-slot mekanizması veya uygun bir iş
kuyruğu kullanılmalıdır.

Kamera kaynağının aynı anda birden fazla modül tarafından kontrol
edilmesi engellenmelidir.

### 5.3 Görüntü kalitesi kontrolleri

Analizden önce aşağıdaki durumlar kontrol edilmelidir:

-   Aşırı bulanıklık
-   Düşük ışık
-   Aşırı pozlama
-   Yetersiz çözünürlük
-   Hareket bulanıklığı
-   Kablonun görüntü sınırlarının dışında kalması
-   Kablonun analiz alanında yeterince büyük görünmemesi

Kalite kontrol başarısızsa kullanıcıya anlaşılır uyarı verilmeli ve
gerekirse analiz engellenmelidir.

------------------------------------------------------------------------

## 6. Kamera Kalibrasyonu ve Ölçeklendirme

Gerçek dünya birimlerinde ölçüm yapılabilmesi için piksel koordinatları
ile fiziksel uzunluk arasındaki ilişki kurulmalıdır.

### 6.1 Basit ölçek kalibrasyonu

Aynı ölçüm düzleminde bulunan, bilinen uzunlukta bir referans
kullanıldığında:

`K = L_ref_mm / L_ref_px`

Burada:

-   `K`: mm/piksel ölçek katsayısı
-   `L_ref_mm`: referansın bilinen fiziksel uzunluğu
-   `L_ref_px`: görüntüde ölçülen piksel uzunluğu

Çap dönüşümü:

`D_mm = D_px × K`

Bu yöntem yalnızca referans ile ölçülen kablo sınırları aynı düzlemde ve
benzer derinlikte olduğunda geçerlidir. Tek bir ölçek katsayısı, farklı
kamera mesafelerindeki nesneler için otomatik olarak geçerli kabul
edilmemelidir.

### 6.2 Kalibrasyon gereksinimleri

-   Kalibrasyon adımları kullanıcı arayüzünden yürütülebilmelidir.
-   Kalibrasyon referansı ve bilinen ölçüsü kaydedilmelidir.
-   Kalibrasyonun hangi kamera, çözünürlük ve optik düzen için yapıldığı
    saklanmalıdır.
-   Kamera çözünürlüğü, odak, zoom veya kamera-numune mesafesi
    değiştiğinde yeniden kalibrasyon gerekip gerekmediği kontrol
    edilmelidir.
-   Lens distorsiyonu ölçümü etkiliyorsa kamera kalibrasyonu ve
    distorsiyon düzeltmesi uygulanmalıdır.
-   Kalibrasyon yapılmamışsa sonuçlar yalnızca piksel cinsinden
    gösterilmeli, mm cinsinden gerçek ölçüm olarak sunulmamalıdır.

### 6.3 Önerilen fiziksel düzen

Tekrarlanabilir ölçüm için:

-   Kamera sabit bir standa bağlanmalıdır.
-   Kablo ve kamera mümkün olduğunca sabit konumda tutulmalıdır.
-   Ölçüm alanı için kontrollü aydınlatma sağlanmalıdır.
-   Kablo, ölçüm düzlemine uygun biçimde yerleştirilmelidir.
-   Referans ölçek ölçüm düzlemine konulmalıdır.
-   Parlama ve gölgeyi azaltacak aydınlatma denenmelidir.

------------------------------------------------------------------------

## 7. Görüntü Ön İşleme

Ön işleme modülü ham görüntüyü analiz için uygun hâle getirmelidir.

### 7.1 Değerlendirilecek işlemler

-   BGR/RGB renk dönüşümü
-   Gri ton dönüşümü
-   Gaussian Blur
-   Median Blur
-   CLAHE
-   Adaptive Threshold
-   Otsu Threshold
-   Canny kenar tespiti
-   Morphological Opening
-   Morphological Closing
-   Kontur analizi
-   ROI belirleme
-   Perspektif düzeltme
-   Lens distorsiyonu düzeltme

### 7.2 Algoritma seçimi

Bütün işlemler her görüntüye sabit biçimde uygulanmamalıdır.
Algoritmalar gerçek numuneler üzerinde denenmeli; ölçüm sınırlarını en
tutarlı ortaya çıkaran işlem zinciri seçilmelidir.

Ham görüntü ve işlenmiş ara görüntüler hata ayıklama için saklanabilmeli
veya arayüzde karşılaştırmalı gösterilebilmelidir.

------------------------------------------------------------------------

## 8. Kablo Tespiti ve Segmentasyonu

Sistem görüntüde kabloya ait alanı belirlemeli ve analiz bölgesini diğer
nesnelerden ayırmalıdır.

### 8.1 İlk yaklaşım

İlk prototipte aşağıdaki klasik yöntemler değerlendirilmelidir:

-   Renk tabanlı segmentasyon
-   Thresholding
-   Kontur tespiti
-   Kenar tespiti
-   ROI tabanlı analiz
-   Morfolojik işlemler

### 8.2 İleri yaklaşım

Klasik yöntemler farklı arka planlarda veya karmaşık kablo yüzeylerinde
yeterli olmazsa öğrenilmiş segmentasyon/tanımlama modeli
değerlendirilebilir.

Model kullanılacaksa: - Veri seti toplanmalı. - Etiketleme yöntemi
belirlenmeli. - Eğitim/doğrulama/test kümeleri ayrılmalı. - Model
performansı ölçülmeli. - Model dosyası ve sürümü kayıt altına
alınmalıdır.

Birden fazla kablo algılanırsa kullanıcıdan analiz edilecek kabloyu
seçmesi istenebilmelidir.

------------------------------------------------------------------------

## 9. Dış Çap Ölçümü

Dış çap ölçümü, sistemin temel ölçüm fonksiyonudur.

### 9.1 Önerilen algoritma

1.  Kablo maskesini veya sınır konturunu elde et.
2.  Ölçüm yapılacak kablo bölümünü seç.
3.  Kablo merkez eksenini belirle.
4.  Eksen boyunca birden fazla ölçüm konumu oluştur.
5.  Her konumda eksene dik kesit doğrultusunu hesapla.
6.  Kesit doğrultusunda iki dış sınır arasındaki piksel mesafesini ölç.
7.  Kalibrasyon katsayısı uygunsa piksel değerini mm'ye dönüştür.
8.  Ölçüm noktalarının dağılımını ve aykırı değerlerini incele.
9.  Ortalama, minimum, maksimum ve standart sapmayı raporla.

Kablo doğrusal değilse veya görüntü düzlemine göre açılıysa basit yatay
piksel genişliği kullanmak yerine yerel eksene dik ölçüm yapılmalıdır.

### 9.2 Sonuçlar

-   Ortalama dış çap (mm)
-   Minimum dış çap (mm)
-   Maksimum dış çap (mm)
-   Standart sapma (mm)
-   Ölçüm noktası sayısı
-   Ölçüm durumu
-   Kalibrasyon bilgisi
-   Görüntü üzerinde ölçüm çizgileri

Algoritma sınırları güvenilir bulamazsa sonuç geçersiz olarak
işaretlenmelidir.

------------------------------------------------------------------------

## 10. İç Çap Ölçümü

İç çap, yalnızca iç sınır görüntüde optik olarak ayırt edilebildiğinde
ölçülmelidir.

### 10.1 Geçerli görüntüleme durumları

-   Kablo/boru uç kesitinin kameraya gösterilmesi.
-   İç boşluğun doğrudan görülebildiği uygun optik yerleşim.
-   İç ve dış sınırın yeterli kontrastla ayrıldığı görüntüler.

### 10.2 Algoritma yaklaşımı

1.  Kesit bölgesini tespit et.
2.  Dış sınırı belirle.
3.  İç boşluğun sınırını ayrı segmentasyonla çıkar.
4.  İç konturun geometrik merkezini ve çapını hesapla.
5.  Dairesellik ve sınır kalitesini kontrol et.
6.  Kalibrasyon uygunsa mm cinsinden raporla.

İç sınır görünmüyorsa iç çap tahmin edilmemelidir. Arayüzde "İç sınır
görüntüde tespit edilemedi; iç çap ölçülemedi" uyarısı gösterilmelidir.

İç çap ölçümü, dış çap ölçümünden bağımsız bir sonuç ve geçerlilik
durumuna sahip olmalıdır.

------------------------------------------------------------------------

## 11. Sargı Türü Analizi

Sistem birden fazla sargı/desen türünü ayırt etmeyi hedefler.

İlk değerlendirme sınıfları:

1.  Spiral/helezonik sargı
2.  Örgülü sargı
3.  Paralel sargı
4.  Çapraz sargı
5.  Diğer/bilinmeyen

Bu liste başlangıç taslağıdır. Gerçek kablo örnekleri görülmeden
sınıfların nihai olduğu kabul edilmemelidir. Kullanıcıdan alınacak örnek
fotoğraflarla sınıf tanımları netleştirilmelidir.

### 11.1 Klasik görüntü işleme ile özellik çıkarımı

Aşağıdaki yöntemleri değerlendir:

-   Hough Line Transform
-   Gabor filtreleri
-   Local Binary Patterns (LBP)
-   Fourier tabanlı frekans analizi
-   Kenar yönelim histogramları
-   Doku ve yönelim analizi
-   Tekrarlanan desen aralığı analizi

Her yöntemin hangi sargı türünde işe yaradığı deneysel olarak
değerlendirilmelidir.

### 11.2 Sargı geometrisi

Görüntü ve kablo ekseni uygun biçimde belirlenebiliyorsa şu özellikler
hesaplanabilir:

-   Sargı çizgisi yönü
-   Kablo eksenine göre sargı açısı
-   Eksenel sargı adımı
-   Ardışık sargıların aralığı
-   Birim uzunluk başına tekrar sayısı
-   Desen düzenliliği
-   Sargı yönü

Sargı açısı tanımlanırken referans doğrultusu açıkça belirtilmelidir.
Örneğin açı, kablo merkez eksenine göre ölçülmelidir.

Sargı adımı, aynı sargı fazındaki ardışık tekrarların kablo ekseni
boyunca fiziksel uzaklığı olarak tanımlanmalıdır.

Görüntü perspektifi, kablonun dönüklüğü ve sargının üç boyutlu yapısı
ölçümü etkileyebilir. Gerekli düzeltmeler yapılmadan iki boyutlu
görüntüden üç boyutlu kesin ölçüm iddia edilmemelidir.

### 11.3 Makine öğrenmesi sınıflandırması

Klasik özellikler yeterli olmazsa denetimli sınıflandırma modeli
geliştirilebilir.

Gereksinimler:

-   Her sınıf için gerçek kablo fotoğrafları toplanmalı.
-   Görüntüler sınıflara göre etiketlenmeli.
-   Aynı fiziksel numunenin benzer kareleri eğitim ve test kümelerine
    dağıtılarak veri sızıntısı oluşturulmamalı.
-   Eğitim, doğrulama ve test kümeleri ayrılmalı.
-   Sınıf dengesizliği kontrol edilmeli.
-   Confusion matrix oluşturulmalı.
-   Precision, Recall, F1-score ve sınıf bazlı sonuçlar raporlanmalı.
-   Model sürümü ve eğitim veri seti bilgisi saklanmalı.

Eğitilmiş ve doğrulanmış model bulunmuyorsa arayüzde gerçek
sınıflandırma sonucu varmış gibi gösterim yapılmamalıdır.

------------------------------------------------------------------------

## 12. Sonuçların Güvenilirliği ve Ölçüm Belirsizliği

Sistem üç farklı kavramı birbirinden ayırmalıdır:

1.  **Ölçüm değeri:** Algoritmanın hesapladığı fiziksel değer.
2.  **Ölçüm belirsizliği:** Kalibrasyon, görüntü çözünürlüğü, sınır
    tespiti ve tekrarlı ölçümlere bağlı belirsizlik.
3.  **Sınıflandırma güveni:** Modelin bir sargı sınıfına ilişkin
    ürettiği skor.

Sınıflandırma güveni, ölçüm doğruluğu olarak sunulmamalıdır.

Ölçüm belirsizliği hesaplanmadan "%99 doğru" gibi iddialar
kullanılmamalıdır.

Ölçüm kalitesi yetersizse sonuç "geçersiz", "düşük güvenilirlik" veya
"yeniden görüntü alınmalı" şeklinde işaretlenmelidir.

------------------------------------------------------------------------

## 13. Grafiksel Kullanıcı Arayüzü

PyQt5 ile Türkçe, sade ve profesyonel bir masaüstü arayüzü geliştir.

### 13.1 Ana ekran

**Kamera paneli** - Canlı görüntü - Kamera seçimi - Kamera
başlat/durdur - Kare yakalama - Analiz başlatma

**Çap analiz paneli** - Dış çap - İç çap - Minimum/ortalama/maksimum
çap - Kalibrasyon durumu - Ölçüm geçerliliği

**Sargı analiz paneli** - Sargı türü - Sınıflandırma skoru - Sargı
açısı - Sargı adımı - Sargı aralığı

**Görüntü analiz paneli** - Orijinal görüntü - İşlenmiş görüntü - Kablo
maskesi/sınırları - Ölçüm çizgileri - Sargı yönelim işaretleri

**Kayıt paneli** - Geçmiş analizler - Tarih ve saat - Ölçüm sonuçları -
Görüntüye erişim - PDF raporu oluşturma

### 13.2 Arayüz ilkeleri

-   Arayüz ana iş parçacığı uzun işlemler nedeniyle donmamalıdır.
-   Kullanıcıya işlem durumu gösterilmelidir.
-   Hatalar anlaşılır Türkçe mesajlarla sunulmalıdır.
-   Ölçülemeyen alanlar açıkça belirtilmelidir.
-   Birim bilgileri her ölçümün yanında bulunmalıdır.
-   Orijinal görüntü ile analiz sonucu karşılaştırılabilmelidir.

------------------------------------------------------------------------

## 14. Veritabanı ve Kayıt

SQLite kullanılmalıdır.

Her analiz için aşağıdaki bilgiler saklanmalıdır:

-   Benzersiz analiz kimliği
-   Tarih ve saat
-   Kamera ve görüntü çözünürlüğü
-   Kalibrasyon kimliği/sürümü
-   Dış çap sonuçları
-   İç çap sonucu ve geçerlilik durumu
-   Sargı sınıfı
-   Sargı geometrisi
-   Sınıflandırma skoru
-   Ölçüm belirsizliği veya hesaplanamadığına ilişkin durum
-   Uyarılar
-   Orijinal ve işlenmiş görüntü dosyalarının yolları
-   Yazılım/model sürümü

Görüntü dosyalarının veritabanına doğrudan gömülmesi yerine dosya
sistemi üzerinde saklanıp yollarının veritabanında tutulması tercih
edilebilir.

------------------------------------------------------------------------

## 15. PDF Raporlama

PDF raporu Türkçe oluşturulmalıdır.

Raporda:

-   Proje ve analiz bilgileri
-   Analiz tarihi
-   Orijinal kablo görüntüsü
-   İşlenmiş görüntü
-   Dış çap sonuçları
-   İç çap sonucu veya ölçülememe nedeni
-   Sargı sınıfı
-   Hesaplanabilen sargı geometrisi
-   Kalibrasyon bilgisi
-   Ölçüm belirsizliği ve uyarılar
-   Yazılım sürümü

yer almalıdır.

Rapor, ölçülemeyen özellikleri boş veya sıfır değerle yanıltıcı biçimde
göstermemelidir.

------------------------------------------------------------------------

## 16. Hata Yönetimi ve Loglama

Aşağıdaki durumlar kontrollü ele alınmalıdır:

-   Kamera bulunamaması
-   Kamera açılamaması veya bağlantının kesilmesi
-   Bulanık görüntü
-   Yetersiz ışık
-   Aşırı parlama
-   Kablo tespit edilememesi
-   Birden fazla kablonun bulunması
-   Kalibrasyonun bulunmaması
-   İç sınırın görünmemesi
-   Sargı türünün belirlenememesi
-   Model dosyasının eksik olması
-   Veritabanı hatası
-   Rapor oluşturma hatası

Kullanıcı mesajları Türkçe ve anlaşılır olmalıdır. Teknik ayrıntılar log
dosyasında tutulmalıdır. Loglarda gereksiz kişisel veri saklanmamalıdır.

------------------------------------------------------------------------

## 17. Test ve Doğrulama Planı

### 17.1 Çap ölçümü doğrulaması

Farklı çaplara sahip gerçek kablo numuneleri kullanılmalıdır.

Her numunenin referans çapı kumpas veya mikrometre ile ölçülmelidir.
Yazılım ölçümüyle karşılaştırma yapılmalıdır.

Mutlak hata:

`E_abs = abs(D_measured - D_reference)`

Bağıl hata:

`E_rel_percent = (E_abs / D_reference) * 100`

Tekrarlı ölçümlerde ortalama, standart sapma ve ölçüm aralığı
hesaplanmalıdır.

Test raporunda: - Referans değer - Yazılım sonucu - Mutlak hata - Bağıl
hata - Tekrarlı ölçüm dağılımı - Kalibrasyon koşulları

bulunmalıdır.

### 17.2 Sargı sınıflandırma doğrulaması

-   Her sargı sınıfından gerçek örnekler toplanmalı.
-   Etiketler tutarlı tanımlanmalı.
-   Eğitim ve test verileri fiziksel numune bazında ayrılmalı.
-   Confusion matrix ve sınıf bazlı metrikler raporlanmalı.
-   Yanlış sınıflandırılan örnekler incelenmeli.

### 17.3 Yazılım testleri

-   Birim testleri
-   Modül entegrasyon testleri
-   Kamera bağlantı testleri
-   Kalibrasyon testleri
-   Ölçüm algoritması testleri
-   Veritabanı testleri
-   PDF rapor testleri
-   Arayüz hata senaryoları

Pytest kullanılmalıdır.

------------------------------------------------------------------------

## 18. Önerilen Proje Dosya Yapısı

``` text
CABLE_VISION_ANALYZER/
│
├── main.py
├── config.py
├── requirements.txt
├── README.md
├── CLAUDE.md
├── PROJE_GEREKSINIMLERI.md
│
├── camera/
│   ├── __init__.py
│   ├── camera_manager.py
│   └── calibration.py
│
├── image_processing/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── edge_detection.py
│   └── geometry.py
│
├── diameter/
│   ├── __init__.py
│   ├── outer_diameter.py
│   └── inner_diameter.py
│
├── winding/
│   ├── __init__.py
│   ├── pattern_analysis.py
│   ├── winding_classifier.py
│   └── feature_extraction.py
│
├── interface/
│   ├── __init__.py
│   ├── main_window.py
│   ├── camera_widget.py
│   └── result_panel.py
│
├── database/
│   ├── __init__.py
│   └── database_manager.py
│
├── reports/
│   ├── __init__.py
│   └── report_generator.py
│
├── models/
├── dataset/
├── logs/
├── results/
└── tests/
    ├── test_camera.py
    ├── test_calibration.py
    ├── test_diameter.py
    └── test_winding.py
```

Dosya yapısı ihtiyaçlara göre gerekçeli biçimde genişletilebilir. Her
klasörün sorumluluğu README veya proje dokümantasyonunda açıklanmalıdır.

------------------------------------------------------------------------

## 19. Geliştirme Aşamaları

Proje aşağıdaki aşamalarla geliştirilmelidir.

### Faz 0 --- Gereksinimlerin netleştirilmesi

-   Kablo numunelerinin ve sargı türlerinin tanımlanması
-   İç çapın hangi optik düzenekte gözlemleneceğinin netleştirilmesi
-   Kamera ve fiziksel ölçüm düzeninin belirlenmesi
-   Ölçüm hedeflerinin ve kabul kriterlerinin tanımlanması

### Faz 1 --- Kamera prototipi

-   Kamera bağlantısı
-   Canlı görüntü
-   Kare yakalama
-   Temel hata yönetimi

### Faz 2 --- Kalibrasyon

-   Referans ölçüyle ölçek kalibrasyonu
-   Kalibrasyon bilgilerinin kaydedilmesi
-   Gerekirse lens kalibrasyonu

### Faz 3 --- Kablo segmentasyonu

-   Kablo ROI tespiti
-   Sınır çıkarımı
-   Görüntü kalite kontrolleri

### Faz 4 --- Dış çap ölçümü

-   Merkez ekseni
-   Eksene dik kesitler
-   Çok noktalı ölçüm
-   Referans numunelerle test

### Faz 5 --- İç çap ölçümü

-   Kesit görüntüsü/uygun optik görüntüleme
-   İç sınır segmentasyonu
-   Ölçüm geçerlilik kontrolleri

### Faz 6 --- Sargı geometrisi

-   Desen yönü
-   Sargı açısı
-   Sargı adımı ve aralığı
-   Geometrik doğrulama

### Faz 7 --- Sargı sınıflandırması

-   Veri seti
-   Etiketleme
-   Klasik yöntemlerle başlangıç
-   Gerekirse model eğitimi
-   Performans değerlendirmesi

### Faz 8 --- Arayüz entegrasyonu

-   Kamera ve analiz panelleri
-   Sonuç görselleştirme
-   Kullanıcı uyarıları

### Faz 9 --- Kayıt ve raporlama

-   SQLite
-   Analiz geçmişi
-   PDF raporu

### Faz 10 --- Sistem doğrulama

-   Uçtan uca testler
-   Ölçüm doğruluğu raporu
-   Hata senaryoları
-   Performans iyileştirmeleri

Her fazın sonunda oluşturulan dosyalar, çalışan özellikler, test
sonuçları, bilinen eksikler ve sonraki fazın gereksinimleri
raporlanmalıdır.

------------------------------------------------------------------------

## 20. Mühendislik ve Kod Kalitesi Kuralları

1.  Bütün sistemi tek Python dosyasında yazma.
2.  Modüller arasında açık arayüzler tanımla.
3.  Fonksiyonları tek sorumluluk ilkesine göre tasarla.
4.  Anlamlı değişken ve fonksiyon isimleri kullan.
5.  Type hints ve docstring ekle.
6.  Hata yönetimi ve loglama uygula.
7.  Kullanılmayan bağımlılıkları ekleme.
8.  Kamera ve görüntü işleme görevlerini arayüz ana iş parçacığından
    ayır.
9.  Kalibrasyonsuz fiziksel ölçüm sunma.
10. Görünmeyen iç çapı tahmin etme.
11. Eğitilmemiş modeli eğitilmiş gibi gösterme.
12. Ölçüm belirsizliğini sınıflandırma güveniyle karıştırma.
13. Test edilmemiş özellikleri çalışıyor olarak beyan etme.
14. Çalışan modülleri gerekçesiz değiştirme.
15. Kod değişikliklerinden sonra ilgili testleri çalıştır.
16. Kullanıcı onayı olmadan mevcut proje dosyalarını topluca silme veya
    yeniden yapılandırma.
17. Teknik belirsizlikleri açıkça bildir ve gerekli soruları sor.
18. Gerçek ölçüm performansını deneysel sonuçlarla destekle.

------------------------------------------------------------------------

## 21. Claude İçin İlk Görev ve Çalışma Protokolü

Bu belgeyi proje için ana gereksinim şartnamesi olarak kabul et.

**İlk aşamada kod yazmaya başlama.**

Önce aşağıdaki çıktıları hazırla:

1.  Gereksinimlerin teknik değerlendirmesi
2.  Açıkta kalan sorular ve varsayımlar
3.  Kablo numuneleri için gerekli fotoğraf ve ölçüm koşulları
4.  İç çap ölçümü için gerekli optik düzenek
5.  Kamera kalibrasyon yöntemi
6.  Dış çap ölçüm algoritması
7.  Sargı türü sınıflandırma yaklaşımı
8.  Sargı geometrisi hesaplama yöntemi
9.  Modüller arası veri akış şeması
10. Risk analizi ve azaltma planı
11. Fazlara ayrılmış geliştirme planı
12. İlk prototip için kabul kriterleri

Teknik konularda birden fazla çözüm varsa alternatifleri avantaj,
dezavantaj, karmaşıklık ve ölçüm performansı açısından karşılaştır.

Belgede belirtilmeyen fiziksel özellikleri varsayarak kesinleştirme.
Özellikle sargı türlerinin gerçek tanımı, kablonun iç yapısı,
kamera-numune mesafesi ve ölçüm hassasiyeti konusunda kullanıcıdan bilgi
iste.

**İlk teknik raporu sunduktan sonra kullanıcı onayı bekle. Onay
alınmadan uygulama kodlamasına geçme.**

------------------------------------------------------------------------

## 22. İlk Prototip İçin Başarı Kriterleri

İlk prototipin başarılı sayılması için:

-   Kamera bağlantısı kararlı biçimde çalışmalıdır.
-   Kullanıcı görüntü yakalayabilmelidir.
-   Kalibrasyon adımı uygulanabilmelidir.
-   Kablo görüntüde ayrıştırılabilmelidir.
-   Dış çap, kalibre edilmiş ölçüm düzleminde hesaplanabilmelidir.
-   Ölçüm sonucu referans ölçümle karşılaştırılabilmelidir.
-   İç sınır görünmüyorsa iç çap ölçümü yapılmamalıdır.
-   Sargı analizi için görüntü ve özellik çıkarımı yapılabilmelidir.
-   Sonuçlar arayüzde ve loglarda açıkça gösterilmelidir.

Sayısal doğruluk hedefleri, gerçek kamera, optik düzenek ve referans
numuneler belirlendikten sonra tanımlanmalıdır.

------------------------------------------------------------------------

**NİHAİ PROJE HEDEFİ**

Gerçek kamera görüntülerinden kabloların gözlemlenebilir geometrik
özelliklerini analiz eden; kalibrasyonlu çap ölçümü yapabilen; birden
fazla sargı türünü sınıflandırabilen; ölçüm sonuçlarını doğrulayabilen
ve profesyonel raporlar üretebilen modüler bir mühendislik yazılımı
geliştirmek.
