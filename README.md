# Cable Vision Analyzer

USB/bilgisayar kamerasıyla kablo dış çapı, iç çapı (kesit görüntüsünden) ve
sargı geometrisini ölçmeyi hedefleyen masaüstü yazılımı.

**v0.15.2 (03.12.2026):** Windows'ta onnxruntime içe aktarılırken oluşan "access violation" çökmesine
karşı koruma: onnxruntime önce ayrı bir süreçte denenir; çalışıyorsa Qt'den önce yüklenir, çöküyorsa o oturumda
kapatılır ve modeller OpenCV dnn ile çalışır (program açılır). Elle kapatmak: `set CVA_NO_ONNXRUNTIME=1`.

**v0.15.1 (03.12.2026):** Başlangıç tanılaması: program açılırken her adımı konsola ve
`logs/cable_vision.log` dosyasına yazar, eksik/çakışan paketleri Türkçe mesajla bildirir, başlangıç hatasını
pencerede gösterir, yerel (DLL) çökmelerde yığın izini yazar. `python main.py --check` yalnızca ortamı denetler.
Python 3.11 ile de test edildi.

**v0.15 (02.12.2026):** Testler ve düzeltmeler: dik fikstür onayı (uç kesit ovalitesi), kesit analizinde pim
regresyonunun sabit terimi b, anomali sonucunun ölçüm kaydına yazılması; Python 3.12 ile de test edildi.
Ayrıntı: `docs/V015_TESTLER_VE_DUZELTMELER.md`.

**v0.14 (02.12.2026):** Arayüz entegrasyonu: kalibrasyon sihirbazı (satranç tahtası, pim regresyonu,
kayıt seçimi, kamera uyum denetimi), canlı mercek düzeltmesi, biçim/ovalite ve katalog sınırı paneli,
Model atölyesi (veri seti, eğitim, model kaydı, anomali ısı haritası). Uzun işler arka planda çalışır.
Ayrıntı: `docs/V014_ARAYUZ_ENTEGRASYONU.md`.

**v0.13 (02.12.2026):** Katalog şeması v2 (yalıtım/kılıf kalınlığı, ekran ve sargı türü, ovalite sınırı,
IEC madde referansı, alan bazlı kaynak), JSON içe/dışa aktarım (`python -m tools.catalog_io`) ve ölçüm
sonucunun katalogdaki sınırla belirsizlik dahil karşılaştırılması (UYGUN / UYGUN DEĞİL / BELİRSİZ). Eski
katalog veritabanı yedeklenip otomatik güncellenir. Ayrıntı: `docs/V013_KATALOG_SEMA_V2.md`.

**v0.12 (02.12.2026):** **Kalibrasyon modülü** (satranç tahtasıyla mercek bozulması, en az 3 pimle
ölçek regresyonu, belirsizlik bütçesi, kamera ayarı değişince ölçümü durduran kalibrasyon kaydı;
`python -m tools.calibrate`), uç kesitte **ovalite**, sargıda 3 yeni sınıf (bükümlü çift, konsantrik, folyo) ve
düşük güvende **BELİRSİZ** kararı, ResNet18 / MobileNetV3 **eğitim ve karşılaştırma** altyapısı
(`python -m tools.train_classifier`), **PatchCore-lite** anomali tespiti (yalnızca "anormal bölge").
Hepsi sentetik verilerle test edildi; gerçek doğruluk kullanıcı verisiyle doğrulanmalı.
Ayrıntı: `docs/V012_KALIBRASYON_VE_MODELLER.md`.

**v0.11 (02.12.2026):** Analiz sekmesi artık arka planda çalışır (arayüz donmaz); YOLO modelleri sınıf
listesi (.json) olmadan yüklenmez; NVIDIA GPU varsa ONNX çıkarımı CUDA'da, yoksa CPU'da. Gerçek veri için
**veri seti altyapısı**: klasör yapısı, görüntü manifesti (gerçek/sentetik/harici ayrımı), kalite kontrolü,
numune+oturum bazlı bölme, CVAT/COCO → YOLO dönüştürücü, göreve göre veri artırma ve sürümlü model kaydı
(`python -m tools.dataset_qc`, `python -m tools.cvat_to_yolo`). Ayrıntı: `docs/V011_VERI_SETI_VE_EGITIM.md`.

**v0.10 (01.12.2026):** Yapay zekâ **YOLO11** tabanlı: kablo yan görünüşü / uç kesit / damar
**segmentasyonu** (YOLO11n-seg) ve **sargı türü sınıflandırıcı** (YOLO11n-cls), torch gerekmeden ONNX ile
çalışır. **Simülasyon**: sanal kablo sanal kameraya gösterilir, uygulamanın analiz hattı çalışır, sonuç
bilinen gerçek değerle karşılaştırılır (menü *Simülasyon*, `python main.py --sim-camera`,
`python -m tools.simulate`). Tüm sonuçlar **sentetik**; ayrıntı `docs/V010_YOLO_VE_SIMULASYON.md`.

**v0.9 (28.11.2026):** "Öğrenilmiş aday önerici (YOLO biçimli ONNX dedektör)" artık **hazır modelle
gelir** ve kutucuk açılabilir. Model yalnızca sentetik görüntülerle eğitildi; kendi etiketlediğiniz
karelerle uygulama içinden yeniden eğitilebilir. Ayrıntı: `docs/V09_OGRENILMIS_DEDEKTOR.md`.

**v0.8 (28.11.2026):** kabloyu bulma sağlamlaştırıldı: görüntüde kabloya **tıklayarak seçme**,
**zemin öğrenme** (kablo yokken), **çoklu yöntem oylaması** (kenar, eşik, zemin farkı, renk) ve kareler
arası takip. Ayrıntı: `docs/V08_KABLO_BULMA.md`.

**v0.7 (28.11.2026):** kamera MJPG/30 FPS ister, canlı analiz ayrı iş parçacığında (önizleme
yavaşlamaz), canlı ölçümde kılıf damar yerine birincil seçilir, çerçeveyi aşan kablo uyarısı, uç kesitte
yeni çoklu damar bulucu (zarf çemberi reddi, iletken/renk/dizilim adayları, ton tabanlı renk adları).
Ayrıntı: `docs/V07_FPS_DIS_CAP_DAMAR.md`.

**Mevcut durum (v0.6): Faz 1 — kamera prototipi + canlı çap ön ölçümü (yuvarlak nesne/yüzük tespiti,
2 sn'de bir yeniden tarama), AI nesne doğrulayıcı (hazır model + uygulama içinden eğitim),
proje/numune/oturum çalışma alanı, SQLite kablo kataloğu (yalnızca kaynaklı veri), ayrı bildirim
sistemi, numune doğrulama altyapısı. v0.6 ile: sargı analizi, uç kesit (damar sayısı/çapları),
kılıf baskısı OCR, PDF rapor, kamerasız toplu analiz + Excel, odak/ışık göstergesi ve kare
ortalama (`docs/ANALIZ_MODULLERI.md`; sonuçlar yalnızca sentetik görüntülerle doğrulandı).**
Doğrulanmış kalibrasyon (Faz 2) henüz yok. Canlı çap piksel olarak ölçülür; mm yalnızca
"hızlı ölçek" alınırsa ve **TAHMİNİ** etiketiyle gösterilir. Ayrıntı:
`docs/CANLI_CAP_VE_KATALOG.md` ve `docs/YUVARLAK_NESNE_VE_AI.md`.

## Kurulum (Windows 10/11, Python 3.12)

```bat
cd CABLE_VISION_ANALYZER
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
:: isteğe bağlı OCR (kılıf baskısı okuma):
pip install -r requirements-ocr.txt
pip install --no-deps rapidocr-onnxruntime==1.2.3
:: isteğe bağlı: dedektörü kendi karelerinizle eğitmek için (hazır dedektör bunsuz çalışır)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
```

Python 3.11 de çalışır (`py -3.11 -m venv .venv`). Paketler hangi Python ile çalıştırılacaksa **o** Python'a
kurulmalıdır; VS Code'da sağ alttaki yorumlayıcı `.venv` olmalıdır.

En kolay yol: proje klasöründeki **`BASLAT.bat`** dosyasına çift tıklayın. İlk açılışta `.venv` kurulur ve
paketler **sabit sürümlerle** (`requirements-lock.txt`) yüklenir; program hata ile kapanırsa pencere açık kalır
ve varsa yerel çökme kaydı (`logs\cokme_kaydi.log`) ekrana yazılır. `BASLAT.bat --fake-camera` kamerasız açar,
`BASLAT.bat --onar` sanal ortamı silip baştan kurar. Kurulum ayrıntısı `logs\kurulum.log` dosyasındadır.

### v0.29 (Sade arayüz: tam sayfa sekmeler)

Ana pencere artık tek ekrana sıkışmış paneller yerine **tam sayfa sekmelerden** oluşur: 🏠 Ana Sayfa, 📷 Ölçüm,
🔬 Analiz, 📚 Katalog, ⚡ Hat Hesabı, 📈 Geçmiş ve Raporlar, 🏭 Üretim, ⚙ Ayarlar. Tasarım önceki KabloSeç
uygulamasından alındı (üst başlık, turkuaz çizgi, koyu lacivert tema). Üstteki **adım göstergesi**
(1 Kamera → 2 Ölçek → 3 Ölçüm → 4 Kayıt / Rapor) sıradaki işi yazar. **Ana Sayfa**'da durum kartları ve
"Kablo çapını ölç" gibi tek tıkla iş kutucukları vardır; "Kablo çapını ölç" kamerayı tarar, açar ve canlı
analizi başlatır. **Katalog** sayfası KabloSeç düzenindedir: özet kartları, arama + aile / iletken / kategori /
üretici süzgeçleri, **＋ Ekle / ✎ Düzenle / 🗑 Sil**, sade tablo ve sağda ayrıntı kartı. Elle eklenen kayıtta
ölçü varsa üretici, belge ve veri kaynağı zorunludur. **Ayarlar** sayfası menülere dağılmış ayarları (tema, dil,
mod, kalibrasyon, kullanıcı, rapor şablonu, kamera) tek yerde toplar. Ayrıntı: `docs/V029_SADE_ARAYUZ.md`.

### v0.28 (Tahmini kablo ve genişletilmiş katalog)

Canlı çap ölçümünde ölçülen dış çapa uyan kablo artık ekranda yazılır: görüntüde sarı çerçevenin altında
**"Tahmini kablo: …"** satırı ve Ölçüm sekmesinde **Tahmini Kablo** kutusu (basit modda da görünür). Aynı çapa
uyan başka kablo tipleri sayısıyla birlikte gösterilir; **Aile süzgeci** ile yalnızca bir aile (ör. NYM)
seçilebilir. Uç kesit analizinden sonra damar sayısı tahmini daraltır. Tahmin kaydedilen ölçüme ve PDF raporuna
yazılır. Katalog HES Enerji Kabloları Ürün Kataloğu ve ICEM ürün sayfalarından aktarılan verilerle
**1.895 kaynaklı kayda (41 aile)** çıkarıldı; yeni veriler mevcut kurulumun kataloğuna kendiliğinden eklenir.
Ayrıntı: `docs/V028_TAHMINI_KABLO.md`.

### v0.27 (Hat hesabında kablo tipleri)

Hat hesabında kablo tipi seçilebilir (NYY/YVV, N2XY, N2XH, NYM, NYA/NYAF, H07RN-F, H1Z2Z2-K solar DC ve
diğerleri, 15 tip). Uygun olmayan kullanım (ör. NYM toprağa) reddedilir. Üretici veri sayfası CSV/Excel ile
içe aktarılabilir ve standart tablonun önüne geçer. Her sonuçta veri güveni (ÜRETİCİ VERİSİ / STANDART TABLO /
VARSAYIMLI / VERİ YOK) ve duyarlılık (SINIRDA) gösterilir. Türkiye yönetmeliği gerilim düşümü sınırları
(%1,5 / %3 / %5) hazır seçenektir. Ayrıntı: `docs/V027_KABLO_TIPLERI.md`.

### v0.26 (Hat hesabı)

**Ölçüm → Hat hesabı…** ayrı pencerede 6 sekme açar: hat bilgileri, kesit seçimi, gerilim düşümü, akım
kapasitesi, koruma ve kısa devre, kaynak tablolar. Direnç iletkenin çalışma sıcaklığında, reaktans ve cosφ
hesaba katılır; akım kapasitesi döşeme yöntemine ve düzeltme katsayılarına göre kaynaklı tablolardan alınır;
tablo dışı durumda sonuç yerine **VERİ YOK** gösterilir. Ayrıntı: `docs/V026_HAT_HESABI.md`.

### v0.25 (veritabanı yazma yolu, grafik büyüklükleri, kurulum öz-denetimi)

Ölçüm, referans, numune kaydı ve ölçüm silme artık yeni veritabanı katmanından (SQLAlchemy) yapılır; ölçüm ile
denetim izi kaydı **tek işlemde** yazılır (biri yazılamazsa ikisi de yazılmaz). Geçmiş Grafiği'nde büyüklük
seçilebilir: dış çap, iç çap, ovalite, yalıtım en ince (en ince damar), dış kılıf en ince. Kurulu sürüm için
**öz-denetim**: `CableVisionAnalyzer.exe --self-test` (veya `python main.py --self-test`); sonuç
`logs\oz_denetim.txt`. `packaging\PAKETLE.bat` kurulum dosyasını üretmeden önce bunu çalıştırır.
Ayrıntı: `rapor/V025_RAPORU.md`.

### v0.24 (CVA 1.0 Faz 7 — doğrulama)

Gerçek doğruluğu ölçmek için kılavuz: `docs/V024_DOGRULAMA_VE_KABUL.md` (malzeme, kalibrasyon, 30 kablo × 5 tekrar
kampanyası, sonuçların okunması, Windows kabul listesi). Doğrulama sihirbazına referans aletin **çözünürlüğü**
girilir; rapor artık programın beyan ettiği belirsizliğin tutarlı olup olmadığını (**En ≤ 1** oranı, ≈ %95
beklenir) ve yanlılığı **kalibrasyona göre** ayrı gösterir. Performans: `python -m tools.benchmark_performance`
(sentetik görüntülerle süre tablosu, bütçe dışı iş varsa çıkış kodu 1). CVA 1.0 son raporu:
`rapor/CVA10_SON_RAPOR_v024.md`.

### v0.23 (CVA 1.0 Faz 6 — veri ve raporlar)

Çalışma alanı veritabanı artık **sürümlüdür** (Alembic). Eski bir veritabanı ilk açılışta önce yanına
`<ad>.yedek-eski-<tarih>.sqlite` olarak **yedeklenir**, sonra yükseltilir; veri silinmez, denetim izi korunur.
Alt sekmelerde **Geçmiş Grafiği**: seçili numunenin dış çap ölçümleri zamana göre, U (k=2) çubukları ve kalite
rengiyle (GEÇ/UYARI/KAL/DOĞRULANMADI) çizilir; katalogda sınır varsa alt/üst çizgileri gösterilir. Sorgular arka
planda çalışır, arayüz donmaz. **Dosya → Excel raporu…**: Özet, Ölçümler, Kalite, Kalınlık, Referanslar
sayfaları (boş hücre = ölçülmedi; 0 yazılmaz). PDF raporuna uç kesit kalınlık profili grafiği ve tablosu eklendi.
Yeni paketler: SQLAlchemy 2.1, Alembic 1.20, pyqtgraph 0.14 (BASLAT.bat kilit dosyası değiştiği için kendisi kurar).
Ayrıntı: `rapor/FAZ6_RAPORU_v023.md`.

### v0.22 (CVA 1.0 Faz 5 — kalite kararı)

Uygunluk panelinde ve üretim modunda karar artık dört durumludur: **GEÇ / UYARI / KAL / DOĞRULANMADI**.
Doğrulanmış kalibrasyon yoksa (ör. hızlı tek nokta ölçek) **GEÇ verilmez**; sınır dışı görünen ölçüm KAL yerine
UYARI olur. Katalogda kaynaklı sınır yoksa o büyüklük DOĞRULANMADI'dır (nominal değer veya eşleştirme toleransı
sınır sayılmaz). Son uç kesit analizi varsa damar sayısı, damar yalıtımı ve **dış kılıf** en ince kalınlığı da
karşılaştırılır. Kalınlık için alt sınır, standardınızdaki kural ve kaynağıyla **Ölçüm → Kalite kuralları…**
penceresinden girilir (`results/qc_kurallari.json`); program bu sayıları kendisi doldurmaz. PDF raporunda
kalite kararı tablosu vardır. Sentetik sonuçlar `rapor/FAZ5_RAPORU_v022.md` dosyasındadır.

### v0.21 (CVA 1.0 Faz 4 — ileri analiz)

Uç kesit analizi her damar için **yalıtım kalınlığını** iletken merkezinden 360 ışınla ölçer: en ince / ortalama /
en kalın kalınlık, en ince noktanın açısı, **eş merkezlilik** (t_min/t_max) ve merkez kayması; en ince nokta
görüntüde kırmızı çizgiyle gösterilir. Kalibrasyon varsa değerler mm ve belirsizlikle (U, k=2) verilir. İletken
**dolu / telli** ayrılır; düzenli (1+6+12…) telli iletkende tel sayısı ve metal alanı hesaplanır. Bulanık ince
telli iletken dolu görünebilir; bu durumda alan hesabı yapılmaz. Analiz panelindeki **Yüzey kusur adayları**
düğmesi yan görünüşte sargı desenini hesaba katarak olağandışı bölgeleri işaretler (kusur türü söylenmez).
**Manuel ölçüm** penceresine çok noktalı çizgi, çember (kenara yapışan noktalarla çap) ve çizgi profili
(kenarlar ve kenar-kenar genişlikler) modları ile son otomatik ölçümle En sayısı karşılaştırması eklendi.
Sentetik görüntülerdeki sonuçlar `rapor/FAZ4_RAPORU_v021.md` dosyasındadır; gerçek kablo doğruluğu değildir.

### v0.20 (CVA 1.0 Faz 3 — yapay zekâ, küçültülmüş)

YOLO yükseltilmedi; mevcut YOLO11n modelleri korundu. **Yapay Zekâ → Model kartları ve profil ataması…**
penceresi her modelin durumunu (yalnız sentetik / gerçek veriyle doğrulanmadı / doğrulandı / EĞİTİLMEDİ),
eğitim verisini, başarımının kapsamını, lisansını ve bilinen sınırlarını gösterir. Uç kesit ve dış yüzey
profilleri için hangi modelin kullanılacağı (otomatik / yerleşik / kullanıcı modeli / kapalı) ve CPU/GPU
seçimi buradan yapılır (`results/model_atama.json`). Durum çubuğunda AI süresi analiz hızından ayrı gösterilir.
Kablo ailesi ve kusur türü modelleri gerçek veri olmadan eğitilmeyecek; kartta "EĞİTİLMEDİ" görünür.

### v0.19 (CVA 1.0 Faz 2 — metroloji)

Kalibrasyon penceresi (Ölçüm → Kalibrasyon…) artık **ChArUco** tahtası destekler: tahta PDF'i programdan
alınır, gerçek boyutta yazdırılıp kare kenarı kumpasla ölçülür. **3. Düzlem** sekmesi tek tahta görüntüsünden
X/Y ölçeği ve düzlem dönüşümünü (homografi) çıkarır. Bir kalibrasyon etkinleştirilirken geçerliliği denetlenir
(kamera/çözünürlük uyumu, kalite, yaş); **geçersizse mm üretilmez**. Çap sonuçları belirsizlik bütçesiyle
(U, k=2) verilir; eksik bileşenler "hesaplanmadı" diye listelenir. Uç kesitte ISO 1101 dairesellik
(MZC/LSC/MCC/MIC), yan görünüşte eksen boyunca çap profili (koniklik, şişkinlik) hesaplanır.
**Ölçüm → Manuel ölçüm (iki nokta)…** dondurulmuş karede iki noktayı kenara yapıştırarak mm cinsinden ölçer
(`results/manuel_olcumler.csv`). Kamera profili kaydedildiği kalibrasyonu da hatırlar.

### v0.18 (CVA 1.0 Faz 1 + ölçüm çekirdeği)

Kamera koparsa kendiliğinden yeniden bağlanır, kamera ayarları panelden uygulanır ve profil olarak saklanır,
görüntü dondurulabilir, durum çubuğu analiz hızını gösterir, **Sayfalar** menüsü 13 sayfalık hedef yapıyı
(var / kısmi / planlı) gösterir. Çap ölçümü alt piksel kenar modeli (ESF) + geometrik çember uydurma +
bulanıklık düzeltmesi kullanır; önce/sonra karşılaştırması `python -m tools.benchmark_measurement_core`
(sentetik görüntülerle; gerçek kamera doğruluğu değildir).

### v0.17 üst düzey özellikler

Doğrulama sihirbazı (%90 hedefi, Gage R&R), çok ipuçlu katalog eşleştirme, iki yönlü ölçüm, üretim modu
(GEÇ/KAL), SPC kontrol kartı, kurumsal PDF şablonu, kullanıcı rolleri ve denetim izi, QR/barkod numune etiketi,
aktif öğrenme ("Düzelt ve Öğret"), İngilizce arayüz/rapor (Görünüm → Dil / Language) ve Windows kurulum
paketi (`packaging\PAKETLE.bat`). Ayrıntılar: [docs/V017_UST_DUZEY_OZELLIKLER.md](docs/V017_UST_DUZEY_OZELLIKLER.md).

### Basit ve gelişmiş mod (v0.16)

Program **basit modda** açılır: kamera seçimi, Canlı analiz, Yakala, Ölçümü kaydet, PDF rapor; sağda Ölçüm
(ölçek, beklenen kablo) ve Analiz (sargı, uç kesit) sekmeleri; altta ölçüm geçmişi. Basit modda numune
seçmeden kaydedilebilir (günün "Hızlı ölçüm" numunesi otomatik açılır). Çalışma alanı, katalog tablosu,
bildirimler, yapay zekâ, simülasyon, kamera özellikleri ve görüntü kalitesi ayarları için sağ üstteki
**Gelişmiş mod** düğmesine basın (Ctrl+G). Seçim `results/arayuz.json` dosyasında saklanır. Ayrıntı:
`docs/V016_SADE_ARAYUZ_VE_WINDOWS.md`.

### Program açılmıyorsa

```bat
cd CABLE_VISION_ANALYZER
.venv\Scripts\activate
python main.py --check          :: Python ve paket sürümleri, eksik/çakışan paketler
python main.py --fake-camera    :: kamerasız açılış; konsolda "[başlatma]" adımları görünür
```

Konsoldaki son `[başlatma]` satırı programın nerede durduğunu gösterir. Aynı satırlar
`logs\cable_vision.log` dosyasında da vardır. `opencv-python` (GUI'li) kuruluysa PyQt5 ile çakışır:
`pip uninstall -y opencv-python` ardından `pip install --force-reinstall opencv-python-headless`.

## Çalıştırma

```bat
python main.py                 :: gerçek kamera
python main.py --fake-camera   :: kamerasız deneme (Kamera 0: yan görünüş, 1: uç kesit, 2: kâğıt üzerinde yüzük,
                               ::   3: örgülü kablo, 4: dört damarlı uç kesit, 5: kılıf baskısı)
python -m tools.batch_analyze <klasör> -o sonuc.xlsx --analiz cap,kesit,sargi,baski   :: kamerasız toplu analiz
```

Arayüz (ayrıntı `docs/AI_VE_CALISMA_ALANI.md`): **+ Numune → Tara → Aç → Canlı analiz (F5) →
Ölçümü kaydet (Ctrl+M).** Ölçümler `results/calisma_alani.sqlite` veritabanına, görüntüleri
`results/captures/<numune>/` klasörüne yazılır. Koyu/açık tema araç çubuğundan değiştirilir.
Analiz sekmesi yakalanan karede uç kesit, kılıf baskısı ve sargı analizini çalıştırır; Geçmiş
sekmesinden seçili ölçümler için PDF rapor alınır; "Toplu analiz" kayıtlı fotoğraf/videoları işler.

## Testler

```bat
pytest                                     :: birim + entegrasyon (kamera gerekmez)
```

### Donanım testi (gerçek kamera)

```bat
python -m tools.camera_probe               :: results\kamera_raporu.json üretir
pytest tests\hardware --run-hardware -s
pytest tests\hardware --run-hardware -s --camera-index 0 --camera-backend MSMF
pytest tests\hardware --run-hardware -s --manual -k unplug   :: USB çıkarma testi
```

Kontrol listesi: `docs/FAZ0_KAPANIS_RAPORU.md` Bölüm 5.3.

## Belgeler

* `docs/FAZ0_KAPANIS_RAPORU.md` — karar analizi, çelişki/eksik listesi, mimari, paketler, Faz 1 sonuçları
* `docs/TEST_PLANI.md` — faz bazlı test planı
* `docs/CANLI_CAP_VE_KATALOG.md` — canlı çap analizi, hızlı ölçek, kablo kataloğu ve iki yönlü doğrulama
* `docs/YUVARLAK_NESNE_VE_AI.md` — yuvarlak nesne/yüzük tespiti, 2 sn tarama, AI (isteğe bağlı), katalog tablosu
* `docs/AI_VE_CALISMA_ALANI.md` — AI nesne doğrulayıcı (yerleşik model, başarım, sınırlar), etiketleme/eğitim akışı, çalışma alanı arayüzü
* `docs/KATALOG_MODULU_VE_DOGRULAMA.md` — SQLite kablo kataloğu (kaynaklı, üretici bazlı), bildirim sistemi, gerçek numune doğrulama protokolü
* `docs/V015_TESTLER_VE_DUZELTMELER.md` — v0.15: dik fikstür onayı, b terimi, anomali kaydı, test turu
* `docs/V014_ARAYUZ_ENTEGRASYONU.md` — v0.14: kalibrasyon sihirbazı, mercek düzeltmesi, uygunluk paneli, model atölyesi
* `docs/V013_KATALOG_SEMA_V2.md` — v0.13: katalog şeması v2, JSON, katalog sınırıyla uygunluk kararı
* `docs/V012_KALIBRASYON_VE_MODELLER.md` — v0.12: kalibrasyon, ovalite, sargı BELİRSİZ kararı, sınıflandırıcı eğitimi, PatchCore-lite
* `docs/V011_VERI_SETI_VE_EGITIM.md` — v0.11: P0 düzeltmeleri, veri seti yapısı, kalite kontrolü, bölme, CVAT, augmentation, model kaydı
* `docs/V010_YOLO_VE_SIMULASYON.md` — v0.10: YOLO11 segmentasyon + sargı sınıflandırıcı, simülasyon, sentetik sonuçlar, lisans notu
* `docs/V09_OGRENILMIS_DEDEKTOR.md` — v0.9: hazır ONNX dedektör (sentetik), başarımı, kendi karelerinizle eğitim
* `docs/V08_KABLO_BULMA.md` — v0.8: tıklayarak seçme, zemin öğrenme, yöntem oylaması, takip; kullanım adımları
* `docs/V07_FPS_DIS_CAP_DAMAR.md` — v0.7: FPS, canlı dış çap, çoklu damar (3x2,5) düzeltmeleri ve kamera önerileri
* `docs/ANALIZ_MODULLERI.md` — sargı, uç kesit, OCR, PDF rapor, toplu analiz, görüntü kalitesi (v0.6; sentetik sonuçlar ve sınırlar)
* `catalog/data/kaynakli/*.csv` — üretici föylerinden aktarılan kayıtlar (veritabanının tohumu)
* `validation/sablonlar/` — numune / referans ölçüm / görüntü / sonuç şablonları; rapor: `python -m tools.evaluate_validation <klasör>`
* `PROJE_GEREKSINIMLERI.md` — ilk gereksinim taslağı (şartname v1.0 kararları önceliklidir)

## Test edilen sürümler

Geliştirme ortamı (Linux, kamerasız): Python 3.13.18, opencv-python-headless 5.1.0,
numpy 2.5.3, PyQt5 5.15.11, openpyxl, reportlab 5.0.1, pytest 9.1.1, pytest-qt 4.5.0, pypdf 6.17.0;
isteğe bağlı rapidocr-onnxruntime 1.2.3 + onnxruntime 1.29. v0.16: `requirements-lock.txt`
sürümleriyle (numpy 2.2.6, opencv-python-headless 5.1.0.95, PyQt5 5.15.11, onnxruntime 1.22.1) test takımı
Python 3.11'de de çalıştırıldı; bu sürümlerin Windows (win_amd64) paketleri Python 3.11/3.12/3.13 için mevcut.
Windows üzerinde henüz test edilmedi.

## v0.30–v0.32 (17.12.2026): Teknik analiz görevleri

- **Ölçüm sayfası üç sütun:** solda kamera/ölçek/ölçüm ayarları, ortada canlı görüntü, sağda sonuçlar
  (kalite kararı, tahmini kablo, rakor ve bükülme özeti, uygun katalog kayıtları).
- **V-blok düzeltmesi:** kablo çapı değişince ekseni kameraya yaklaşır; üstten bakan kamerada ölçek buna göre
  düzeltilir (Ölçek kutusu, gelişmiş mod).
- **Ölçümden hat hesabına:** tahmini kablonun ailesi, damar sayısı, iletkeni ve çapı tek tuşla Hat Hesabı'na
  aktarılır; kesit katalog tahmini olduğu için IEC 60228 uyarısı ve isteğe bağlı R20 kontrolü vardır.
- **Hat Hesabı → 7. Tesisat:** kablo rakoru (EN 62444 metrik) ve pano deliği, en küçük bükülme yarıçapı,
  boru/kanal doluluk oranı.
- **Hat Hesabı → 8. Topraklama ve Kabul:** TN'de Zs kontrolü ve en uzun hat, TT'de RA·IΔn ≤ 50 V, PE kesiti,
  harmonikli nötr, kullanıcı fiyatlarıyla ekonomik kesit, IEC 60364-6 kabul testi kayıtları (SQLite).
- **Kesit analizi:** HD 308 damar renk kodu (3G/3X…), 6 noktalı yalıtım kalınlığı, iletken sınıfı ve yüksük notu,
  silindirik baskı için şerit açma ile OCR.
- Kısa doğrulama tablosu: `docs/V030_V032_PDF_GOREVLERI.md`.
