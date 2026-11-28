# Analiz Modülleri (v0.6)

Bu sürüm yalnızca yazılım tarafında ilerler. Fiziksel kalibrasyon (Faz 2) kullanıcı kararıyla
ertelendi (28.11.2026). **Aşağıdaki bütün başarım sayıları sentetik görüntülerden alınmıştır.**
Gerçek kablo üzerinde doğruluk henüz bilinmiyor. Her modül sonucu düşük güven (LOW_CONFIDENCE)
olarak verir. mm değerleri yalnızca bir ölçek varken hesaplanır ve TAHMİNİ olarak işaretlenir.

| Modül | Nerede | Kamera gerekir mi |
|---|---|---|
| Sargı analizi | Analiz sekmesi, toplu analiz | Hayır (yakalanan kare / dosya) |
| Uç kesit (damar sayısı, çaplar) | Analiz sekmesi, toplu analiz | Hayır |
| Kılıf baskısı OCR | Analiz sekmesi, toplu analiz | Hayır |
| PDF rapor | Geçmiş sekmesi → "PDF rapor…", Dosya menüsü | Hayır |
| Toplu analiz + Excel | Araç çubuğu "Toplu analiz", `python -m tools.batch_analyze` | Hayır |
| Görüntü kalitesi, kare ortalama | Ölçüm sekmesi, durum çubuğu, yakalama | Evet (canlı) |

Sahte kameralar (`python main.py --fake-camera`): 0 yan görünüş, 1 uç kesit (daire), 2 yüzük,
3 örgülü kablo, 4 dört damarlı uç kesit, 5 kılıf baskısı.

## 1. Sargı analizi (`winding/analysis.py`)

Kablo bandı bulunur, silindir yüzeyi açılır (y = y0 + R·sin(s/R)), pencerelenmiş 2B FFT ile tel
aileleri bulunur. Çıktılar: tip (spiral, eksene paralel, halka, çapraz sarım, örgü, belirsiz), tel
açısı α, dik periyot, eksenel adım, sarım adımı P = π·D/tan α, görünen boşluk, tahmini tel sayısı,
sarım yönü (S/Z).

Kurallar (hepsi kural tabanlı, gerçek numuneyle doğrulanmadı; skor olasılık değildir):

* **Tutarlılık kapısı:** baskın desen yüzeyin dört alt penceresinde aynı periyot ve açıyla
  görünmeli (periyot std/periyot ≤ 0,3; alt pencerede ≥ 3 periyot varsa açı std ≤ 8°). Değilse
  "Belirsiz". Uç kesit görüntüsü bu sayede sargı sanılmaz.
* **Simetri:** çapraz sarım ve örgüde iki yön ±α simetrik olmalı (fark ≤ 12°). Simetrik olmayan
  bileşen (kesişim çarpımı, ışık) ikinci aile sayılmaz.
* **Örgü / çapraz ayrımı:** örgüde teller kesişimlerde sırayla alta/üste geçer; spektrumda yarım
  kafes noktalarında tepe oluşur (eşik 0,10). Ayrıca iki yönün genliği dengeli olmalı (zayıf/güçlü
  ≥ 0,5). Çapraz sarımda üst kat baskındır.

Sentetik sonuçlar (80 görüntü: 5 tip × 8–40 tel × iki gürültü düzeyi × 20°/45°):

* Sınıf: 78/80 doğru. Önceki sürümde 64/80 idi; az telli halka, çapraz ve spiral örgü
  sanılıyordu. Kalan 2 hata: 8 telli, 20° çapraz sarım spiral sanılıyor.
* Açı hatası ≤ 0,3° (verilen genişletilmiş belirsizlik ≈ ±1°). Periyot %2 içinde.
* Boşluk ≈ %25 büyük ölçülür (yuvarlak tellerin koyu kenarları). Çıktıda not olarak yazılıdır.
* Ön ışıkla gölgelenmiş sentetik kablonun çapı ≈ %7 küçük bulunur. Bu P değerini etkiler.

Bilinen sınırlar:

* Kılıf üzerindeki yazı "eksene paralel" olarak sınıflanabilir. Analizi çıplak sargı/örgü
  üzerinde çalıştırın.
* Kablo ekseni kameraya göre eğikse açıya eklenen hata hesaba katılmaz.

## 2. Uç kesit (`cross_section/analysis.py`)

Dış kılıf, yuvarlak damarlar, iletken çapları ve TS HD 308 damar renkleri bulunur. Katalogda damar
sayısı tutan kayıtlar listelenir. Ölçek varsa geometrik iletken alanı (πd²/4) hesaplanır ve
IEC 60228 nominal kesitleriyle karşılaştırılır (doluluk 0,70–1,0 varsayımı).

Sentetik sonuçlar: 1–5 damarda sayı doğru, çaplar ≈ 1 px içinde, renkler doğru.

Sınırlar:

* Sektör (dilim) biçimli iletkenler desteklenmez.
* Tek damarda dolgu görünüyorsa damar çapı ≈ 13 px belirsiz olabilir.
* Koyu zeminde koyu kılıf: dış çap küçük çıkar. Bu durumda uyarı verilir.

## 3. Kılıf baskısı OCR (`ocr/`)

Akış: kablo bandı bulunur → yatay döndürülür → kenar payı eklenir → OCR. OCR iki yönde (0° ve
180°), ham ve kontrastı artırılmış görüntüyle çalıştırılır. En çok alan tanıyan okuma seçilir.
Çözümleyici şu alanları çıkarır: üretici, aile, damar × kesit, gerilim, standart, yıl, metre
işareti. Çözümleyici şu OCR hatalarını tolere eder:

* boşluk kaybı ("HESKABL0N2XY4x16mm20.6/1kV…");
* O↔0 ve I↔1 karışıklığı;
* "×" yerine "x";
* ondalık ayracın "," veya "." olması;
* yapışık yıl ve metre işareti.

Katalog eşleşme düzeyleri:

* TAM: üretici, aile ve yapı tutar.
* AİLE+YAPI
* AİLE
* YAPI: yalnızca aile tanınmadıysa kullanılır.

Aile okunduğu halde katalogda yoksa eşleşme verilmez. Okunan alanlar baskıdaki metindir, ölçüm
değildir.

Motor isteğe bağlıdır. RapidOCR (ONNX Runtime) çevrimdışı çalışır. Kurulum:

```bat
pip install -r requirements-ocr.txt
pip install --no-deps rapidocr-onnxruntime==1.2.3
```

`--no-deps` gereklidir. Aksi halde GUI'li opencv-python kurulur ve PyQt5 ile çakışır. Motor
yoksa uygulama çalışmaya devam eder, OCR bölümü yalnızca kurulum mesajını gösterir. Tesseract
kuruluysa yedek motor olarak kullanılır.

Sentetik sonuçlar:

* 5 farklı baskının 5'i okundu: düz, ters + 5° eğik, 10° eğik + bulanık + gürültülü, OG kablosu
  ve H05VV-F.
* Bir okuma CPU'da 1–3 sn sürer.
* Gerçek kablolardaki kabartma, aşınmış veya parlak baskılarla denenmedi.

## 4. PDF rapor (`reports/pdf_report.py`)

ReportLab ile üretilir. Gömülü DejaVu Sans yazı tipi Türkçe karakterleri karşılar
(`reports/fonts`, lisans `DEJAVU_LICENSE.txt`). Rapor şu bölümlerden oluşur:

* Özet tablosu.
* Her ölçüm için:
  * görüntü;
  * dış/iç çap px ve mm ± U (k = 2), TAHMİNİ işaretiyle;
  * durum kodları;
  * görüntü kalitesi;
  * katalog adayları (tutarlılık skoru, olasılık değil);
  * analiz özetleri ve çizimleri;
  * uyarılar.
* Numune özeti: referans ölçümler ve ortalama sapma.

Ölçülmeyen değerler "—" ile gösterilir, asla 0 yazılmaz. Analiz çizimleri kayıtta
`<görüntü>_<analiz>.png` olarak saklanır.

## 5. Toplu analiz (`batch/`, `tools/batch_analyze.py`, `interface/batch_dialog.py`)

Kamera olmadan dosya ve klasörler işlenir. Fotoğraflar tek tek, videolar her N karede bir
örneklenir. Seçilebilen analizler: çap, uç kesit, sargı, baskı. Her karede görüntü kalitesi de
ölçülür. Çıktı Excel'dir:

* "Sonuçlar" sayfası: her kare bir satır. Boş hücre ölçülmedi demektir. TAHMİNİ mm hücreleri
  sarıdır.
* "Bilgi" sayfası: ayarlar ve uyarı notu.

Bozuk bir dosya yalnızca kendi satırında hata olarak yazılır, iş durmaz. Arayüzde iş arka planda
çalışır ve canlı kamera donmaz. "Durdur" o ana kadar işlenen kareleri Excel'e yazar.

```bat
python -m tools.batch_analyze D:\fotolar -o sonuc.xlsx --analiz cap,kesit,sargi --video-adim 15 ^
    --olcek-mm-px 0.0412 --olcek-gorunus ROUND
```

Çap analizi canlı ölçümle aynı algoritmadır ve arka ışıklı siluet için tasarlanmıştır. Ön ışıkla
çekilmiş sargılı kablo görüntüsünde kablo bulunamayabilir ya da çap küçük çıkabilir.

## 6. Görüntü kalitesi ve kare ortalama (`image_processing/quality.py`)

* **Odak:** kenar genişliği (%10–90), tam çözünürlük pikseli cinsinden. En güçlü %1 gradyanın
  kontrasta oranından hesaplanır. İdeal Gauss bulanık basamakta σ ≈ 3,19 / oran (px). Sentetik
  bulanıklıkla doğrulandı: σ = 3–8 px için ±%20. Değer içerikten bağımsızdır, gerçek optikte
  mutlak değeri farklı olabilir. Bir göstergedir, ölçüm belirsizliğine katılmaz. Eşikler: σ > 2,5 px
  "yumuşak", σ > 4 px "bulanık".
* **Işık:** karanlık (ortalama < 40), çok parlak (> 225), doygunluk (≥ %25 piksel ≥ 250),
  tamamen siyah (≥ %40), düşük kontrast (p99 − p1 < 30).
* Canlı akışta saniyede 2 kez hesaplanır ve durum çubuğunda renkli gösterilir.
* **Kare ortalama:** yakalamada son N kare ortalanır (1–16, ayar saklanır). Son kareden farklı
  olan kareler (hareket) ortalamaya alınmaz. Sentetik sonuç: 8 kareyle gürültü 8,0 → 2,8 gri
  düzey. Kullanılan ve istenen kare sayısı yakalama üstverisine ve ölçüm kaydına yazılır.

## Ekran görüntüleri ve örnek çıktı

* `docs/analiz_kesit_kalite.png`: uç kesit analizi ve durum çubuğunda kalite göstergesi (sahte kamera 4)
* `docs/analiz_baski_ocr.png`: kılıf baskısı okuma (sahte kamera 5)
* `docs/toplu_analiz.png`: toplu analiz penceresi
* `docs/ornek_pdf_rapor.pdf`: test verisiyle üretilmiş örnek rapor (değerler örnektir, ölçüm değildir)
