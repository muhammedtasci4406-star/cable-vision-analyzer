# v0.9 — Öğrenilmiş aday önerici (ONNX dedektör) çalışır hâlde

## Sorun

Yapay Zekâ sekmesindeki "İsteğe bağlı YOLO/ONNX aday önerici (models/round_detector.onnx)" kutucuğu
gri kalıyordu ve "Model dosyası yok" yazıyordu. v0.8'e kadar bu özellik **kullanıcının kendisinin
ultralytics ile eğitip koyacağı** bir model bekliyordu. Pakette model yoktu.

## Ne değişti

| Konu | v0.8 | v0.9 |
|---|---|---|
| Model | yok, kutucuk kapalı | `ai/builtin/round_detector_synthetic.onnx` pakette (≈2 MB), kutucuk açılabilir |
| Eğitim verisi | — | **yalnızca sentetik** (yan görünüş, uç kesit, gerçekçi çok damarlı kesit, yanıltıcı sahneler) |
| Çalıştırma | — | OpenCV dnn, torch gerekmez; 320×320 girişte ≈3 ms/kare |
| Kendi karelerinizle eğitim | yalnızca komut satırı + ultralytics | Yapay Zekâ sekmesinde **"Dedektörü kendi karelerimle eğit"** düğmesi (ve menü) |
| Etiketleme | yalnızca klasik adaylar işaretlenebiliyordu | listede olmayan kablo için **fareyle kutu çizme** (sarı), sağ tık geri alır |
| Geri dönüş | — | **"Yerleşik dedektöre dön"**: kullanıcı modeli `_yedek_<tarih>` adıyla saklanır |

Dedektör **yalnızca aday önerir**. Çap her zaman klasik alt-piksel kenar ölçümünden gelir; dedektör bir
sayıyı ölçüm gibi göstermez. Dedektörün önerdiği nesne, klasik ölçüm onu doğrulayamazsa sonuçta yer almaz.

## Yerleşik modelin başarımı (yalnızca sentetik)

Eğitimde hiç kullanılmamış ayrı sentetik sahnelerde, IoU ≥ 0,5 ile:

| Eşik (güven) | Kesinlik | Duyarlılık | Doğru / yanlış / kaçan (150 sahne, 185 nesne) |
|---|---|---|---|
| 0,25 | %82 | %100 | 185 / 40 / 0 |
| **0,35 (varsayılan)** | **%86** | **%100** | 185 / 30 / 0 |
| 0,50 | %89 | %99 | 183 / 22 / 2 |

Eğitim: 3000 adım × 24 görüntü (≈72 000 sentetik sahne), CPU'da 49 dk. Yanlış öneriler ölçüme geçmez;
klasik kenar ölçümü doğrulayamadığı adayı atar. Tek gerçek görüntü kontrolü: `tests/data/yuzuk_kucuk.png`
(kâğıt üzerinde yüzük) → yüzük bulundu, güven 0,83, kutu ≈94×91 px. Bu tek bir kare, istatistik değildir.

**Bu sayılar gerçek kamera başarımı değildir.** Model gerçek bir kablo fotoğrafı görmedi. Gerçek
webcam görüntüsünde (yansıma, gölge, bulanıklık, farklı zemin) başarı daha düşük olabilir. Gerçek
başarım ancak sizin etiketlediğiniz karelerle ölçülür; eğitim raporu bu karelerin sonucunu ayrıca yazar.

## Kullanım

1. **Yapay Zekâ** sekmesi → "Öğrenilmiş aday önerici (YOLO biçimli ONNX dedektör)" kutucuğunu işaretleyin.
   Durum satırında "Model yüklendi: round_detector_synthetic.onnx (eğitim verisi: yalnızca sentetik)…" görünür.
2. Canlı analizi (F5) açın. Dedektörün bulduğu adaylar klasik adaylara eklenir; sonuç satırında AI
   kullanıldıysa belirtilir.

### Kendi karelerinizle eğitme (önerilir)

1. Kabloyu kameraya gösterin → **Görüntü Yakala**.
2. **Yakalanan kareyi etiketle…** → listede doğru kablo varsa işaretleyin; yoksa görüntü üzerinde
   **fareyle sürükleyerek kablonun çevresine kutu çizin**. Uç kesitte kutuyu dış kılıfın çevresine çizin.
   Yanlış adayların işaretini kaldırın. **Kaydet**.
3. Farklı kablolar, ışıklar, konumlar ve zeminlerle tekrarlayın. **En az 5 kare** gerekir, 20–30 kare iyi olur.
4. **Dedektörü kendi karelerimle eğit** → eğitim arka planda çalışır (600 adım, normal bir dizüstünde
   yaklaşık 10–20 dk). Bitince yeni model (`models/round_detector.onnx`) **otomatik etkinleşir**.
   Rapor: sentetik test + sizin karelerinizdeki kesinlik/duyarlılık.
5. Beğenmezseniz **Yerleşik dedektöre dön**.

Eğitim için PyTorch gerekir (uygulamanın kendisi için gerekmez):

```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
```

Komut satırından da eğitilebilir:

```bat
python -m tools.train_round_detector_lite --steps 1500         :: kendi verinizle → models\round_detector.onnx
python -m tools.train_round_detector_lite --builtin            :: yerleşik sentetik modeli yeniden üretir
```

## Teknik özet

* Ağ: ≈0,5 M parametreli tek sınıflı evrişimli dedektör, 4 ölçek (adım 8/16/32/64). Çıktı YOLOv8
  biçiminde `(1, 5, 2125)` = `[cx, cy, w, h, skor]`; mevcut `decode_yolo_output` (NMS dahil) ile çözülür.
  Bu yüzden ultralytics ile eğitilmiş bir YOLOv8 modeli de aynı yere konursa çalışır (`.json` yoksa giriş 640).
* Eğitim karışımı: %62 rastgele yan görünüş/uç kesit sahnesi, %28 gerçekçi çok damarlı kesit (yalnızca
  dış kılıf etiketlenir, damarlar ayrı modülde bulunur), %10 nesnesiz yanıltıcı sahne; kullanıcı verisi
  varsa grupların %35'i gerçek karelerden, renk/parlaklık/bulanıklık/çevirme artırımıyla.
* Sırası: `models/round_detector.onnx` (sizin) varsa o, yoksa yerleşik model. Model yanındaki `.json`
  giriş boyutunu, eğitim verisi türünü ve raporu tutar.

## Sınırlar

* Yerleşik model gerçek görüntüyle doğrulanmadı.
* Dedektör kabloyu bulmaya yardım eder; ölçüm doğruluğunu (mm) değiştirmez. Doğrulanmış kalibrasyon
  (Faz 2) hâlâ yok.
* Eğitim CPU'da yavaştır; GPU'lu PyTorch kurulursa otomatik kullanılmaz (bilerek, CPU sonuçları tekrarlanabilir).
