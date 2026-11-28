# v0.8 — Kabloyu bulmayı sağlamlaştırma

Tarih: 28.11.2026. Kullanıcı geri bildirimi: v0.7'de kamera kabloyu hâlâ bulmakta zorlanıyor.
Onaylanan üç yazılım yöntemi eklendi (eğitilmiş segmentasyon modeli bu sürümde yok).

> Sonuçlar **sentetik** sahnelerle doğrulandı; gerçek kamerada henüz denenmedi.

## Kullanım
1. **Zemini öğren (kablo yokken):** Ölçüm sekmesi → Canlı Çap Analizi. Kabloyu görüntüden çıkarın,
   düğmeye basın. 8 karenin ortalaması zemin olarak saklanır ("Zemin: öğrenildi"). Sonra kabloyu koyun.
   Kamera, yakınlaştırma veya ışık değişirse yeniden öğrenin (program "görüntünün çoğu zeminden farklı"
   uyarısı verir). Kamera sabit olmalıdır.
2. **Kabloya tıklayın:** Canlı görüntüde kablonun üzerine sol tıklayın. Sarı çerçeve o noktaya taşınır ve
   o noktayı içeren nesne ölçülür (uç kesitte damara tıklasanız da kılıfın tamamı ölçülür). Mor artı işareti
   seçimi gösterir. Sağ tık veya "Seçimi kaldır" seçimi kaldırır.
3. Okumada **"[3/4 yöntem]"** gibi bir ek görünür: kaç yöntemin aynı çapı bulduğu. Ayrıntıda "Bulan yöntem",
   uyuşan yöntemler ve "Takip: son N karede medyan … — KARARLI" satırları vardır.

## Yöntemler (`image_processing/robust_locator.py`)
| Yöntem | Ne yapar | Ne zaman işe yarar |
|---|---|---|
| KENAR | Kenar tabanlı yuvarlak nesne dedektörü (v0.7) | Uç kesit, halka |
| EŞİK | Otsu eşikleme silüeti | Zeminden belirgin koyu/açık kablo |
| ZEMİN | Öğrenilen boş sahneden fark (kanal başına en büyük fark, eşik ≥ 18) | Dokulu/desenli zemin, gölgeler |
| RENK | ROI kenarındaki zemin renginden Lab ΔE uzaklığı (≥ 12) | Parlaklığı zemine yakın, rengi farklı kablo |

* **Oylama:** aynı görünüş (yuvarlak/yan) ve ±%3 (en az 3 px) içindeki çaplar birbirini destekler. En çok
  desteklenen grup seçilir, grup içinden en hassas yöntemin ölçümü raporlanır (KENAR > EŞİK > ZEMİN > RENK).
  Tıklanan noktayı içeren sonuç +2, son 2 sn'deki takip medyanıyla uyumlu sonuç +1 oy alır.
  Yalnız kalan bir yöntem diğerleriyle çelişirse sonuç **LOW_CONFIDENCE** olur ve hangi yöntemin kaç px
  bulduğu yazılır.
* Ölçümün kendisi değişmedi: kenarlar yine alt-piksel gri düzey profillerinden bulunur. Gri düzey kontrastı
  düşükse (renk/zemin farkıyla bulunan kablo) profil, fark görüntüsü üzerinde alınır.
* **Takip:** son 2 sn'deki tutarlı ölçümlerin sayısı, medyanı, std'si; 5+ kare ve std ≤ %1 → "KARARLI".
  Takip medyanı yalnızca bilgi amaçlıdır, anlık ölçümün yerine geçmez.
* Hiçbir yöntem bulamazsa: "Kabloya tıklayın veya kablo yokken 'Zemini öğren' ile zemini tanıtın."

## Sentetik doğrulama (`tests/unit/test_v08_robust_locator.py`, 1280×720)
| Sahne | v0.7 | v0.8 |
|---|---|---|
| Gri zeminde koyu kablo | doğru | doğru, 3 yöntem uyuşuyor |
| Kablo + yanında koyu daire | daireyi ölçüyordu (140 px) | kablo (121 px), daire "uyuşmayan" |
| Dokulu zeminde açık kablo | doğru (yalnız eşik) | zemin öğrenilince eşik + zemin farkı uyuşuyor |
| Yeşil zeminde aynı parlaklıkta kırmızı kablo | kontrast düşük, bulunamaz | RENK ile 121 px |
| Daireye tıklama | — | daire (140 px), çerçeve oraya taşınır |
| Uç kesitte damara tıklama | — | kılıfın tamamı (600 px) |

Bilinen sınır: kablo zeminin ortalama rengiyle aynıysa ve yalnızca doku farkı varsa (fark < 18) bulunamaz.
Analiz süresi 1280×720'de ~0,1–0,3 s (ayrı iş parçacığında; önizlemeyi yavaşlatmaz).
