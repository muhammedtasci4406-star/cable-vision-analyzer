# v0.27 — Hat hesabında kablo tipleri, üretici verisi ve duyarlılık

## Kablo tipi seçimi (1. sekme)
"Kablo tipi" listesinde 15 alçak gerilim tipi vardır; eski VDE ve yeni TSE kodlarıyla aranır
(ör. NYY = YVV, N2XY = YXV, NYM = NVV, NYA/NYAF = H07V-U/H07V-K). Tip seçilince malzeme, yalıtım,
iletken sınıfı, akım tablosu, kısa devre k değeri ve izinli döşeme yöntemleri tipten gelir.

| Tip | Akım tablosu | İzinli yöntemler |
|---|---|---|
| NYY, NAYY, NYCY, NYRY/NYFGbY, N2XY, NA2XY | IEC 60364-5-52 | A1–F, D |
| N2XH, N2XH FE180 | IEC 60364-5-52 (XLPE) | A1–F (toprağa gömülemez) |
| NYM | IEC 60364-5-52 (PVC) | A1–F (toprağa gömülemez) |
| H07V (NYA, NYAF, H07Z1-K) | HD 60364-5-52, 70 °C | A1, B1 |
| H07V2 | HD 60364-5-52, 90 °C | A1, B1 |
| H05RR-F / H05RN-F | EN 50565-1, 60 °C | yalnız ≤ 30 °C, tek kablo |
| H07RN-F | HD 60364-5-52, 60 °C | E (damar sayısı gerekli), F |
| H1Z2Z2-K | EN 50618 Tablo A.3 (DC) | serbest hava, yüzey, iki kablo yan yana |
| H05VV-F (TTR) | tablo yok | yalnız üretici verisiyle |

Tip seçilmezse eski davranış sürer (yalnız malzeme + PVC/XLPE, IEC tabloları).

## Uygunluk kontrolü
Sonuç üretilmeden önce denetlenir; uymayan seçimde kesit önerilmez, nedeni ve kaynağı yazılır:
yasak döşeme (NYM/N2XH toprağa), tablosu olmayan yöntem, AC/DC uyumsuzluğu, kablonun anma
geriliminin aşılması (Uo faz-nötr, U fazlar arası, DC), tipe uymayan iletken sınıfı.

## Veri önceliği ve güven etiketi
1. Seçilen üreticinin ürün verisi (R20, X, akım). Akım değeri yalnız referans koşulları standart tabloyla
   aynıysa kullanılır (hava 30 °C, solar 60 °C; toprak 20 °C, 2,5 K·m/W, yük faktörü 1,0). Türk üretici
   kataloglarının toprak değerleri çoğunlukla 1,0 K·m/W ve yük faktörü 0,7 içindir; bu değerler IEC
   düzeltme katsayılarıyla karıştırılmaz, kullanılmaz ve nedeni yazılır.
2. Tipin standart tablosu.
3. Hiçbiri yoksa VERİ YOK.

Etiketler: **ÜRETİCİ VERİSİ**, **STANDART TABLO**, **VARSAYIMLI** (reaktans tipik değerle alındı ve gerilim
düşümündeki payı ≥ %10, ya da iletken sıcaklığı tahmini), **VERİ YOK**.

Reaktans: kullanıcı girdisi > üretici değeri > dizilime göre tipik ortalama (Schneider Cahier Technique 158
Şekil 16: çok damarlı 0,08; üçgen 0,085; yan yana değen 0,095; 1 çap aralıklı 0,145; 2 çap aralıklı
0,19 Ω/km). F yönteminde dizilim belirtilmezse üçgen alınır. DC'de reaktans yoktur.

## Üretici verisi içe aktarma
"Üretici verisi içe aktar (CSV/Excel)" düğmesi. Başlıklar:
`uretici, urun, kablo_tipi, kesit_mm2, r20_ohm_km, x_ohm_km, yontem, yuklu_iletken, damar, akim_a,
referans_ortam_c, toprak_isil_direnc, yuk_faktoru, kaynak, belge_tarihi`.
`kaynak` zorunludur. Ayırıcı `;`, `,` veya sekme; ondalık virgül kabul edilir. Hatalı tek satır varsa
dosyanın hiçbir satırı alınmaz. Veriler `results/hat_uretici_verisi.json` dosyasında saklanır; dosya
bozuksa üzerine yazılmaz.

## Duyarlılık (SINIRDA)
Önerilen kesit üç kötüleşmede yeniden hesaplanır: ortam/toprak +5 °C, hat boyu +%10, gruba bir devre daha.
Biri KAL olursa sonuç **SINIRDA** işaretlenir ve bütün senaryolarda geçen en küçük kesit
("dayanıklı seçim") gösterilir.

## Türkiye yönetmeliği
Gerilim düşümü sınırı listesinde ilk üç seçenek Elektrik İç Tesisleri Yönetmeliği'dir (RG 30/11/1995-22479
değişikliği): bağlantı kutusu → aydınlatma/priz %1,5, motor %3; trafo çıkışı → yapı bağlantı kutusu %5.
%1,5 ve %3 bağlantı kutusundan ölçülür; "önceki düşüm" alanına bağlantı kutusundan panoya kadar olan
düşüm girilir. Metin ikincil kopyalardan okundu, mevzuat.gov.tr ile karşılaştırılmadı.

## Kapsam dışı
Orta gerilim kabloları, makaraya sarılı esnek kablo azaltması, DC koruma seçimi (IEC 60364-7-712),
toprak arıza çevrim empedansı, 90 °C PVC ve solar kablo için kısa devre k değeri (kaynak bulunamadı → VERİ YOK).

## Kaynaklar (erişim 16.12.2026)
- Eupen, Technical Data for Harmonised Cables (HD 60364-5-52, EN 50565-1, EN 50618 tabloları)
- HES Kablo, Enerji Kabloları Teknik Bilgiler (TSE/VDE kod eşleşmesi)
- Schneider Electric Cahier Technique 158 (reaktans); EIG Fig. G52 (k, kauçuk 60 °C)
- Üretici sayfaları: Edler Systems NYM, Cable World N2XH (toprağa gömülmez)
- Elektrik İç Tesisleri Yönetmeliği ve 22479 sayılı değişiklik
