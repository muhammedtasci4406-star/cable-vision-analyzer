# v0.13 — Aşama 6: katalog şeması v2, JSON/CSV, katalog sınırıyla karşılaştırma

Kataloğa hiçbir yeni ürün verisi eklenmedi. Mevcut 174 HES kaydı (N2XY / N2XRY / N2XBY) aynen duruyor.
Yeni alanlar kaynakta yoksa boş ("VERİ YOK") kalır.

## Şema v2 (yeni alanlar, hepsi isteğe bağlı)

| Alan | Açıklama |
|---|---|
| `insulation_thickness_mm`, `sheath_thickness_mm` | Nominal yalıtım / kılıf kalınlığı (kaynakta yazıyorsa) |
| `screen_type` | YOK, BAKIR_TEL, BAKIR_BANT, TEL_VE_BANT, ORGU, FOLYO, FOLYO_VE_ORGU |
| `winding_type` | Sargı sınıflarıyla aynı sözlük (`core.types.WindingClass`) |
| `ovality_max_pct` | İzin verilen en büyük ovalite (%) — yalnızca kaynak belgede varsa |
| `iec_reference` | Yalnızca belge ve madde numarası (≤ 160 karakter). Standart metni kataloğa kopyalanmaz. |
| `field_sources` | Alan bazlı kaynak (JSON): `{"ovality_max_pct": "föy s.4 tablo 2"}`. Yoksa kayıt kaynağı geçerli. |

Kurallar: kalınlık ve ovalite sınırı da ölçü sayılır; kaynaksız girilemez. Geçersiz ekran/sargı türü,
≥ %100 ovalite, uzun "referans" metni reddedilir.

**Geçiş:** Eski (şema 1) veritabanı açılınca önce `<dosya>.v1.bak` yedeği alınır, sonra yeni sütunlar
eklenir (`ALTER TABLE ADD COLUMN`). Veri silinmez, değiştirilmez.

## İçe / dışa aktarma

* CSV / Excel: yeni sütunlar Türkçe başlıklarla eklendi; eski CSV dosyaları da okunur.
* JSON (yeni): `format = cable-vision-catalog`, `schema_version`, alan tanımları, aileler, ürünler;
  boş alan `null`. Daha yeni şema sürümlü dosya reddedilir.
* Komut satırı: `python -m tools.catalog_io <veritabanı> --disari k.json | --iceri k.csv | --kapsama`

## Ölçüm ↔ katalog sınırı (`catalog/compare.py`)

* **Eşleştirme toleransı ≠ uygunluk sınırı.** Eşleştirmedeki ±%5 / 0,3 mm bir varsayımdır. Uygunluk
  kararında yalnızca kaynakta yazan sınır kullanılır: üreticinin min/maks dış çapı, `ovality_max_pct`.
  Kaynak yalnızca yaklaşık değer veriyorsa sonuç `SINIR_YOK` (sınır uydurulmaz). HES kayıtlarının
  hepsi yaklaşık değerdir → şu an hepsi `SINIR_YOK` verir.
* Karar kuralı ölçüm belirsizliğini (U, k=2) hesaba katar: aralık tamamen içeride `UYGUN`, tamamen
  dışarıda `UYGUN_DEGIL`, sınır aralığın içindeyse `BELIRSIZ`. U yoksa `…_BELIRSIZLIKSIZ`.
* mm olmayan / kalibrasyonsuz ölçümle karşılaştırma yapılmaz (`OLCUM_YOK`).
* Arayüze bağlanması Aşama 7'de.
