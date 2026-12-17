# v0.30–v0.32: "Birleşik Teknik Analiz" PDF görevleri

Tarih: 17.12.2026. Kaynak: kullanıcının yüklediği "Cable Vision Analyzer - Birleşik Teknik Analiz, Sistem Mimarisi
ve Uygulama Rehberi" PDF'i. Her sayı koda girmeden önce kaynağa karşı kontrol edildi; doğrulanamayan değerler
koda sabit yazılmadı.

## Görev durumu

| PDF görevi | Durum | Nerede |
|---|---|---|
| V-blok Z kaydırma düzeltmesi | Eklendi (v0.30). Yalnız üstten bakan kamerada uygulanır; iki farklı pim çapıyla regresyon varsa gerek kalmadığı için atlanır. Belirsizliğe "vblok" bileşeni eklendi. | `calibration/vblock.py`, Ölçek kutusu |
| DC gerilim düşümü 2·I·L·R | Zaten vardı (v0.26, b = 2, X = 0) | `line_sizing/calc.py` |
| IEC 60364-5-52 tabloları, k1·k4 | Zaten vardı (v0.26–v0.27) | `line_sizing/data/` |
| Adyabatik S = √(I²t)/k | Eklendi: koruma cihazının geçirdiği I²t girilebilir; k 115/143 zaten vardı | `LineInput.let_through_i2t_a2s` |
| Ölçümden hat hesabına aktarım + IEC 60228 uyarısı + R20 | Eklendi (v0.30) | `line_sizing/transfer.py`, "Hat hesabına gönder" |
| EN 62444 rakor seçici + pano deliği | Eklendi. Metrik rakor sıkma aralıkları üretici tablosundan; M20 deliği 20,4 mm (PDF'teki 20,5 değil) | `installation/`, 7. Tesisat |
| Boru/kanal doluluğu | Eklendi: boru 1 kablo %53, 2 kablo %31, 3+ kablo %40; kanal %45; dirsek toplamı ≤ 360° | `installation/data/fill_rules.json` |
| En küçük bükülme yarıçapı | Eklendi: üretici kuralları (NYY 12×D, N2XH tek damar 15×D / çok damar 12×D vb.). Esnek kablolarda kaynak yok → VERİ YOK, kullanıcı katsayısı girilebilir. IEC 60502 kurulum bükme yarıçapı vermediği için PDF'teki atıf kullanılmadı. | `installation/data/bending_radius.json` |
| HD 308 S2 damar renk kodu (3G/3X…) | Eklendi (v0.31) | `cross_section/core_code.py` |
| Silindir yüzeyini açma + OCR | Eklendi (v0.31) | `ocr/unwrap.py` |
| IEC 60811 6 nokta kalınlık + eşmerkezlilik | 6 nokta ölçümü eklendi. PDF'teki %70/%80 eşmerkezlilik sınırı standartta bulunamadı → kullanıcı kuralı olarak bırakıldı | `cross_section/six_point.py` |
| İletken sınıfı + yüksük notu | Eklendi (HD 361 kodundan sınıf, DIN 46228 yüksük notu) | `catalog/conductor_class.py` |
| Zs (TN) kontrolü | Eklendi (v0.32): Zs = Ze + L·(Rfaz + RPE), dirençler 70/90 °C'de; Zs·Ia ≤ U0; en uzun hat | `line_sizing/advanced.py`, 8. sekme |
| TT, RA·IΔn ≤ 50 V | Eklendi (v0.32) | aynı yer |
| PE kesiti | Eklendi: ≤16 → Sfaz; 16–35 → 16; >35 → Sfaz/2 | aynı yer |
| 3. harmonikli nötr | Eklendi: %33'e kadar faz akımına göre, üstünde IN = 3·h3·IB ile nötr akımına göre | aynı yer |
| Ekonomik kesit | Basitleştirilmiş toplam maliyet olarak eklendi; fiyatlar kullanıcı girdisi. IEC 60287-3-2'nin tam formülü uygulanmadı | aynı yer |
| IEC 60364-6 kabul testi kayıtları | Eklendi: yalıtım direnci (≤500 V devre 500 V DC ≥1 MΩ; SELV 250 V ≥0,5 MΩ; >500 V 1000 V ≥1 MΩ), RCD 1×IΔn ≤300 ms, 5×IΔn ≤40 ms, ölçülen Zs; SQLite'a kaydedilir | `AcceptanceStore`, `kabul_testleri.sqlite` |
| Referans arayüz (3 sütun + alt geçmiş) | Sekmeler korunarak Ölçüm sayfası üç sütun yapıldı; geçmiş "Geçmiş ve Raporlar" sayfasında | `interface/main_window.py` |

## Kod içine alınmayanlar ve nedeni

- Kablo tavası %40–60 doluluk: kaynakta doğrulanamadı.
- Poliamid/pirinç rakor ayrı aralıkları: üreticiye göre değişiyor, tek tablo yok.
- Tablo 41.1'in U0 ≤ 120 V ve U0 > 400 V satırları ile TT dağıtım devresi süresi: doğrulanmadı, VERİ YOK verilir.
- Sigorta için Ia: üretici açma eğrisinden kullanıcı girer.

## Kaynaklar

Schneider Electric Electrical Installation Guide (wiki): koruma iletkeni ve nötr kesiti sayfaları; IEC 60364-4-41
ve IEC 60364-6 önizlemeleri; IEC 61008-1 açma süreleri (üretici teknik notlarıyla çapraz kontrol); Bimed ve ABB
rakor tabloları; HES, Lapp ve Öznur Kablo bükme kuralları; NEC Chapter 9 Table 1, NEC 358.26, IET Guidance Note 1;
HD 308 S2 renk tablosu. Erişim: 16–17.12.2026. Resmî standart metinleriyle tam karşılaştırma yapılmadı.

## Testler

`tests/unit/test_v30_installation.py`, `tests/integration/test_v30_installation_ui.py`,
`tests/unit/test_v31_section_extras.py`, `tests/unit/test_v32_earthing.py`,
`tests/integration/test_v32_earthing_ui.py`; Ölçüm sayfası üç sütun düzeni `test_workbench.py` içinde.
