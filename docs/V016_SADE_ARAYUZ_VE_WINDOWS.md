# v0.16 — Sade arayüz ve Windows kararlılığı

**Tarih:** 10.12.2026 · Temel: v0.15.2 · Testler: 479 geçti, 14 atlandı (Python 3.13); sabit sürümlerle Python 3.11'de de çalıştırıldı.

Yol haritasının (`rapor/UST_SEVIYE_YOL_HARITASI_v016.md`) 1. adımı
ve arayüz sadeleştirmesi. Hiçbir modül silinmedi.

## 1. Basit / gelişmiş mod

| | Basit mod (varsayılan) | Gelişmiş mod |
|---|---|---|
| Araç çubuğu | Kamera seçimi, Aç, Canlı analiz, Yakala, Ölçümü kaydet, PDF rapor, Tema | + Tara, Kapat, Yeniden tara, PNG, Etiketle, Toplu analiz, Numune, Yerleşim |
| Menüler | Dosya, Kamera, Ölçüm, Görünüm, Yardım | + Yapay Zekâ, Simülasyon |
| Sağ panel | Ölçüm, Analiz | + Kamera (özellikler, çözünürlük, kayıt klasörü), Yapay Zekâ |
| Ölçüm sekmesi | Canlı analiz, Ölçümü kaydet, tıklama ipucu, hızlı ölçek + kalibrasyon sihirbazı, beklenen kablo | + çerçeve boyutu, tarama aralığı, nesne listesi, zemin öğrenme, görüntü kalitesi, ek tolerans, uygunluk paneli |
| Sol panel | Gizli | Çalışma alanı (numune, oturum, referans) |
| Alt panel | Ölçüm geçmişi, Yakalanan kare | + Kablo kataloğu, Bildirimler, Olay günlüğü |
| Durum çubuğu | Durum, ölçek, kalite, FPS | + numune, mercek düzeltmesi, AI, kare boyutu |

* Geçiş: sağ üst köşedeki **Gelişmiş mod** düğmesi, Görünüm menüsü veya **Ctrl+G**. Seçim `results/arayuz.json`
  dosyasında (`ui_mode`) saklanır.
* Basit modda **numune seçmeden kayıt**: "Ölçümü kaydet" günün `Hızlı ölçüm GG.AA.YYYY` numunesini açar
  (yoksa oluşturur; beklenen kablo seçiliyse numuneye yazılır).
* Yardım → **Hızlı başlangıç**: 5 adımlık kullanım özeti.
* Küçük düzeltmeler: kamera seçimi araç çubuğuna taşındı; sağ panelde yatay kaydırma kaldırıldı (satırlar
  kayıyor); uzun düğme adları kısaltıldı (ayrıntı ipucunda); aynı çap değerinin iki kez gösterilmesi basit
  modda kaldırıldı.

Ekran görüntüleri (sahte kamera): `docs/v016_basit_mod.png`, `docs/v016_gelismis_mod.png`.

## 2. Windows kararlılığı

* **`requirements-lock.txt`** — sabit sürümler (pip constraints): numpy 2.2.6, opencv-python-headless 5.1.0.95,
  PyQt5 5.15.11 / Qt5 5.15.2 / sip 12.17.0, openpyxl 3.1.5, reportlab 4.4.4, onnxruntime 1.22.1
  (kullanıcının bilgisayarında 1.32.0 içe aktarılırken çökmüştü). Bu sürümlerin win_amd64 paketleri
  Python 3.11, 3.12 ve 3.13 için `pip download` ile denetlendi.
* **`BASLAT.bat`** — kurulum `-c requirements-lock.txt` ile; çıktı `logs\kurulum.log`; kilit dosyası
  değişince (yeni sürüm) paketler kendiliğinden yeniden kurulur; `--onar` sanal ortamı silip baştan kurar;
  Python 3.12 → 3.11 → 3.13 sırasıyla aranır; hata olursa çökme kaydı ekrana yazılır.
* **Çökme kaydı** — `faulthandler` artık her zaman `logs/cokme_kaydi.log` dosyasına yazar (önceden konsol
  varsa yalnızca konsola). Önceki çalıştırma çöktüyse kayıt `cokme_kaydi_onceki.log` olarak saklanır ve bir
  sonraki açılışta günlüğe uyarı olarak yazılır.
* **Sürüm farkı uyarısı** — `main.py --check` ve açılış denetimi, kurulu sürümleri kilit dosyasıyla
  karşılaştırır ve farkları listeler.
* **OpenCV 4.x uyumu** — kalibrasyon testindeki `undistortPoints(criteria=…)` çağrısı yalnızca OpenCV 5'te
  vardı; 4.x için `undistortPointsIter` kullanılıyor (uygulama kodu etkilenmiyordu).

## 3. Bulgular (düzeltilmedi)

* `test_realistic_three_core_section[kw2]` (bulanık, birbirine değen 3 damar): damar çapı OpenCV 5.1'de
  %+3,9, OpenCV 4.12'de %+4,3 (sınır %4). Algoritma sınırda; gerçek kesit görüntüleriyle ele alınmalı. Bu
  nedenle kilit dosyası OpenCV 5.1'de bırakıldı.
* `test_round_object_rescan_cycle_and_ai_fallback` Python 3.11 çalıştırmasında bir kez başarısız oldu, üç
  tekrarda ikisi geçti: zamanlamaya bağlı kararsız test (takip karesinde nesne listesi boş gelebiliyor).
* Windows'ta gerçek deneme hâlâ yapılmadı; `BASLAT.bat` bu ortamda çalıştırılamadı.

## 4. Testler

Yeni: `tests/integration/test_v16_simple_mode.py` (3 test: varsayılan basit mod, gelişmiş moda geçiş ve
kalıcılık, numunesiz kayıt), `tests/unit/test_startup_check.py` (+3 test: kilit dosyası, sürüm farkı,
çökme kaydı). Çalışma tezgâhı testleri gelişmiş modda çalışır.

## 5. v0.16.1 — Katalogda uygun kabloyu gösterme

* Ölçüm sekmesinde "Uygun kablolar" listesi (en çok 8 aday; çap aralığı ve tutarlılık skoru; çift tık =
  beklenen kablo). Katalog kutusu canlı ölçümün hemen altına taşındı.
* Canlı görüntü altındaki satır en iyi adayı gösterir: `Katalog: <kablo> (+N aday) · TAHMİNİ`.
* `check_against_catalog(..., core_count=)`: uç kesitte sayılan damar sayısı, katalogda damar sayısı farklı
  olan kayıtları eler; damar sayısı VERİ YOK olanlar sona alınır. `CatalogCheckResult.core_count`,
  `excluded_by_cores`, `best`.
* Koyu temada nötr katalog sonucu görünmüyordu (#222 renk) — düzeltildi.
* Testler: `tests/unit/test_v161_catalog_match.py`, `test_main_window.py` genişletildi. 482 geçti.
* Doğruluk hedefi ve özellik önerileri: `rapor/DOGRULUK_HEDEFI_VE_OZELLIK_ONERILERI_v0161.md`.
