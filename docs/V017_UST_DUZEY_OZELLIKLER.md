# v0.17 — Üst düzey özellikler (12 özellik)

Tüm özellikler var olan modüllere eklendi; hiçbir çalışan modül silinmedi. Sentetik veya simülasyon
sonuçları gerçek doğruluk olarak sunulmaz: gerçek doğruluk ancak **Doğrulama sihirbazı** ile gerçek
kablolar ve kumpas/mikrometre referansıyla ölçülür.

| # | Özellik | Nerede | Kod |
|---|---------|--------|-----|
| 1 | Doğrulama sihirbazı: %90 hedefi (Wilson güven aralığı), Gage R&R, katalog top-1/top-3, damar sayısı, PDF | Ölçüm → Doğrulama sihirbazı | `validation/gage.py`, `interface/validation_dialog.py`, `reports/validation_report.py` |
| 2 | Çok ipuçlu katalog eşleştirme: çap × damar sayısı × yeşil-sarı damar × kesit × baskı (OCR) | Ölçüm sekmesi "Uygun kablolar" | `measurement/multi_cue.py` |
| 3 | OCR (rapidocr) varsayılan kurulumda | BASLAT.bat | `requirements-lock.txt` |
| 4 | İki yönlü ölçüm (0° / 90°): ortalama çap, ovalite, belirsizlik | Ölçüm sekmesi | `measurement/two_direction.py` |
| 5 | Üretim modu: büyük GEÇ / KAL / BELİRSİZ, koruma bandı (ISO 14253-1), sayaçlar, sesli uyarı, kararlı ölçümü otomatik kayıt | Üretim sekmesi | `measurement/production.py`, `interface/production_panel.py` |
| 6 | SPC kontrol kartı: X̄–R, Western Electric kuralları, Cp/Cpk, PNG | Ölçüm → SPC kontrol kartı | `measurement/spc.py`, `interface/spc_dialog.py` |
| 7 | Kurumsal PDF şablonu: firma, logo, rapor no (ÖNEK-YYYYAAGG-NNN), QR doğrulama özeti, imza alanı | Dosya → Rapor şablonu | `reports/branding.py`, `interface/branding_dialog.py` |
| 8 | Kullanıcılar ve roller (Operatör / Mühendis / Yönetici), değiştirilemez denetim izi + CSV, 180 günden eski kalibrasyon uyarısı | Dosya → Kullanıcı değiştir / Denetim izi | `workspace/project_db.py`, `interface/user_dialog.py` |
| 9 | QR / barkod etiketinden numune açma | Ölçüm sekmesi "Numune etiketini oku" | `core/code_reader.py` |
| 10 | Windows kurulum paketi: PyInstaller tarifi + Inno Setup betiği | `packaging\PAKETLE.bat` | `packaging/` |
| 11 | Aktif öğrenme: "Düzelt ve Öğret" → etiketli kare veri setine, düzeltme günlüğü, yeniden eğitim önerisi | Analiz sekmesi, Yapay Zekâ → Aktif öğrenme durumu | `dataset_tools/active_learning.py` |
| 12 | İngilizce arayüz ve PDF rapor, yeniden başlatmadan dil değişimi | Görünüm → Dil / Language | `core/i18n.py` |

## Önemli notlar

* **%90 doğruluk** iddiası ancak doğrulama sihirbazındaki karar "HEDEF KARŞILANDI" olduğunda yapılabilir
  (≈150 ölçüm: 30 kablo × 5 tekrar, Wilson alt sınırı ≥ %85). Şu an gerçek veri olmadığından karar "YETERSİZ VERİ"dir.
* **Roller parola sistemi değildir**: amaç ölçümü kimin yaptığını kayda geçirmek ve operatörün gelişmiş
  ayarlara girmesini önlemektir. Operatör rolü yalnızca basit modu kullanır.
* **Denetim izi** SQLite tetikleyicileriyle korunur (UPDATE/DELETE reddedilir). Numune, referans, ölçüm, silme,
  oturum açma, arayüz modu, kalibrasyon, rapor ve aktif öğrenme düzeltmeleri yazılır.
* **Aktif öğrenme** eğitimi kendiliğinden başlatmaz. 20 düzeltme birikince öneri çıkar; eğitim model
  atölyesinden yapılır ve yeni model kayıtta ADAY durumundadır.
* **İngilizce**: menüler, düğmeler, sekmeler, etiketler ve PDF başlık/etiketleri çevrilir. Çalışma anında
  üretilen uzun metinler (analiz özetleri, katalog mesajları, uyarılar) bu sürümde Türkçe kalır.
* **Kurulu sürüm** verileri `%LOCALAPPDATA%\CableVisionAnalyzer` altına yazar (Program Files yazılamaz);
  `CVA_DATA_DIR` ortam değişkeni bunu değiştirir. Kaynaktan çalışırken eskisi gibi proje klasörü kullanılır.
  Paket Linux'ta derlenip açıldı (pencere, onnxruntime denemesi ve veri klasörü doğrulandı). Windows .exe ve
  Inno Setup kurulumu bu ortamda üretilemez; `packaging\PAKETLE.bat` Windows'ta çalıştırılmalıdır.
* **Lisans**: PyQt5 GPL v3'tür. Kapalı kaynak ticari dağıtım için Riverbank ticari lisansı ya da PySide6 (LGPL)
  geçişi gerekir. Ultralytics (AGPL) ve torch pakete dahil edilmez.

## Ekran görüntüleri

* `docs/v017_uretim_modu.png` — Üretim sekmesi (GEÇ)
* `docs/v017_spc.png` — X̄–R kartı, Cp/Cpk (örnek veri)
* `docs/v017_dogrulama.png` — doğrulama sihirbazı
* `docs/v017_ingilizce.png` — İngilizce arayüz
* `docs/v017_denetim_izi.png` — denetim izi

## Testler

Python 3.13: 519 geçti, 14 atlandı (torch yok). Python 3.11 + requirements-lock + OCR: 522 geçti, 11 atlandı.
`tests/integration/test_camera_worker.py::test_round_object_rescan_cycle_and_ai_fallback` zamanlamaya bağlı
olarak ara sıra düşer (v0.16'da da aynı; bu sürümle ilgisi yok).
