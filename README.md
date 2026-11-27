# Cable Vision Analyzer

USB/bilgisayar kamerasıyla kablo dış çapı, iç çapı (kesit görüntüsünden) ve
sargı geometrisini ölçmeyi hedefleyen masaüstü yazılımı.

**Mevcut durum (v0.5): Faz 1 — kamera prototipi + canlı çap ön ölçümü (yuvarlak nesne/yüzük tespiti,
2 sn'de bir yeniden tarama), AI nesne doğrulayıcı (hazır model + uygulama içinden eğitim),
proje/numune/oturum çalışma alanı, SQLite kablo kataloğu (yalnızca kaynaklı veri), ayrı bildirim
sistemi, numune doğrulama altyapısı.**
Doğrulanmış kalibrasyon (Faz 2) henüz yok. Canlı çap piksel olarak ölçülür; mm yalnızca
"hızlı ölçek" alınırsa ve **TAHMİNİ** etiketiyle gösterilir. Ayrıntı:
`docs/CANLI_CAP_VE_KATALOG.md` ve `docs/YUVARLAK_NESNE_VE_AI.md`.

## Kurulum (Windows 10/11, Python 3.12)

```bat
cd CABLE_VISION_ANALYZER
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Çalıştırma

```bat
python main.py                 :: gerçek kamera
python main.py --fake-camera   :: kamerasız deneme (Kamera 0: yan görünüş, 1: uç kesit, 2: kâğıt üzerinde yüzük)
```

Arayüz (ayrıntı `docs/AI_VE_CALISMA_ALANI.md`): **+ Numune → Tara → Aç → Canlı analiz (F5) →
Ölçümü kaydet (Ctrl+M).** Ölçümler `results/calisma_alani.sqlite` veritabanına, görüntüleri
`results/captures/<numune>/` klasörüne yazılır. Koyu/açık tema araç çubuğundan değiştirilir.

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
* `catalog/data/kaynakli/*.csv` — üretici föylerinden aktarılan kayıtlar (veritabanının tohumu)
* `validation/sablonlar/` — numune / referans ölçüm / görüntü / sonuç şablonları; rapor: `python -m tools.evaluate_validation <klasör>`
* `PROJE_GEREKSINIMLERI.md` — ilk gereksinim taslağı (şartname v1.0 kararları önceliklidir)

## Test edilen sürümler

Geliştirme ortamı (Linux, kamerasız): Python 3.13.18, opencv-python-headless 5.1.0,
numpy 2.5.3, PyQt5 5.15.11, pytest 9.1.1, pytest-qt 4.5.0. Windows + Python 3.12
üzerinde henüz test edilmedi.
