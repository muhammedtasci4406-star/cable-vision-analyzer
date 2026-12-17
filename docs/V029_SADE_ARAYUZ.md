# v0.29 — Sade arayüz (tam sayfa sekmeler, KabloSeç düzeni)

Tarih: 16–17.12.2026

## Neden
Önceki sürümde ana pencere sol, sağ ve alt panellerle tek ekrana sığdırılmıştı; kullanıcı bunu karmaşık buldu
ve katalog sayfasını özellikle beğenmedi. Kullanıcının önceki KabloSeç uygulamasındaki düzen (üst başlık,
turkuaz çizgi, adım göstergesi, tam sayfa sekmeler, sade katalog) örnek alındı.

## Sayfalar
| Sekme | İçerik |
|---|---|
| 🏠 Ana Sayfa | Kamera / ölçek / son ölçüm / katalog kartları, 8 iş kutucuğu, 4 adımlık kılavuz |
| 📷 Ölçüm | Canlı görüntü + Kamera / Ölçüm / Yapay Zekâ kontrol sekmeleri, tahmini kablo |
| 🔬 Analiz | Sargı ve uç kesit analizi, yakalanan kare |
| 📚 Katalog | Özet kartları, arama ve süzgeçler, ＋ Ekle / ✎ Düzenle / 🗑 Sil, ayrıntı kartı, içe/dışa aktarma |
| ⚡ Hat Hesabı | v0.26–v0.27 hat hesabı (6 sekme) sayfa içinde |
| 📈 Geçmiş ve Raporlar | Ölçüm geçmişi, geçmiş grafiği, bildirimler, olay günlüğü; gelişmiş modda çalışma alanı ağacı |
| 🏭 Üretim | GEÇ/KAL, iki yönlü ölçüm, kalite kararı |
| ⚙ Ayarlar | Görünüm (mod, tema, dil), ölçüm ve doğruluk, kullanıcı ve rapor, yapay zekâ, kamera, yardım |

## Adım göstergesi
1 Kamera (kamera açık) → 2 Ölçek (ölçek veya doğrulanmış kalibrasyon var) → 3 Ölçüm (canlı analizde mm değeri
var) → 4 Kayıt / Rapor (bu oturumda ölçüm kaydedildi). Yanındaki satır sıradaki işi yazar.

## Katalog sayfası
- Arama birden çok kelimeyi birlikte arar (ör. "nym 3x2,5"); × ve x aynı sayılır.
- Süzgeçler: aile, iletken (bakır / alüminyum), kategori, üretici, yalnızca ölçüme uyanlar; "Süzgeçleri temizle".
- ＋ Ekle / ✎ Düzenle formu: kablo adı ve aile zorunlu; bir ölçü girildiyse üretici, üretici belgesi ve veri
  kaynağı da zorunlu (kaynaksız ölçü kataloğa yazılmaz). Boş alan VERİ YOK kalır.
- 🗑 Sil onay sorar. Üretici tohum verisinden silinen kayıt program yeniden açıldığında geri gelmez.
- ★ Beklenen kablo yap (veya çift tık) seçili kabloyu ölçümde beklenen tip yapar.

## Testler
748 geçti, 15 atlandı (torch / onnxruntime / gerçek kamera gerektirenler).
