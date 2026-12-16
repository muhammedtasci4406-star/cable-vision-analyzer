# v0.26 — Hat Hesabı (kablo kesiti, gerilim düşümü, kısa devre)

Menü: **Ölçüm → Hat hesabı…** veya sol gezinme listesinde **Hat Hesabı (kablo kesiti)**. Ayrı bir pencerede
altı sekme açılır:

| Sekme | İçerik |
|---|---|
| 1. Hat Bilgileri | Sistem (1F/3F), gerilim, akım, cosφ, uzunluk, malzeme (Cu/Al), yalıtım (PVC/XLPE), iletken sınıfı, döşeme yöntemi (A1, A2, B1, B2, C, D, E, F), ortam/toprak sıcaklığı, toprak ısıl direnci, gruplama, 3. harmonik, gerilim düşümü sınırı, koruma cihazı, kısa devre akımı |
| 2. Kesit Seçimi | Önerilen kesit, her kesit için GEÇ / KAL / VERİ YOK, gerekçeler, uyarılar |
| 3. Gerilim Düşümü | ΔU (V ve %), R (iletken çalışma sıcaklığında) ve X ile, hat boyunca ΔU grafiği ve sınır çizgisi |
| 4. Akım Kapasitesi | Tablo değeri Iz, k1·k2·k3·k4·k5 düzeltmeleri ve kaynakları, düzeltilmiş I'z |
| 5. Koruma ve Kısa Devre | IB ≤ In ≤ Iz, gG için In ≤ Iz/k3; I²t ≤ k²S²; hat sonu en küçük kısa devre akımında açma |
| 6. Kaynak Tablolar | Kullanılan her tablonun standart maddesi, kaynak adresi, erişim tarihi, durumu ve notları |

PDF raporu: 2. sekmedeki **PDF raporu** düğmesi.

## Hesap kuralları
- Direnç **iletkenin çalışma sıcaklığında**: R = R20·(1 + α20·(θ − 20)). Varsayılan θ = yalıtımın izin verilen
  en yüksek sıcaklığı (PVC 70 °C, XLPE 90 °C); "TAHMİNİ" modda yük oranından sıcaklık kestirilir ve raporda
  belirtilir.
- ΔU = b·IB·L·(R·cosφ + X·sinφ), b = 2 (1F) veya √3 (3F). X girilmezse 0,08 Ω/km (kaynaktaki tipik değer,
  raporda belirtilir).
- Akım kapasitesi IEC 60364-5-52 tablolarından **döşeme yöntemine göre**; düzeltme katsayıları ara değer
  üretilmeden, daha kötü yöndeki tablo değeri ile alınır. Tablo dışı → **VERİ YOK**, sonuç üretilmez.
- Kısa devre ısıl dayanımı: S ≥ √(I²t)/k (IEC 60364-4-43 Tablo 43A k değerleri).
- Hat sonu en küçük kısa devre (yaklaşık yöntem 0,8·U/Z, R en yüksek sıcaklıkta, büyük kesitte deri etkisi
  payı) ile koruma cihazının manyetik açma akımı karşılaştırılır.
- Girilmeyen koruma/kısa devre bilgisi → ilgili kontrol **KONTROL EDİLMEDİ** (geçti sayılmaz, raporda görünür).

## Kaynaklar ve sınırlar
- Tablolar `line_sizing/data/*.json`; her dosyada kaynak adresi, sürüm, erişim tarihi ve durum vardır. Kaynağı
  olmayan tablo yüklenmez (TableError).
- Kaynak: Schneider Electric Electrical Installation Guide (IEC 60364 tabanlı) wiki sayfaları ve IEC 60228
  direnç değerleri, erişim 16.12.2026. **Resmi IEC metni ile satır satır karşılaştırılmadı**
  (durum KAYNAKTAN_AKTARILDI).
- Bilinen sapmalar: A1 PVC 2/3 iletken sütun etiketleri kaynakta yer değiştirmiş görünüyor (3 PVC = sütun 3,
  2 PVC = sütun 4 kullanıldı); B.52.18 tablosunda 16 devre / 0,5 m değeri (0,38) tutarsız → VERİ YOK.
- Türkiye mevzuatındaki gerilim düşümü sınırları programa gömülü değildir; kullanıcı sınırı kendisi girer
  (IEC 60364-5-52 G.52.1 önerileri hazır seçenek olarak sunulur).
- Program bir **ön boyutlandırma** aracıdır; proje onayı yerine geçmez.
