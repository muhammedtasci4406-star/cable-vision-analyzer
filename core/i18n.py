"""v0.17 dil katmanı: Türkçe (varsayılan) ↔ İngilizce.

Arayüz metinleri kaynak kodda Türkçe yazılıdır. ``apply_language`` pencere ağacındaki sabit metinleri
(menü, düğme, etiket, sekme, grup başlığı, ipucu) bu sözlükle çevirir; ters sözlükle Türkçeye geri döner,
bu yüzden dil yeniden başlatmadan değiştirilebilir. Analiz özetleri gibi çalışma anında üretilen uzun
metinler bu sürümde Türkçe kalır (bkz. docs/V017_UST_DUZEY_OZELLIKLER.md).
"""
from __future__ import annotations

LANGS = {"tr": "Türkçe", "en": "English"}

EN: dict[str, str] = {
    # v0.29 tam sayfa sekmeler ve katalog sayfası
    "🏠 Ana Sayfa": "🏠 Home", "📷 Ölçüm": "📷 Measure", "🔬 Analiz": "🔬 Analysis", "📚 Katalog": "📚 Catalog",
    "⚡ Hat Hesabı": "⚡ Line Sizing", "📈 Geçmiş ve Raporlar": "📈 History & Reports", "🏭 Üretim": "🏭 Production",
    "⚙ Ayarlar": "⚙ Settings", "＋ Ekle": "＋ Add", "✎ Düzenle": "✎ Edit", "🗑 Sil": "🗑 Delete",
    "★ Beklenen kablo yap": "★ Set as expected cable", "Süzgeçleri temizle": "Clear filters",
    "Kayıtlı kablo": "Cables", "Kablo ailesi": "Families", "Üretici": "Manufacturer",
    "Son ölçüme uyan": "Matching last measurement", "Tüm aileler": "All families",
    "⇩ İçe aktar (CSV/Excel)…": "⇩ Import (CSV/Excel)…", "⇧ Dışa aktar (CSV/Excel)…": "⇧ Export (CSV/Excel)…",
    # menüler
    "Dosya": "File", "Görünüm": "View", "Kamera": "Camera", "Simülasyon": "Simulation", "Yapay Zekâ": "AI",
    "Yardım": "Help", "Ölçüm": "Measurement", "Dil / Language": "Dil / Language",
    "Aktif öğrenme durumu…": "Active learning status…",
    "Dedektörü kendi karelerimle eğit": "Train detector with my own frames",
    "Denetim izi…": "Audit trail…", "Doğrulama klasörüne aktar…": "Export to validation folder…",
    "Doğrulama sihirbazı (%90 hedefi, Gage R&R)…": "Validation wizard (90% target, Gage R&R)…",
    "Hakkında": "About", "Hızlı başlangıç": "Quick start", "Kalibrasyon sihirbazı…": "Calibration wizard…",
    "Kalibrasyon…": "Calibration…", "Kullanıcı değiştir…": "Switch user…",
    "Model atölyesi (veri seti, eğitim, model kaydı, anomali)…":
        "Model workshop (dataset, training, model registry, anomaly)…",
    "Modeli eğit ve değerlendir": "Train and evaluate model", "PDF rapor…": "PDF report…",
    "Rapor şablonu (firma, logo, imza)…": "Report template (company, logo, signature)…",
    "SPC kontrol kartı (X̄–R, Cp/Cpk)…": "SPC control chart (X̄–R, Cp/Cpk)…",
    "Hat hesabı (kablo kesiti, gerilim düşümü, kısa devre)…": "Line sizing (cable size, voltage drop, short circuit)…",
    "Hat Hesabı (kablo kesiti)": "Line Sizing (cable size)",
    "Simülasyon penceresi (sanal kablo + sanal kamera)…": "Simulation window (virtual cable + virtual camera)…",
    "Yerleşik dedektöre dön": "Revert to built-in detector", "Yerleşik modele dön": "Revert to built-in model",
    "Ölçümleri CSV dışa aktar…": "Export measurements to CSV…", "Çıkış": "Exit",
    "Panelleri varsayılan yerleşime döndür": "Reset panels to default layout", "Yerleşim": "Layout",
    "Koyu / açık tema": "Dark / light theme", "Tema": "Theme", "Gelişmiş mod": "Advanced mode",
    # araç çubuğu / düğmeler
    "+ Numune": "+ Sample", "+ Oturum": "+ Session", "+ Referans": "+ Reference", "Aç": "Open",
    "Analiz": "Analysis", "Canlı analiz": "Live analysis", "Canlı çap analizi (F5)": "Live diameter analysis (F5)",
    "CSV dışa aktar…": "Export CSV…", "Düzenle": "Edit", "Etiketle": "Label", "Görüntü Yakala": "Capture Image",
    "Kameraları Tara": "Scan Cameras", "Kameraları tara": "Scan cameras", "Kamerayı Aç": "Open Camera",
    "Kamerayı Kapat": "Close Camera", "Kamerayı kapat": "Close camera", "Kapat": "Close",
    "Kayıt Klasörü…": "Save Folder…", "PDF rapor": "PDF report", "PNG": "PNG", "PNG Kaydet": "Save PNG",
    "Sayaçları sıfırla": "Reset counters", "Seçili kamerayı aç": "Open selected camera",
    "Seçili ölçümü sil": "Delete selected measurement", "Seçimi kaldır": "Clear selection", "Sıfırla": "Reset",
    "Tara": "Scan", "Toplu analiz": "Batch analysis", "Yakala": "Capture", "Yeniden tara": "Rescan",
    "Yeni numune (Ctrl+N)": "New sample (Ctrl+N)", "Yeni yuvarlak nesne taraması": "New round-object scan",
    "Yakalanan kareyi kaydet": "Save captured frame", "Yakalanan kareyi AI veri setine etiketle":
        "Label captured frame for AI dataset",
    "Tam çözünürlüklü kare yakala (Boşluk)": "Capture full-resolution frame (Space)",
    "Zemini sil": "Clear background", "Zemini öğren (kablo yokken)": "Learn background (without cable)",
    "Çözünürlükleri Tespit Et": "Detect Resolutions", "Özellikleri Yenile": "Refresh Properties",
    "Ölçeği bu referansla al": "Take scale from this reference", "Ölçeği sil": "Clear scale",
    "Ölçümü kaydet": "Record measurement", "Şimdi yeniden tara": "Rescan now",
    "Numune etiketini oku (QR / barkod)": "Read sample label (QR / barcode)",
    "İki yönlü ölç: 0° al": "Two-direction: take 0°", "İki yönlü ölç: 90° al": "Two-direction: take 90°",
    "Doğru damar sayısını kaydet": "Save correct core count", "Doğru sargı tipini kaydet": "Save correct winding type",
    "Sargı analizi (yakalanan kare)": "Winding analysis (captured frame)",
    "Uç kesit analizi (yakalanan kare)": "Cross-section analysis (captured frame)",
    "Kılıf baskısını oku (yakalanan kare)": "Read jacket print (captured frame)",
    "Üretim modunu aç": "Enable production mode",
    "Kararlı ölçümü otomatik kaydet (her kablo bir kez)": "Auto-record stable measurement (once per cable)",
    "KAL ve BELİRSİZ için sesli uyarı": "Beep on FAIL and UNCERTAIN",
    "Sınır: beklenen kablonun katalog aralığı": "Limits: catalog range of expected cable",
    "Sınır: elle (nominal ± tolerans)": "Limits: manual (nominal ± tolerance)",
    "Yalnızca etkin numune": "Active sample only",
    # sekmeler / gruplar / paneller
    "Bildirimler": "Notifications", "Canlı Çap Analizi": "Live Diameter Analysis",
    "Canlı çap analizi (sarı çerçeve içinde)": "Live diameter analysis (inside yellow frame)",
    "Görüntü Kalitesi": "Image Quality", "Hızlı Ölçek (tahmini mm)": "Quick Scale (estimated mm)",
    "Kablo Kataloğu": "Cable Catalog", "Kablo Kataloğu ile Doğrulama": "Catalog Check",
    "Kamera Özellikleri": "Camera Properties", "Kılıf Baskısı (OCR) ve Katalog Eşleşmesi":
        "Jacket Print (OCR) and Catalog Match",
    "Olay Günlüğü": "Event Log", "Geçmiş Grafiği": "History Chart", "Excel raporu…": "Excel report…",
    "Yenile": "Refresh", "Sargı Analizi (yan görünüş, ön ışık)": "Winding Analysis (side view, front light)",
    "Uç Kesit: Damar Sayısı ve Çapları": "Cross-section: Core Count and Diameters",
    "Düzelt ve Öğret (aktif öğrenme)": "Correct and Teach (active learning)", "Yakalama": "Capture settings",
    "Yakalanan Kare": "Captured Frame", "Ölçüm Geçmişi": "Measurement History", "Üretim": "Production",
    "Üretim modu (GEÇ / KAL)": "Production mode (PASS / FAIL)", "Numune": "Sample", "Durum": "Status",
    "Değer": "Value", "Özellik": "Property", "Referans ölçüm (kumpas / mikrometre)":
        "Reference measurement (caliper / micrometer)",
    # etiketler
    "AI: —": "AI: —", "FPS: —": "FPS: —", "Kalite: —": "Quality: —", "Kare: —": "Frame: —",
    "Kullanıcı: —": "User: —", "Ölçek: yok": "Scale: none", "Mercek düzeltmesi: yok": "Lens correction: none",
    "Sınır: —": "Limits: —", "mm değer yok": "no mm value", "Alet çözünürlüğü (mm):": "Instrument resolution (mm):",
    "Alet:": "Instrument:", "Beklenen kablo:": "Expected cable:", "Bulunan yuvarlak nesneler:": "Round objects found:",
    "Değer:": "Value:", "Ek tolerans:": "Extra tolerance:", "Katalog kaydı:": "Catalog entry:",
    "Nicelik:": "Quantity:", "Nominal:": "Nominal:", "Not:": "Note:", "Numune kodu:": "Sample code:",
    "Referans gerçek çapı:": "Reference true diameter:", "Tolerans (±):": "Tolerance (±):",
    "Uygun kablolar (katalog):": "Matching cables (catalog):", "Yakalamada ortalama:": "Average on capture:",
    "Yeni nesne taraması her:": "New object scan every:", "Çerçeve boyutu:": "Frame size:",
    "Çözünürlük:": "Resolution:", "Ölçen:": "Measured by:", "Üretici (baskı yazısı):": "Manufacturer (print text):",
    "Son yakalanan kare (tam çözünürlük kaydedilir):": "Last captured frame (full resolution is saved):",
    "Analiz sürüyor… (arka planda; arayüz kullanılabilir)": "Analysis running… (in background; UI stays usable)",
    "TAHMİNİ: doğrulanmış kalibrasyon yok": "ESTIMATED: no validated calibration",
    "Ölçek yok — çap yalnızca piksel olarak gösterilir.": "No scale — diameter is shown in pixels only.",
    "Ölçüm kaydetmek için bir numune oluşturun veya seçin.": "Create or select a sample to record measurements.",
    "Kamera açılınca odak ve ışık burada değerlendirilir.": "Focus and lighting are assessed here once the camera is open.",
    "ör. N01 (fiziksel kablo parçası kodu)": "e.g. N01 (physical cable piece code)",
    "Görüntüde kabloya tıklayın (sağ tık: seçimi kaldır). Zemin: yok":
        "Click the cable in the image (right-click: clear). Background: none",
    "Katalogda uygun kabloyu bulmak için mm ölçek gerekir: çapı bilinen bir pimle 'Ölçeği bu referansla al' veya Kalibrasyon sihirbazı.":
        "A mm scale is needed to find the matching cable in the catalog: use a pin of known diameter with "
        "'Take scale from this reference' or the Calibration wizard.",
    "Çift tık: bu kabloyu beklenen kablo olarak seç. Skor yalnızca dış çap tutarlılığıdır; olasılık değildir.":
        "Double-click: select this cable as the expected cable. The score is diameter consistency only, not a probability.",
    "Uyan tiplerin tamamı alttaki Kablo Kataloğu tablosunda yeşil/sarı işaretlenir.":
        "All matching types are highlighted green/yellow in the Cable Catalog table below.",
    "Kenar genişliği bir göstergedir (odak/hareket), ölçüm belirsizliğine katılmaz.":
        "Edge width is an indicator (focus/motion); it is not added to measurement uncertainty.",
    "mm değerleri yalnızca ölçek varken yazılır; ölçek yoksa boş (—) kalır, 0 yazılmaz. Çap tutarlılığı bir olasılık değildir.":
        "mm values are written only when a scale exists; otherwise they stay empty (—), never 0. "
        "Diameter consistency is not a probability.",
    "Karar kuralı: ölçüm ± belirsizlik aralığı sınırların tamamen içindeyse GEÇ, tamamen dışındaysa KAL, sınırı kesiyorsa BELİRSİZ. mm ölçek gereklidir. Doğrulanmamış ölçekle verilen karar TAHMİNİDİR.":
        "Decision rule: PASS if measurement ± uncertainty lies fully inside the limits, FAIL if fully outside, "
        "UNCERTAIN if it crosses a limit. A mm scale is required. A decision with an unvalidated scale is ESTIMATED.",
    "Sonuç yanlışsa doğrusunu seçip kaydedin: kare veri setine etiketli eklenir, yeterli düzeltme birikince model atölyesinden yeniden eğitim önerilir.":
        "If the result is wrong, pick the correct one and save: the frame is added to the dataset with its label; "
        "once enough corrections accumulate, retraining is suggested in the model workshop.",
    "Kabloyu ölçün (0°), sonra kendi ekseni etrafında 90° döndürüp yeniden basın. Ortalama çap ve ovalite bir sonraki kayda eklenir.":
        "Measure the cable (0°), then rotate it 90° about its axis and press again. Mean diameter and ovality "
        "are added to the next record.",
    "Makara/numune etiketini kameraya gösterin: okunan kodla numune açılır (yoksa oluşturulur), sonraki kayıtlar bu numuneye gider.":
        "Show the reel/sample label to the camera: the sample with that code is opened (or created) and the "
        "next records go to it.",
    "Canlı sonucu ve tam çözünürlüklü kareyi etkin numuneye kaydeder (basit modda numune otomatik açılır)":
        "Records the live result and the full-resolution frame to the active sample (simple mode opens a sample automatically)",
    "Canlı sonucu etkin numune/oturuma kaydet (Ctrl+M)": "Record live result to active sample/session (Ctrl+M)",
    "Etkin numunenin ölçümlerinden PDF rapor oluştur (Ctrl+P)": "Create PDF report from active sample's measurements (Ctrl+P)",
    "Basit mod: yalnızca ölçüm için gerekenler. Gelişmiş mod: çalışma alanı, katalog, yapay zekâ, simülasyon ve tüm ayarlar (Ctrl+G)":
        "Simple mode: only what measuring needs. Advanced mode: workspace, catalog, AI, simulation and all settings (Ctrl+G)",
    "Kayıtlı fotoğraf/videoları kamera olmadan analiz et, Excel'e yaz":
        "Analyse saved photos/videos without a camera and write to Excel",
    "Mercek düzeltmesi (satranç tahtası) + pim regresyonu D = a·px + b":
        "Lens correction (chessboard) + pin regression D = a·px + b",
    "Her numune için dış çapı en az 3 farklı noktadan girin (tekrarlar otomatik numaralanır).":
        "Enter the outer diameter at 3 or more points for each sample (repeats are numbered automatically).",
    # üretim kararı
    "GEÇ": "PASS", "KAL": "FAIL", "BELİRSİZ": "UNCERTAIN", "SINIR YOK": "NO LIMITS", "mm YOK": "NO mm",
    # PDF
    "Kablo Ölçüm Raporu": "Cable Measurement Report", "Rapor no": "Report no", "Yazılım": "Software",
    "Rapor tarihi": "Report date", "Ölçüm sayısı": "Number of measurements", "Hazırlayan": "Prepared by",
    "Özet": "Summary", "Numune / oturum": "Sample / session", "Zaman": "Time", "Görünüş": "View type",
    "Görüntü dosyası": "Image file", "Çap ölçümü": "Diameter measurement", "Dış çap (px)": "Outer diameter (px)",
    "Dış çap (mm)": "Outer diameter (mm)", "İç çap (mm)": "Inner diameter (mm)", "Ölçek kimliği": "Scale ID",
    "Kontrast / dairesellik": "Contrast / circularity", "Görüntü kalitesi": "Image quality",
    "İki yönlü ölçüm (0° / 90°)": "Two-direction measurement (0° / 90°)", "Ortalama": "Mean",
    "Ovalite": "Ovality", "Üretim kararı": "Production decision", "Karar": "Decision", "Sınır": "Limits",
    "Katalog karşılaştırması": "Catalog comparison", "Katalog karşılaştırması yapılmadı.": "No catalog comparison.",
    "Sonuç": "Result", "Beklenen tip": "Expected type", "Ölçüm aralığı (mm)": "Measurement interval (mm)",
    "Kayıt": "Entry", "Aile": "Family", "Katalog aralığı (mm)": "Catalog range (mm)",
    "Nominalden sapma (mm)": "Deviation from nominal (mm)", "Tutarlılık skoru*": "Consistency score*",
    "Uyarılar": "Warnings", "Uyarı": "Warning", "Numune": "Sample", "Beklenen": "Expected",
    "En iyi katalog": "Best catalog match", "Dış Ø (px)": "Outer Ø (px)", "Dış Ø (mm)": "Outer Ø (mm)",
    "No": "No", "Sayfa": "Page", "Kesit / yuvarlak": "Section / round", "Yan görünüş": "Side view",
    "Uç kesit analizi": "Cross-section analysis", "Kılıf baskısı (OCR)": "Jacket print (OCR)",
    "Sargı analizi": "Winding analysis", "Dış yüzey kusur adayları": "Outer surface defect candidates",
    "Yüzey kusur adaylarını bul (yakalanan kare)": "Find surface defect candidates (captured frame)",
    "Dış Yüzey: Kusur Adayları (yan görünüş)": "Outer surface: defect candidates (side view)",
    "Manuel ölçüm (iki nokta, çok nokta, çember, çizgi profili)…":
        "Manual measurement (two points, polyline, circle, line profile)…",
    "Kalite kuralları (yalıtım / kılıf en ince kalınlık, kaynaklı)…":
        "Quality rules (insulation / sheath minimum thickness, with source)…",
    "KAL ve UYARI için sesli uyarı": "Beep on FAIL and WARNING",
    "Üretim modu (GEÇ / UYARI / KAL / DOĞRULANMADI)": "Production mode (PASS / WARNING / FAIL / UNVERIFIED)",
    "UYARI": "WARNING", "DOĞRULANMADI": "UNVERIFIED",
    "Karar kuralı: ölçüm ± belirsizlik aralığı sınırların tamamen içindeyse GEÇ, tamamen dışındaysa KAL, sınırı kesiyorsa UYARI. Doğrulanmış kalibrasyon yoksa (hızlı ölçek) GEÇ verilmez: DOĞRULANMADI; sınır dışı görünen ölçüm UYARI olur. Sınır yoksa DOĞRULANMADI.":
        "Decision rule: if measurement ± uncertainty lies fully inside the limits → PASS, fully outside → FAIL, "
        "crossing a limit → WARNING. Without a validated calibration (quick scale) PASS is never given: "
        "UNVERIFIED; an apparent out-of-limit result becomes WARNING. No limits → UNVERIFIED.",
    "Doğrulanmamış sistem: mm değerleri TAHMİNİ": "Unvalidated system: mm values are ESTIMATED",
    "Hazırlayan / Ölçen": "Prepared / measured by", "Onaylayan": "Approved by", "İmza": "Signature",
    "Tarih": "Date", "Kalibrasyon sertifikası": "Calibration certificate", "İmza / tarih:": "Signature / date:",
    "<b>Hazırlayan</b>": "<b>Prepared by</b>", "<b>Onaylayan</b>": "<b>Approved by</b>",
    "Çap ölçümü": "Diameter measurement", "Referans ölçümler": "Reference measurements",
    "Katalog kaydı": "Catalog entry", "Aile / üretici": "Family / manufacturer",
    "Ölçüm sayısı (mm olan)": "Measurements (with mm)", "Ortalama dış çap (mm)": "Mean outer diameter (mm)",
    "Standart sapma (mm)": "Standard deviation (mm)", "Referans ortalaması (mm)": "Reference mean (mm)",
    "Sapma: ölçüm − referans (mm)": "Bias: measured − reference (mm)", "Büyüklük": "Quantity", "Cihaz": "Instrument",
    "Tekrar": "Repeat", "Kamera": "Camera",
    "Bu rapor yazılımın ürettiği sonuçları içerir. Sistem henüz fiziksel referanslarla doğrulanmamıştır (Faz 2 kalibrasyonu yapılmadı). Doğrulanmış kalibrasyonu olmayan mm değerleri TAHMİNİDİR. Katalog tutarlılık skorları ve sınıf skorları olasılık değildir. Ölçülmeyen değerler “—” ile gösterilir. Baskıdan okunan bilgiler okunan metindir, ölçüm değildir.":
        "This report contains results produced by the software. The system has not yet been validated against "
        "physical references (Phase 2 calibration not done). mm values without a validated calibration are "
        "ESTIMATED. Catalog consistency scores and class scores are not probabilities. Unmeasured values are "
        "shown as “—”. Information read from the print is the read text, not a measurement.",
    # CVA 1.0 Faz 1: sayfa haritası, kamera ayarları ve profiller
    "Sayfalar": "Pages",
    "Gösterge Paneli (planlı)": "Dashboard (planned)",
    "Canlı Kamera": "Live Camera",
    "Kesit Analizi (kısmi)": "Cross Section Analysis (partial)",
    "Dış Yüzey Analizi (kısmi)": "Outer Surface Analysis (partial)",
    "Manuel Ölçüm (planlı)": "Manual Measurement (planned)",
    "Otomatik Ölçüm": "Automatic Measurement",
    "Kalibrasyon (kısmi)": "Calibration (partial)",
    "Yapay Zekâ Modelleri": "AI Model Management",
    "Kalite Kontrol (kısmi)": "Quality Control (partial)",
    "Raporlar (kısmi)": "Reports (partial)",
    "Ayarlar (kısmi)": "Settings (partial)",
    "Kamera Ayarları ve Profiller": "Camera Settings and Profiles",
    "Ayar:": "Setting:",
    "Ayarı Uygula": "Apply Setting",
    "Profil:": "Profile:",
    "Profil Kaydet…": "Save Profile…",
    "Profili Uygula": "Apply Profile",
    "Sil": "Delete",
    "Görüntüyü Dondur": "Freeze Image",
    "Dondurmayı Kaldır": "Unfreeze",
    "Analiz: —": "Analysis: —",
    "Kamera açık değil.": "Camera is not open.",
    # CVA 1.0 Faz 2: metroloji
    "Manuel Ölçüm (kısmi)": "Manual Measurement (partial)",
    "Kalibrasyon": "Calibration",
    "Manuel ölçüm (iki nokta)…": "Manual measurement (two points)…",
    "1. Mercek (satranç / ChArUco)": "1. Lens (chessboard / ChArUco)",
    "2. Ölçek (pimler)": "2. Scale (pins)",
    "3. Düzlem (ChArUco)": "3. Plane (ChArUco)",
    "4. Kayıtlar": "4. Records",
    "Tahta PDF'i oluştur…": "Create board PDF…",
    "Canlı kareden hesapla": "Compute from live frame",
    "Görüntü dosyasından…": "From image file…",
    "Yalnız düzlemle kaydet ve etkinleştir": "Save and activate (plane only)",
    "Kareyi al (dondur)": "Grab frame (freeze)",
    "Kenara yapıştır (alt piksel)": "Snap to edge (sub-pixel)",
    "Noktaları temizle": "Clear points",
}

TR: dict[str, str] = {v: k for k, v in EN.items() if v != k}


def tr(text: str, lang: str) -> str:
    """Tam eşleşmeli çeviri (bulunamazsa metnin kendisi). ``&`` kısayol işareti korunarak aranır."""
    if not text:
        return text
    table = EN if lang == "en" else TR
    if text in table:
        return table[text]
    plain = text.replace("&", "")
    return table.get(plain, text)


PREFIXES_EN = (("Numune özeti: ", "Sample summary: "), ("Ölçüm ", "Measurement "), ("Not: ", "Note: "),
               ("Uyarı: ", "Warning: "), ("Rapor no: ", "Report no: "),
               ("Referans cihaz / sertifika: ", "Reference instrument / certificate: "), ("Ölçen: ", "Measured by: "), ("Sayfa ", "Page "),
               ("* Ölçülen çapın katalog aralığıyla tutarlılığı; olasılık değildir.",
                "* Consistency of the measured diameter with the catalog range; not a probability."))


def translate_phrases(text: str, lang: str) -> str:
    """PDF için: tam eşleşen etiketler ve bilinen ön ekler çevrilir. Değerler (numune kodu, analiz özeti)
    olduğu gibi kalır; böylece karışık/bozuk cümle oluşmaz."""
    if lang != "en" or not text:
        return text
    if text in EN:
        return EN[text]
    for tr_, en in PREFIXES_EN:
        if text.startswith(tr_):
            return en + text[len(tr_):]
    return text


def apply_language(root, lang: str) -> int:
    """Pencere ağacındaki sabit metinleri çevirir. Dönen: değiştirilen metin sayısı."""
    from PyQt5.QtWidgets import (QAbstractButton, QAction, QDockWidget, QGroupBox, QLabel, QLineEdit, QMenu,
                                 QTabWidget, QWidget)

    n = 0

    def _set(get, set_, *a):
        nonlocal n
        old = get(*a)
        new = tr(old, lang)
        if new != old:
            set_(*a, new)
            n += 1

    widgets = [root] + root.findChildren(QWidget)
    for w in widgets:
        if isinstance(w, (QLabel, QAbstractButton)):
            _set(w.text, w.setText)
        if isinstance(w, QGroupBox):
            _set(w.title, w.setTitle)
        if isinstance(w, QMenu):
            _set(w.title, w.setTitle)
        if isinstance(w, QDockWidget):
            _set(w.windowTitle, w.setWindowTitle)
        if isinstance(w, QLineEdit):
            _set(w.placeholderText, w.setPlaceholderText)
        if isinstance(w, QTabWidget):
            for i in range(w.count()):
                _set(w.tabText, w.setTabText, i)
        if w.toolTip():
            _set(w.toolTip, w.setToolTip)
    for a in root.findChildren(QAction):
        _set(a.text, a.setText)
        if a.toolTip():
            _set(a.toolTip, a.setToolTip)
        if a.statusTip():
            _set(a.statusTip, a.setStatusTip)
        m = a.menu()
        if m is not None:
            _set(m.title, m.setTitle)
    return n
