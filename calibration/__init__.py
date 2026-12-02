"""Kamera kalibrasyonu ve ölçek (v0.11, Aşama 5.1) — Qt bilmez.

* ``intrinsics`` : satranç tahtası / ChArUco ile iç parametreler (K) ve mercek bozulması; düzeltme.
* ``scale``      : çalışma düzleminde pim regresyonu ``D_mm = a·D_px + b`` ve belirsizlik yayılımı.
* ``budget``     : ölçüm belirsizlik bütçesi (GUM; A ve B tipi bileşenler, U = k·u_c).
* ``record``     : kalibrasyon kaydı (JSON), kamera ayarı eşleşmesi (CALIBRATION_MISMATCH).

Kalibrasyon yokken mm üretilmez kuralı değişmedi (``core.types.MeasuredValue``). Bu paket gerçek bir
kalibrasyonun YAZILIMIDIR; gerçek doğruluk ancak kullanıcının fiziksel tahtası, kalibre pimleri ve
referans ölçümleriyle elde edilir. Simülasyonla yapılan testler yazılımın doğruluğunu gösterir, kameranın değil.
"""
