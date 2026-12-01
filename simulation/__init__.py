"""Sanal kamera ve sanal kablo ile uçtan uca SİMÜLASYON (v0.10).

Bu paket gerçek ölçüm üretmez. Fiziksel ölçüleri (mm) bilinen sanal bir kabloyu, iğne
deliği (pinhole) modeline göre hesaplanmış sanal bir kameranın önüne koyar, kameranın
bulanıklık / gürültü / JPEG / kenar kararması / mercek bozulması etkilerini uygular ve
uygulamanın GERÇEK analiz hattını (çap, sargı, kesit, YOLO) bu kare üzerinde çalıştırır.
Sonuç, bilinen gerçek değerle karşılaştırılır.

Bu karşılaştırmanın verdiği hata, **yazılımın kendi sentetik dünyasındaki** hatasıdır;
gerçek kamera ölçüm doğruluğu değildir. Rapor ve arayüz bunu her yerde "SİMÜLASYON" diye
etiketler.
"""
