"""Ortak eğitim çerçevesi (v0.11, Aşama 4.6) — çerçeveden (torch/ultralytics) bağımsız parçalar:

* ``config``   : eğitim konfigürasyonu (JSON), model klasörüne kopyalanır.
* ``metrics``  : karışıklık matrisi, precision/recall/F1, accuracy, IoU, Dice, MAE, RMSE.
* ``history``  : epoch geçmişi, erken durdurma, en iyi checkpoint takibi, kayıp grafiği.
* ``registry`` : sürümlü model kaydı ``models/<görev>/<sürüm>/`` ve durum (EGITILMEDI/ADAY/DOGRULANDI).

Eğitim (torch) ve çıkarım (onnxruntime) kodu ayrıdır: bu paket çıkarım sırasında içe aktarılmaz.
"""
