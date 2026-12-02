"""Veri seti altyapısı (v0.11, Aşama 4): klasör yapısı, görüntü manifesti, kalite kontrolü,
grup bazlı bölme, CVAT/COCO → YOLO dönüştürme, görev bazlı augmentation.

Kod bu pakettedir; veri ``dataset/`` klasöründedir (git'e girmez). Qt bilmez.
Kural: gerçek, sentetik ve harici veri ``kaynak`` alanıyla ayrılır; harici veri hiçbir zaman
otomatik olarak eğitim verisine karıştırılmaz.
"""
