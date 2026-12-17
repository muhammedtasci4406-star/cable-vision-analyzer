# Üçüncü taraf bileşenler / Third-party notices

Cable Vision Analyzer, GNU AGPL-3.0 ile lisanslanmıştır (bkz. [LICENSE](LICENSE)). Aşağıdaki bileşenler
kendi lisanslarıyla kullanılır. Bu liste bilgilendirme amaçlıdır; bağlayıcı metin her bileşenin kendi
lisansıdır.

## Pakette gelen dosyalar / Bundled files

| Bileşen | Konum | Lisans | Not |
|---|---|---|---|
| DejaVu Sans yazı tipi | `reports/fonts/` | Bitstream Vera / DejaVu lisansı | Metin: `reports/fonts/DEJAVU_LICENSE.txt` |
| YOLO11 segmentasyon ve sargı sınıflandırıcı modelleri | `ai/builtin/yolo_*` | AGPL-3.0 (Ultralytics) | Ultralytics YOLO ile sentetik verilerle eğitildi |
| Yuvarlak nesne dedektörü ve doğrulayıcı | `ai/builtin/round_*`, `synthetic_features.npz` | AGPL-3.0 (bu proje) | Bu projede sentetik verilerle eğitildi |
| Kablo kataloğu tohum verisi | `catalog/data/kaynakli/` | Üretici föylerinden aktarılan teknik veriler | Her kayıtta kaynak belgesi ve sayfa numarası vardır |

## Çalışma zamanı bağımlılıkları / Runtime dependencies

| Paket | Lisans |
|---|---|
| PyQt5 (Riverbank Computing) | GPL-3.0 veya ticari lisans |
| Qt 5 | LGPL-3.0 / GPL |
| OpenCV (opencv-python-headless) | Apache-2.0 |
| NumPy | BSD-3-Clause |
| ReportLab | BSD |
| openpyxl | MIT |
| SQLAlchemy, Alembic, Mako | MIT |
| pyqtgraph | MIT |
| ONNX Runtime | MIT |

## İsteğe bağlı paketler / Optional

| Paket | Lisans | Kullanım |
|---|---|---|
| RapidOCR (rapidocr-onnxruntime) | Apache-2.0 | Kılıf baskısı okuma |
| PyTorch, torchvision, ONNX | BSD-3-Clause / Apache-2.0 | Model eğitimi |
| Ultralytics YOLO | AGPL-3.0 veya kurumsal lisans | Yalnızca YOLO eğitimi (`tools/train_yolo.py`) |

> **Ticari / kapalı kaynak dağıtım:** PyQt5 ve Ultralytics ile eğitilmiş modeller nedeniyle bu yazılımın
> kapalı kaynak olarak dağıtılması için Riverbank (PyQt5) ve Ultralytics'ten ticari lisans alınması gerekir.
