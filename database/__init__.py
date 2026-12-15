"""CVA 1.0 Faz 6: veritabanı katmanı (SQLAlchemy 2 + Alembic).

* ``models``     — çalışma alanı tablolarının SQLAlchemy eşlemesi (``workspace.project_db`` ile aynı şema).
* ``migrate``    — Alembic şema sürümleri; eski (v0.17–v0.22) veritabanı **yedeklenip** başlangıç sürümüne
                   bağlanır, veri taşınmaz/silinmez.
* ``repository`` — geçmiş sorguları (filtreli), Excel raporu ve grafikler için.
* ``worker``     — veritabanı işlerini arayüz iş parçacığı dışında çalıştıran ``DatabaseWorker`` (Qt).

Mevcut ``workspace.project_db.ProjectDB`` yazma yolu olarak kalır (çalışan kod korunur); dosya veritabanı
açılırken önce ``migrate.upgrade`` çalışır.
"""
