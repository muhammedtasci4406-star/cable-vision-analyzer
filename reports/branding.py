"""v0.17 Kurumsal PDF şablonu: firma adı/adresi, logo, rapor numarası, QR kod, kalibrasyon sertifikası ve
imza alanları. Ayarlar ``results/rapor_sablonu.json`` dosyasında tutulur; ayarlanmamışsa raporlar eskisi gibidir.

Rapor numarası: ``<önek>-YYYYAAGG-NNN`` (gün içinde artan sayaç, aynı dosyada saklanır).
QR kod: rapor numarası + yazılım sürümü + içerik özeti (SHA-256'nın ilk 12 hanesi); basılı raporun
hangi kayıtlardan üretildiğini doğrulamak için.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from reportlab.graphics.barcode import qr
from reportlab.graphics.shapes import Drawing
from reportlab.lib.units import cm
from reportlab.platypus import Image, Spacer, Table, TableStyle

from reports.pdf_report import Paragraph   # v0.17: dil katmanından geçer

from config import SOFTWARE_NAME, SOFTWARE_VERSION


@dataclass
class Branding:
    company: str = ""
    address: str = ""
    logo_path: str = ""
    report_prefix: str = "CVA"
    prepared_title: str = "Hazırlayan"
    approver_name: str = ""
    approver_title: str = "Onaylayan"
    calibration_certificate: str = ""        # ör. "Mikrometre sert. no 2026-123, geçerlilik 12.2027"
    show_qr: bool = True
    show_signatures: bool = True
    counter_date: str = ""
    counter: int = 0

    @property
    def configured(self) -> bool:
        return bool(self.company or self.logo_path)

    @classmethod
    def load(cls, path: str | Path) -> "Branding":
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in names})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    def next_report_no(self, path: str | Path | None = None, today: _dt.date | None = None) -> str:
        d = (today or _dt.date.today()).strftime("%Y%m%d")
        if self.counter_date != d:
            self.counter_date, self.counter = d, 0
        self.counter += 1
        if path is not None:
            self.save(path)
        return f"{self.report_prefix or 'CVA'}-{d}-{self.counter:03d}"


def content_digest(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
                          .encode("utf-8")).hexdigest()[:12]


def _qr(text: str, size: float = 2.4 * cm) -> Drawing:
    w = qr.QrCodeWidget(text)
    b = w.getBounds()
    bw, bh = b[2] - b[0], b[3] - b[1]
    d = Drawing(size, size, transform=[size / bw, 0, 0, size / bh, 0, 0])
    d.add(w)
    return d


def header_flowables(b: Branding, st: dict, report_no: str, digest: str) -> list:
    """Raporun en üstüne konacak başlık tablosu (logo | firma + rapor no | QR)."""
    from reports.pdf_report import _esc
    logo = ""
    if b.logo_path and Path(b.logo_path).is_file():
        try:
            img = Image(b.logo_path)
            r = min(3.2 * cm / img.imageWidth, 2.0 * cm / img.imageHeight)
            img.drawWidth, img.drawHeight = img.imageWidth * r, img.imageHeight * r
            logo = img
        except Exception:  # noqa: BLE001 – bozuk logo raporu engellememeli
            logo = ""
    text = [Paragraph(f"<b>{_esc(b.company)}</b>", st["base"]) if b.company else Spacer(1, 1)]
    if b.address:
        text.append(Paragraph(_esc(b.address), st["small"]))
    text.append(Paragraph(f"Rapor no: <b>{_esc(report_no)}</b>", st["base"]))
    if b.calibration_certificate:
        text.append(Paragraph("Referans cihaz / sertifika: " + _esc(b.calibration_certificate), st["small"]))
    qr_cell = _qr(f"{report_no}|{SOFTWARE_NAME} {SOFTWARE_VERSION}|{digest}") if b.show_qr else ""
    t = Table([[logo, text, qr_cell]], colWidths=[3.6 * cm, 10.4 * cm, 3 * cm], hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LINEBELOW", (0, 0), (-1, 0), 0.6,
                                                                       "#1f3a5f")]))
    return [t, Spacer(1, 8)]


def signature_flowables(b: Branding, st: dict, prepared_by: str = "") -> list:
    if not b.show_signatures:
        return []
    rows = [[Paragraph(f"<b>{b.prepared_title or 'Hazırlayan'}</b>", st["base"]),
             Paragraph(f"<b>{b.approver_title or 'Onaylayan'}</b>", st["base"])],
            [Paragraph(prepared_by or "—", st["base"]), Paragraph(b.approver_name or "—", st["base"])],
            [Paragraph("İmza / tarih:", st["small"]), Paragraph("İmza / tarih:", st["small"])],
            ["", ""]]
    t = Table(rows, colWidths=[8.5 * cm, 8.5 * cm], rowHeights=[None, None, None, 1.4 * cm], hAlign="LEFT")
    t.setStyle(TableStyle([("BOX", (0, 0), (0, -1), 0.4, "#999999"), ("BOX", (1, 0), (1, -1), 0.4, "#999999"),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [Spacer(1, 14), t]
