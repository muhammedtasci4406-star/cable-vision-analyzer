"""Uygulamaya özel hata sınıfları.

Her hata, kullanıcıya gösterilecek Türkçe bir mesaj (``message_tr``) ve
günlük/teşhis için sabit bir kod (``code``) taşır.
"""

from __future__ import annotations


class CvaError(Exception):
    """Cable Vision Analyzer temel hata sınıfı."""

    code = "CVA_ERROR"

    def __init__(self, message_tr: str, *, detail: str | None = None) -> None:
        super().__init__(message_tr if detail is None else f"{message_tr} ({detail})")
        self.message_tr = message_tr
        self.detail = detail


class CameraError(CvaError):
    code = "CAMERA_ERROR"


class CameraNotFoundError(CameraError):
    code = "CAMERA_NOT_FOUND"


class CameraOpenError(CameraError):
    code = "CAMERA_OPEN_FAILED"


class CameraNotOpenError(CameraError):
    code = "CAMERA_NOT_OPEN"


class CameraDisconnectedError(CameraError):
    code = "CAMERA_DISCONNECTED"


class CameraPropertyError(CameraError):
    code = "CAMERA_PROPERTY"


class ImageSaveError(CvaError):
    code = "IMAGE_SAVE_FAILED"
