"""Registry for recognition backends. Register new team models here."""

from __future__ import annotations

from ..config import RECOGNIZER_KIND
from .base import Recognizer
from .null import NullRecognizer

_INSTANCE: Recognizer | None = None


def get_recognizer() -> Recognizer:
    global _INSTANCE
    if _INSTANCE is None:
        if RECOGNIZER_KIND in ("", "null", "none"):
            _INSTANCE = NullRecognizer()
        else:
            _INSTANCE = NullRecognizer()
    return _INSTANCE
