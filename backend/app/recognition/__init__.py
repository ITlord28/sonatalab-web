"""Registry for recognition backends. Defaults to M04_mit_ast (90.62% Test mAP)."""

from __future__ import annotations

import logging

from ..config import RECOGNIZER_KIND, WEIGHTS_DIR
from .base import Recognizer
from .null import NullRecognizer

logger = logging.getLogger(__name__)
_INSTANCE: Recognizer | None = None


def get_recognizer() -> Recognizer:
    global _INSTANCE
    if _INSTANCE is None:
        if RECOGNIZER_KIND in ("null", "none"):
            _INSTANCE = NullRecognizer()
        elif RECOGNIZER_KIND in ("", "ast", "m04_mit_ast"):
            try:
                from .ast_model import ASTRecognizer

                _INSTANCE = ASTRecognizer(WEIGHTS_DIR)
            except Exception as exc:
                logger.warning("Could not load ASTRecognizer (%s); falling back to NullRecognizer.", exc)
                _INSTANCE = NullRecognizer()
        else:
            _INSTANCE = NullRecognizer()
    return _INSTANCE
