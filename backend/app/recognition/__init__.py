"""Registry for recognition backends.

Defaults to the 8-model Multimodal Council V2.1 (LLM-Guided Fusion 12x8: 3x 1D + 5x 2D,
81.07% Real T2 mAP / 91.14% T1 mAP), gracefully degrading to any available subset
(e.g. 5x 2D), single MIT AST, or NullRecognizer if weights are absent.
"""

from __future__ import annotations

import logging

from ..config import COUNCIL_WEIGHTS_DIR, RECOGNIZER_KIND, WEIGHTS_DIR
from .base import Recognizer
from .null import NullRecognizer

logger = logging.getLogger(__name__)
_INSTANCE: Recognizer | None = None


def reset_recognizer() -> None:
    """Clear cached recognizer instance (useful for tests)."""
    global _INSTANCE
    _INSTANCE = None


def get_recognizer() -> Recognizer:
    global _INSTANCE
    if _INSTANCE is None:
        if RECOGNIZER_KIND in ("null", "none"):
            _INSTANCE = NullRecognizer()
        elif RECOGNIZER_KIND in ("", "council", "council_v21", "fusion", "fusion_v21"):
            try:
                from .council_v21 import CouncilV21Recognizer

                _INSTANCE = CouncilV21Recognizer(COUNCIL_WEIGHTS_DIR)
            except Exception as exc:
                logger.warning("Could not load CouncilV21Recognizer (%s); trying ASTRecognizer.", exc)
                try:
                    from .ast_model import ASTRecognizer

                    _INSTANCE = ASTRecognizer(WEIGHTS_DIR)
                except Exception as exc2:
                    logger.warning("Could not load ASTRecognizer (%s); falling back to NullRecognizer.", exc2)
                    _INSTANCE = NullRecognizer()
        elif RECOGNIZER_KIND in ("ast", "m04_mit_ast"):
            try:
                from .ast_model import ASTRecognizer

                _INSTANCE = ASTRecognizer(WEIGHTS_DIR)
            except Exception as exc:
                logger.warning("Could not load ASTRecognizer (%s); falling back to NullRecognizer.", exc)
                _INSTANCE = NullRecognizer()
        else:
            _INSTANCE = NullRecognizer()
    return _INSTANCE
