"""Model-agnostic protocol for plugging in any instrument recognition model later."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..schemas import RecognitionResult


class Recognizer(Protocol):
    name: str

    def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
        ...
