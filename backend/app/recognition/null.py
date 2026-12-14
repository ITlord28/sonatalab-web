"""Default no-op recognizer used while the team finalizes which ML model to plug in."""

from __future__ import annotations

import numpy as np

from ..schemas import RecognitionResult


class NullRecognizer:
    name = "none"

    def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
        return RecognitionResult(
            status="not_configured",
            model_name=None,
            windows=[],
            summary=[],
            message_vi=(
                "Chưa gắn lõi mô hình nhận diện. Nhóm có thể tích hợp mô hình đã chọn "
                "(XGBoost, CRNN, CNN14, Fusion...) qua giao diện Recognizer."
            ),
            message_en=(
                "No recognition model is attached yet. The team can plug in any chosen model "
                "(XGBoost, CRNN, CNN14, Fusion...) via the Recognizer interface."
            ),
        )
