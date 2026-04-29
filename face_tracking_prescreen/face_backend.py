from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]
    score: float
    landmarks: np.ndarray | None = None


def bbox_iou(lhs, rhs) -> float:
    left = max(float(lhs[0]), float(rhs[0]))
    top = max(float(lhs[1]), float(rhs[1]))
    right = min(float(lhs[2]), float(rhs[2]))
    bottom = min(float(lhs[3]), float(rhs[3]))

    inter_width = max(0.0, right - left)
    inter_height = max(0.0, bottom - top)
    intersection = inter_width * inter_height
    if intersection <= 0.0:
        return 0.0

    lhs_area = max(0.0, float(lhs[2]) - float(lhs[0])) * max(0.0, float(lhs[3]) - float(lhs[1]))
    rhs_area = max(0.0, float(rhs[2]) - float(rhs[0])) * max(0.0, float(rhs[3]) - float(rhs[1]))
    union = lhs_area + rhs_area - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


class InsightFaceBackend:
    def __init__(
        self,
        provider: str = "buffalo_l",
        ctx_id: int = 0,
        *,
        app=None,
        det_thresh: float = 0.0,
    ):
        self._app = app
        self._det_thresh = float(det_thresh)

        if self._app is None:
            try:
                from insightface.app import FaceAnalysis
            except ImportError as exc:
                raise ImportError("insightface is required when app is not provided") from exc

            self._app = FaceAnalysis(name=provider)
            self._app.prepare(ctx_id=int(ctx_id))

    def detect(self, frame) -> list[FaceDetection]:
        results = self._app.get(frame)
        detections = []
        for item in results:
            bbox = getattr(item, "bbox", None)
            score = float(getattr(item, "det_score", 0.0))
            landmarks = getattr(item, "kps", None)
            if bbox is None or score < self._det_thresh:
                continue
            detections.append(
                FaceDetection(
                    bbox=tuple(float(value) for value in bbox[:4]),
                    score=score,
                    landmarks=None if landmarks is None else np.asarray(landmarks, dtype=np.float32).copy(),
                )
            )
        return detections

    def detect_faces(self, frame) -> list[FaceDetection]:
        return self.detect(frame)
