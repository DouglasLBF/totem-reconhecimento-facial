from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FaceEngine:
    def __init__(self, detector_path: Path, recognizer_path: Path):
        if not detector_path.exists():
            raise FileNotFoundError(f"Modelo detector não encontrado: {detector_path}")
        if not recognizer_path.exists():
            raise FileNotFoundError(f"Modelo recognizer não encontrado: {recognizer_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            score_threshold=0.85,
            nms_threshold=0.3,
            top_k=5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    def detect(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        faces = faces[faces[:, 14].argsort()[::-1]]
        return faces

    def embedding(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face_row)
        feature = self.recognizer.feature(aligned).flatten().astype(np.float32)
        norm = np.linalg.norm(feature)
        if norm == 0:
            return feature
        return feature / norm

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))
