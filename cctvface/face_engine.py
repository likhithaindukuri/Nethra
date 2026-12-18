"""Face detection (YuNet) and face embeddings (SFace) via OpenCV's DNN module.

Only needs `opencv-python` (>= 4.8) and two small ONNX files - no dlib, no GPU.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .model_files import missing_models

EMBEDDING_DIM = 128


@dataclass
class DetectedFace:
    box: tuple[int, int, int, int]  # x, y, w, h in image pixels
    score: float
    raw: np.ndarray  # 15 floats: box(4), 5 landmarks(10), score - used for alignment

    @property
    def size(self) -> int:
        return min(self.box[2], self.box[3])

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


class FaceEngine:
    def __init__(self, score_threshold: float | None = None, max_detect_side: int = 1280):
        missing = missing_models()
        if missing:
            names = ", ".join(p.name for p in missing)
            raise FileNotFoundError(
                f"Model files missing: {names}. Run:  python manage.py download-models"
            )
        thr = config.DETECTION_SCORE_THRESHOLD if score_threshold is None else score_threshold
        self._detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL), "", (320, 320), thr, 0.3, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL), "")
        self._lock = threading.Lock()  # the OpenCV objects are not thread-safe
        self.max_detect_side = max_detect_side

    # -- detection --------------------------------------------------------------
    def detect(self, image: np.ndarray) -> list[DetectedFace]:
        """Return faces sorted largest first. `image` must be BGR."""
        if image is None or image.size == 0:
            return []
        h, w = image.shape[:2]
        scale, work = 1.0, image
        if max(h, w) > self.max_detect_side:
            scale = self.max_detect_side / max(h, w)
            work = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        wh, ww = work.shape[:2]
        with self._lock:
            self._detector.setInputSize((ww, wh))
            _, faces = self._detector.detect(work)
        if faces is None:
            return []
        out: list[DetectedFace] = []
        for row in faces:
            row = np.asarray(row, dtype=np.float32).copy()
            if scale != 1.0:
                row[:14] /= scale
            x, y, bw, bh = row[:4]
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            out.append(DetectedFace((x0, y0, x1 - x0, y1 - y0), float(row[14]), row))
        out.sort(key=lambda f: f.area, reverse=True)
        return out

    # -- recognition ------------------------------------------------------------
    def align(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        """112x112 face crop aligned on the eye/nose/mouth landmarks."""
        with self._lock:
            return self._recognizer.alignCrop(image, face.raw)

    def embed_aligned(self, aligned: np.ndarray) -> np.ndarray:
        with self._lock:
            feat = self._recognizer.feature(aligned)
        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        return self.embed_aligned(self.align(image, face))

    @staticmethod
    def sharpness(aligned: np.ndarray) -> float:
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
