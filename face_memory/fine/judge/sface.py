"""SFace embeddings aligned with renderer landmarks and optional YuNet diagnostics."""

from pathlib import Path

import cv2
import numpy as np


def _read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    return image


class Matcher:
    """Reuse a matcher for sequential images. Each worker needs its own instance."""

    def __init__(self, root: Path):
        self._assets = Path(root) / "assets"
        self._recognizer = cv2.FaceRecognizerSF.create(str(self._assets / "sface.onnx"), "")
        self._detector = None

    def embed(self, path, points) -> np.ndarray:
        """Return a 128-D unit vector given five (x, y) landmarks in pixels.

        List the eyes from image left to right, then the nose tip, then the
        mouth corners from image left to right. Detection is independent.
        """
        landmarks = np.asarray(points, dtype=np.float32)
        if landmarks.shape != (5, 2) or not np.isfinite(landmarks).all():
            raise ValueError("Expected five finite (x, y) pixel coordinates")
        if np.array_equal(landmarks[0], landmarks[1]):
            raise ValueError("Eye coordinates must be distinct")

        image = _read_image(path)
        height, width = image.shape[:2]
        # alignCrop reads the landmarks from columns 4–13 of a YuNet row.
        row = np.empty((1, 15), dtype=np.float32)
        row[0, :4] = (0, 0, width, height)
        row[0, 4:14] = landmarks.ravel()
        row[0, 14] = 1.0
        aligned = self._recognizer.alignCrop(image, row)
        vector = self._recognizer.feature(aligned).reshape(128)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Invalid SFace embedding for {path}")
        return vector / norm

    def detect(self, path) -> float:
        """Return the highest YuNet detection confidence at or above 0.5, else 0."""
        image = _read_image(path)
        size = (image.shape[1], image.shape[0])
        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(
                str(self._assets / "yunet.onnx"), "", size, score_threshold=0.5
            )
        else:
            self._detector.setInputSize(size)
        _, faces = self._detector.detect(image)
        return float(faces[:, 14].max()) if faces is not None and len(faces) else 0.0
