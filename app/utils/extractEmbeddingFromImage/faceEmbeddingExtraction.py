"""
embedding_generator.py
-----------------------
Standalone function: take an image (bytes), return its face embedding.

Model: InsightFace 'buffalo_l' (RetinaFace detector + ArcFace-R100 recognizer).
Install: pip install insightface onnxruntime opencv-python-headless numpy
"""


# --- example usage ------------------------------------------------------------
"""
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python embedding_generator.py <image_path>")
        sys.exit(1)

    with open(sys.argv[1], "rb") as f:
        image_bytes = f.read()

    try:
        result = generate_face_embedding(image_bytes)
        print(f"Face count: {result['face_count']}")    // Number of face's in the image
        print(f"Det score:  {result['det_score']:.4f}") // Confidence on face input
        print(f"Bbox:       {result['bbox']}")          // where the face is located in the image
        print(f"Embedding:  length={len(result['embedding'])}, first 5 values={result['embedding'][:5]}")   // image in embedding
    except Exception as e:
        print(f"Error: {type(e).__name__}: {e}")
"""


import threading

import cv2
import numpy as np

MODEL_NAME = "buffalo_l"
DET_SIZE = (640, 640)

# --- exceptions -------------------------------------------------------------

class FaceServiceError(Exception):
    """Base exception for face service."""


class InvalidImageError(FaceServiceError):
    """Bytes are not a decodable image."""


class NoFaceDetectedError(FaceServiceError):
    """No face found in the image."""


class MultipleFacesDetectedError(FaceServiceError):
    """More than one face found where exactly one was expected."""
    def __init__(self, count: int):
        self.count = count
        super().__init__(f"{count} faces detected, expected exactly 1")


class ModelError(FaceServiceError):
    """Detector/recognizer failed to run."""


# --- constants --------------------------------------------------------------

MATCH_THRESHOLD = 0.4
REVIEW_THRESHOLD = 0.5


# --- model singleton (load once, reuse across calls) ------------------------

_model_lock = threading.Lock()
_face_app = None


def _get_face_app():
    global _face_app
    if _face_app is not None:
        return _face_app
    with _model_lock:
        if _face_app is None:
            try:
                from insightface.app import FaceAnalysis
                app = FaceAnalysis(name=MODEL_NAME)
                app.prepare(ctx_id=0, det_size=DET_SIZE)  # ctx_id=0 -> GPU if available, else CPU
                _face_app = app
            except Exception as exc:
                raise ModelError(f"Failed to load face model: {exc}") from exc
    return _face_app


# --- main function ------------------------------------------------------------

def generate_face_embedding(image_bytes: bytes, allow_multiple_faces: bool = False) -> dict:
    """
    Take an image as bytes, return its face embedding.

    Args:
        image_bytes: raw image bytes (jpg/png/etc.)
        allow_multiple_faces: if True, don't error on multiple faces -
            just use the largest one. Default False (strict: exactly 1 face).

    Returns:
        {
            "embedding": list[float],   # 512-d, L2-normalised
            "bbox": [x1, y1, x2, y2],
            "det_score": float,         # detector confidence 0..1
            "face_count": int,
        }

    Raises:
        InvalidImageError       - bytes couldn't be decoded as an image
        NoFaceDetectedError     - no face found
        MultipleFacesDetectedError - more than 1 face (when allow_multiple_faces=False)
        ModelError               - detector/recognizer failed to run
    """
    # 1. decode bytes -> image (in memory, nothing written to disk)
    if not image_bytes:
        raise InvalidImageError("Empty image payload")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImageError("Could not decode bytes as an image (bad/corrupt file)")

    # 2. detect face(s)
    app = _get_face_app()
    try:
        faces = app.get(img)
    except Exception as exc:
        raise ModelError(f"Face detection/embedding failed: {exc}") from exc

    if len(faces) == 0:
        raise NoFaceDetectedError("No face detected in the image")
    if len(faces) > 1 and not allow_multiple_faces:
        raise MultipleFacesDetectedError(len(faces))

    # pick the largest face if multiple are allowed
    if allow_multiple_faces and len(faces) > 1:
        def area(f):
            x1, y1, x2, y2 = f.bbox
            return (x2 - x1) * (y2 - y1)
        face = max(faces, key=area)
    else:
        face = faces[0]

    # 3. get embedding
    embedding = face.normed_embedding
    if embedding is None:
        raise ModelError("Model returned no embedding for the detected face")

    # 4. return
    return {
        "embedding": embedding.astype(np.float32).tolist(),
        "bbox": [float(v) for v in face.bbox],
        "det_score": float(face.det_score),
        "face_count": len(faces),
    }


