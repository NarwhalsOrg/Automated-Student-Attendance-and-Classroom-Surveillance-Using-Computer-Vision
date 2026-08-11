"""
faceService.py
----------------
Two reusable, framework-agnostic functions:

    generate_face_embedding(image_bytes: bytes) -> dict
    check_face_match(image_bytes: bytes, person_id: int | None = None) -> dict

Both work purely in memory (no file writes) and both are safe to call
per-frame from a live/webcam stream as well as from a single upload.

Model: InsightFace 'buffalo_l' (RetinaFace detector + ArcFace-R100 recognizer,
512-d embeddings, L2-normalised). Swap MODEL_NAME for a lighter model
(e.g. 'buffalo_s') if you need more speed on CPU / for live video.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

import db

logger = logging.getLogger("face_service")

MODEL_NAME = "buffalo_l"
DET_SIZE = (640, 640)          # detector input size; shrink for faster live-video inference
MATCH_THRESHOLD = 0.35         # cosine distance <= this => same person (tune on your data)
REVIEW_THRESHOLD = 0.45        # distance between MATCH and REVIEW => "possible match, low confidence"


# ---------------------------------------------------------------------------
# Exceptions - callers (e.g. the FastAPI layer) can catch these and map to
# clean HTTP responses instead of leaking 500s.
# ---------------------------------------------------------------------------

class FaceServiceError(Exception):
    """Base class for all expected face-service errors."""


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


# ---------------------------------------------------------------------------
# Model loading - lazy singleton, thread-safe. Loading buffalo_l takes a
# couple of seconds, so we do it once per process, not per-request.
# ---------------------------------------------------------------------------

_model_lock = threading.Lock()
_face_app = None


def _get_face_app():
    global _face_app
    if _face_app is not None:
        return _face_app

    with _model_lock:
        if _face_app is None:  # re-check inside the lock
            try:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name=MODEL_NAME)
                # ctx_id=0 -> first GPU if onnxruntime-gpu is installed, else CPU
                app.prepare(ctx_id=0, det_size=DET_SIZE)
                _face_app = app
                logger.info("InsightFace model '%s' loaded", MODEL_NAME)
            except Exception as exc:  # model download / init failure
                raise ModelError(f"Failed to load face model: {exc}") from exc

    return _face_app


def warm_up():
    """Optionally call on FastAPI startup so the first real request isn't slow."""
    _get_face_app()


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise InvalidImageError("Empty image payload")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # returns BGR, as insightface expects
    if img is None:
        raise InvalidImageError("Could not decode bytes as an image (bad/corrupt file)")
    return img


def _detect_faces(img: np.ndarray):
    app = _get_face_app()
    try:
        faces = app.get(img)
    except Exception as exc:
        raise ModelError(f"Face detection/embedding failed: {exc}") from exc
    return faces


def _require_single_face(faces, allow_multiple: bool = False):
    if len(faces) == 0:
        raise NoFaceDetectedError("No face detected in the image")
    if len(faces) > 1 and not allow_multiple:
        raise MultipleFacesDetectedError(len(faces))
    return faces


def _best_face(faces):
    """When multiple faces are allowed, pick the largest (most likely the
    intentional subject, e.g. closest to camera in a live feed)."""
    def area(f):
        x1, y1, x2, y2 = f.bbox
        return (x2 - x1) * (y2 - y1)

    return max(faces, key=area)


def detect_all_faces(image_bytes: bytes) -> list[dict]:
    """
    Detect every face in a frame and return an embedding for each one.
    Unlike generate_face_embedding(), this never raises on zero or multiple
    faces - it's meant for live-tracking frames where 0-N people may be in
    view at any given moment; the caller (tracker) decides what to do with
    however many faces show up.

    Returns:
        [
            {"embedding": np.ndarray(512,), "bbox": [x1,y1,x2,y2], "det_score": float},
            ...
        ]
        (empty list if no face found)

    Raises:
        InvalidImageError, ModelError
    """
    img = _decode_image(image_bytes)
    faces = _detect_faces(img)
    return [
        {
            "embedding": np.asarray(f.normed_embedding, dtype=np.float32),
            "bbox": [float(v) for v in f.bbox],
            "det_score": float(f.det_score),
        }
        for f in faces
        if f.normed_embedding is not None
    ]


# ---------------------------------------------------------------------------
# 1) generate_face_embedding
# ---------------------------------------------------------------------------

def generate_face_embedding(
    image_bytes: bytes,
    allow_multiple_faces: bool = False,
) -> dict:
    """
    Detect a face in `image_bytes` and return its embedding.

    Args:
        image_bytes: raw image bytes (jpg/png/webp/etc.), e.g. straight from
            an UploadFile.read() or a single webcam frame encoded to bytes.
        allow_multiple_faces: if True, don't raise on multiple faces - just
            use the largest/most prominent one (handy for live video where a
            bystander might be in frame). Default False for enrolment flows,
            where you want to force exactly one face.

    Returns dict:
        {
            "embedding": list[float]  # 512-d, L2-normalised
            "bbox": [x1, y1, x2, y2],
            "det_score": float,       # detector confidence 0..1
            "face_count": int,        # total faces found in the image
        }

    Raises:
        InvalidImageError, NoFaceDetectedError, MultipleFacesDetectedError, ModelError
    """
    img = _decode_image(image_bytes)
    faces = _detect_faces(img)
    faces = _require_single_face(faces, allow_multiple=allow_multiple_faces)

    face = _best_face(faces) if allow_multiple_faces else faces[0]

    embedding = face.normed_embedding  # already L2-normalised float32 np.array(512,)
    if embedding is None:
        raise ModelError("Model returned no embedding for the detected face")

    return {
        "embedding": embedding.astype(np.float32).tolist(),
        "bbox": [float(v) for v in face.bbox],
        "det_score": float(face.det_score),
        "face_count": len(faces),
    }


# ---------------------------------------------------------------------------
# 2) check_face_match
# ---------------------------------------------------------------------------

def _confidence_label(distance: float) -> str:
    if distance <= MATCH_THRESHOLD:
        return "high"
    if distance <= REVIEW_THRESHOLD:
        return "low"
    return "none"


async def check_face_match(
    image_bytes: bytes,
    person_id: int | None = None,
    top_k: int = 1,
) -> dict:
    """
    Detect + embed a face, then compare it against embeddings stored in
    PostgreSQL/pgvector.

    Args:
        image_bytes: raw image bytes, or a single frame from a live stream.
        person_id: if given -> 1:1 verification, only compares against that
            person's stored embeddings ("is this frame really person X?").
            If None -> 1:N identification, searches the whole table for the
            closest match ("who is this?").
        top_k: how many nearest neighbours to consider (only the closest one
            drives the returned decision; extras are in `candidates`).

    Returns dict:
        {
            "match_found": bool,
            "person_id": int | None,
            "distance": float | None,       # cosine distance, 0 = identical
            "similarity": float | None,     # 1 - distance, 1 = identical
            "confidence": "high" | "low" | "none",
            "face_count": int,               # faces detected in the input image
            "candidates": [ {person_id, distance, similarity}, ... ],
        }

    Raises:
        InvalidImageError, NoFaceDetectedError, MultipleFacesDetectedError, ModelError
    """
    # For live/candid frames it's usually better not to hard-fail on a
    # bystander face - we just match against the most prominent one.
    embed_result = generate_face_embedding(image_bytes, allow_multiple_faces=True)
    embedding = np.array(embed_result["embedding"], dtype=np.float32)

    rows = await db.find_nearest(embedding, person_id=person_id, top_k=top_k)

    candidates = [
        {
            "person_id": r["person_id"],
            "distance": float(r["distance"]),
            "similarity": float(1 - r["distance"]),
        }
        for r in rows
    ]

    if not candidates:
        return {
            "match_found": False,
            "person_id": None,
            "distance": None,
            "similarity": None,
            "confidence": "none",
            "face_count": embed_result["face_count"],
            "candidates": [],
        }

    best = candidates[0]
    confidence = _confidence_label(best["distance"])
    match_found = confidence == "high"

    return {
        "match_found": match_found,
        "person_id": best["person_id"] if match_found else None,
        "distance": best["distance"],
        "similarity": best["similarity"],
        "confidence": confidence,
        "face_count": embed_result["face_count"],
        "candidates": candidates,
    }