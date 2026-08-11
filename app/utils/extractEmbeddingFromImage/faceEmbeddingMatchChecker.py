"""
test_match.py
--------------
Quick standalone test: does image A match image B?
No database, no FastAPI needed - just the embedding + a distance check.
Good for sanity-testing the model/threshold before wiring up pgvector.

Usage:
    python test_match.py reference.jpg candidate.jpg

What it does:
    1. generate_face_embedding() on both images
    2. compare_embeddings() -> cosine distance / similarity
    3. prints match / no-match using the same thresholds as face_service.py
    

# --- example usage ------------------------------------------------------------
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python test_match.py <image1> <image2>")
        sys.exit(1)

    path1, path2 = sys.argv[1], sys.argv[2]

    try:
        print(f"Generating embedding for {path1} ...")
        result1 = generate_face_embedding(load_bytes(path1))

        print(f"Generating embedding for {path2} ...")
        result2 = generate_face_embedding(load_bytes(path2))
    except FaceServiceError as exc:
        print(f"Error: {type(exc).__name__}: {exc}")
        sys.exit(1)

    outcome = compare_embeddings(result1["embedding"], result2["embedding"])

    print("\n--- Result ---")
    print(f"Match:       {outcome['match']}")
    print(f"Confidence:  {outcome['confidence']}")
    print(f"Distance:    {outcome['distance']:.4f}  (0 = identical)")
    print(f"Similarity:  {outcome['similarity']:.4f}  (1 = identical)")

"""




import sys

import numpy as np

from .faceEmbeddingExtraction import (
    generate_face_embedding,
    MATCH_THRESHOLD,
    REVIEW_THRESHOLD,
    FaceServiceError,
)


def compare_embeddings(embedding1, embedding2) -> dict:
    """
    Compare two already-generated embeddings directly (no DB involved).
    Both embeddings must be L2-normalised (generate_face_embedding already
    returns them normalised), so cosine distance = 1 - dot product.
    """
    e1 = np.asarray(embedding1, dtype=np.float32)
    e2 = np.asarray(embedding2, dtype=np.float32)

    similarity = float(np.dot(e1, e2))       # 1.0 = identical, -1.0 = opposite
    distance = 1.0 - similarity              # 0.0 = identical

    if distance <= MATCH_THRESHOLD:
        confidence = "high"
        match = True
    elif distance <= REVIEW_THRESHOLD:
        confidence = "low"
        match = False
    else:
        confidence = "none"
        match = False

    return {
        "match": match,
        "distance": distance,
        "similarity": similarity,
        "confidence": confidence,
    }


def load_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()
