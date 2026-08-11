import json
from typing import List
from fastapi import APIRouter, File, HTTPException, UploadFile, Form

from app.utils.extractRegistrationNumberUtils.dependencies import extract_registration_number
from app.utils.extractEmbeddingFromImage.faceEmbeddingExtraction import (
    generate_face_embedding, 
    FaceServiceError,
    NoFaceDetectedError,
    MultipleFacesDetectedError
)
from app.utils.extractEmbeddingFromImage.faceEmbeddingMatchChecker import compare_embeddings

router = APIRouter(
    prefix="/registration",
    tags=["Registration"],
)

@router.post("/extract-registration-number")
async def extract_registration_number_api(file: UploadFile = File(...)):
    # Check file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    # Read uploaded image
    image_bytes = await file.read()

    # Extract registration number
    try:
        result = extract_registration_number(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

    if not result:
        return {
            "success": False,
            "registration_number": None,
            "message": "Registration number not found",
        }

    return {
        "success": True,
        "registration_number": result[0]["registration_number"],
        "confidence": result[0]["confidence"],
    }

@router.post("/extract-face-embedding")
async def extract_face_embedding_api(file: UploadFile = File(...)):
    # Check file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    # Read uploaded image
    image_bytes = await file.read()

    try:
        # Extract face embedding
        result = generate_face_embedding(image_bytes)
        
        if result["det_score"] <= 0.7:
            return {
                "success": False,
                "message": "Face in given image is not clear",
            }

        return {
            "success": True,
            "image clarity score": result["det_score"],
            "image embedding": result["embedding"],
            "image face count": result["face_count"]
        }
    except NoFaceDetectedError:
        return {
            "success": False,
            "message": "No face detected in the image",
        }
    except MultipleFacesDetectedError as e:
        return {
            "success": False,
            "message": f"More than one face detected ({e.count} faces)",
        }
    except FaceServiceError as e:
        return {
            "success": False,
            "message": f"Face service error: {str(e)}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@router.post("/compare-face-embedding")
async def compare_face_api(
    file: UploadFile = File(...), 
    embedding: str = Form(...)
):
    # Check file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only image files are allowed")

    try:
        target_embedding = json.loads(embedding)
        if not isinstance(target_embedding, list):
            raise ValueError("Embedding must be a list of numbers")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid embedding format: {str(e)}")

    # Read uploaded image
    image_bytes = await file.read()
    
    try:
        result = generate_face_embedding(image_bytes)
        is_match = compare_embeddings(result["embedding"], target_embedding)
        
        if not is_match["match"]:
            return {
                "success": False,
                "message": "User doesn't match",
                "distance": is_match["distance"],
                "similarity": is_match["similarity"]
            }
        
        return {
            "success": True,
            "message": "User matched",
            "distance": is_match["distance"],
            "similarity": is_match["similarity"]
        }
    except FaceServiceError as e:
        return {
            "success": False,
            "message": f"Face service error: {str(e)}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")