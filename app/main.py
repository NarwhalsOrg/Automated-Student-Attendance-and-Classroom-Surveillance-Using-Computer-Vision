from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from app.dependencies import (
    extract_registration_number
)


app = FastAPI()


@app.post("/extract-registration-number")
async def extract_registration_number_api(
    file: UploadFile = File(...)
):

    # Check file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg"
    ]:

        raise HTTPException(
            status_code=400,
            detail="Only image files are allowed"
        )

    # Read uploaded image
    image_bytes = await file.read()

    # Extract registration number
    result = extract_registration_number(
        image_bytes
    )

    if not result:

        return {
            "success": False,
            "registration_number": None,
            "message":
                "Registration number not found"
        }

    return {
        "success": True,
        "registration_number":
            result[0]["registration_number"],

        "confidence":
            result[0]["confidence"]
    }