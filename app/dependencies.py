import cv2
import easyocr
import numpy as np
import re


reader = easyocr.Reader(
    ["en"],
    gpu=False
)


def extract_registration_number(
    image_bytes: bytes
):

    # Convert image bytes into NumPy array
    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    # Decode image
    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            "Could not decode image"
        )

    # Read text from image
    results = reader.readtext(image)

    # Registration number pattern
    pattern = r"\b[A-Z]{2}\d{13}\b"

    detected_text = []

    for bbox, text, score in results:

        # Convert OCR text to uppercase
        cleaned_text = text.upper()

        # Remove spaces and special characters
        cleaned_text = re.sub(
            r"[^A-Z0-9]",
            "",
            cleaned_text
        )

        # Check registration number pattern
        match = re.search(
            pattern,
            cleaned_text
        )

        if match and score > 0.25:

            detected_text.append(
                {
                    "registration_number":
                        match.group(),

                    "confidence":
                        float(score),

                    "bbox": bbox
                }
            )

    return detected_text