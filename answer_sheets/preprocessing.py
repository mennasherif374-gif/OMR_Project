
import cv2


def preprocess_image(image_path):

    # Step 1: Read the original image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None, None, None, None

    # Step 2: Convert to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Remove Noise
    denoised = cv2.medianBlur(gray, 3)

    # Step 4: Apply Otsu Thresholding
    _, binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Return all processed images
    return image, gray, denoised, binary
