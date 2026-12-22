
import cv2


def preprocess_array(image):
    
    if image is None:
        return None, None, None

    # Step 1: Convert to Grayscale (skip it if the image is already gray)
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Step 2: Remove Noise
    denoised = cv2.medianBlur(gray, 3)

    # Step 3: Apply Otsu Thresholding
    _, binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return gray, denoised, binary


def preprocess_image(image_path):

    # Step 1: Read the original image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None, None, None, None

    # Steps 2, 3 and 4: grayscale, noise removal and Otsu thresholding
    gray, denoised, binary = preprocess_array(image)

    # Return all processed images
    return image, gray, denoised, binary
