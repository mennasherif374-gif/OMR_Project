"""
sheet_alignment.py
Stage 2 - Part 2: correct the perspective and the rotation of the sheet,
then prepare the aligned image for the next stages.
"""

import cv2
import numpy as np

from config import CANVAS_WIDTH, CANVAS_HEIGHT, HEADER_TOP, HEADER_BOTTOM


def align_sheet(image, corners):

    # Step 1: The 4 corners of the template, in the same order
    destination = np.float32([
        [0, 0],
        [CANVAS_WIDTH - 1, 0],
        [CANVAS_WIDTH - 1, CANVAS_HEIGHT - 1],
        [0, CANVAS_HEIGHT - 1]
    ])

    # Step 2: Build the perspective transformation
    matrix = cv2.getPerspectiveTransform(corners, destination)

    # Step 3: Warp the sheet to a straight 1024 x 1536 image
    warped = cv2.warpPerspective(
        image,
        matrix,
        (CANVAS_WIDTH, CANVAS_HEIGHT)
    )

    return warped, matrix


def orientation_score(binary):

    # Step 1: The header of the answer tables is a dark line near the top
    top = binary[HEADER_TOP:HEADER_BOTTOM, 80:945]

    # Step 2: The same place when the sheet is rotated 180 degrees
    bottom = binary[
        CANVAS_HEIGHT - HEADER_BOTTOM : CANVAS_HEIGHT - HEADER_TOP,
        80:945
    ]

    # Step 3: The right orientation has a dark top and a white bottom
    return float(np.mean(top)) - float(np.mean(bottom))


def is_upside_down(binary):

    # The sheet is upside down when the dark header is at the bottom
    return orientation_score(binary) > 0


def align_and_orient(image, corners):

    best = None

    # Step 1: Try the 4 possible ways to order the corners
    #         (0, 90, 180 and 270 degrees)
    for shift in range(4):

        rotated_corners = np.roll(corners, -shift, axis=0)

        warped, matrix = align_sheet(image, rotated_corners)

        _, _, binary = binarize(warped)

        score = orientation_score(binary)

        # Step 2: Keep the rotation that puts the table header on top
        if best is None or score < best[0]:

            best = (score, shift, warped, matrix)

    score, shift, warped, matrix = best

    return warped, matrix, shift * 90


def binarize(image):

    # Step 1: Convert to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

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
