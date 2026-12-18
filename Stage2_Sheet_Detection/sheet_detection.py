"""
sheet_detection.py
Stage 2 - Part 1: find the answer sheet inside the photo
and order its four corners.
"""

import cv2
import numpy as np

from config import SHEET_RATIO, SHEET_RATIO_TOLERANCE


def order_corners(corners):

    # Step 1: Convert the points to a float array
    points = corners.reshape(4, 2).astype("float32")

    # Step 2: Calculate x + y and y - x for every corner
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()

    # Step 3: Top-left has the smallest sum, bottom-right has the biggest sum
    #         Top-right has the smallest difference, bottom-left has the biggest
    ordered = np.zeros((4, 2), dtype="float32")

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]
    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


def find_sheet_in_mask(mask, image_area):

    # Step 1: Find all contours in the mask
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None

    # Step 2: Sort them from the biggest area to the smallest
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Step 3: The sheet is the biggest contour that has 4 corners and the right shape
    for contour in contours[:10]:

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        # The sheet has 4 corners only
        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        # The sheet must cover a big part of the photo
        area = cv2.contourArea(approx)

        if area < 0.20 * image_area:
            continue

        corners = order_corners(approx)

        # Step 4: Check the shape of the sheet (A4 = width / height)
        width = (
            np.linalg.norm(corners[1] - corners[0])
            + np.linalg.norm(corners[2] - corners[3])
        ) / 2

        height = (
            np.linalg.norm(corners[3] - corners[0])
            + np.linalg.norm(corners[2] - corners[1])
        ) / 2

        if width == 0 or height == 0:
            continue

        ratio = width / height

        # A sheet photographed sideways is still the same sheet
        if ratio > 1:
            ratio = 1 / ratio

        if abs(ratio - SHEET_RATIO) > SHEET_RATIO_TOLERANCE:
            continue

        return corners

    return None


def find_sheet_corners(gray):

    image_area = gray.shape[0] * gray.shape[1]

    # Step 1: Blur the image to remove noise
    blurred = cv2.blur(gray, (5, 5))

    # Step 2: Try the edges first (the border of the paper)
    edges = cv2.Canny(blurred, 30, 100)

    # Step 3: Make the edges thicker to close the small gaps
    kernel = np.ones((5, 5), np.uint8)

    edges = cv2.dilate(edges, kernel, iterations=1)

    return find_sheet_in_mask(edges, image_area)
