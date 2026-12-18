"""
stage2.py
Stage 2 - the complete process: sheet detection, alignment,
table detection and bubble coordinates.
This is the file the next stage imports.
"""

import cv2
import numpy as np

from config import BUBBLE_SIZE, OPTIONS, TABLE_WIDTH, TABLE_HEIGHT

from sheet_detection import find_sheet_corners
from sheet_alignment import align_and_orient, binarize
from bubble_coordinates import (
    get_bubble_coordinates,
    get_bubble_boxes,
    find_answer_table,
    get_table_scale,
    map_coordinates,
    get_question_regions
)


def process_sheet(image_path):

    warnings = []

    # Step 1: Read the original image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None

    height, width = image.shape[:2]

    if width < 200 or height < 200:
        print("Error: The image is too small to be an answer sheet")
        return None

    # Step 2: Convert to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 3: Find the 4 corners of the answer sheet
    sheet_found = True

    corners = find_sheet_corners(gray)

    if corners is None:

        ratio = width / height

        # The photo may be only the sheet, already straight
        if 0.60 < ratio < 0.75:

            corners = np.float32([
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1]
            ])

            warnings.append("The sheet border was not found, the whole image is used as the sheet")

            sheet_found = False

        else:

            print("Error: The answer sheet was not found in the image")

            return None

    # Step 4: Align the sheet (perspective transformation)
    warped, matrix, rotation = align_and_orient(image, corners)

    # Step 5: Prepare the aligned sheet for the next stages
    warped_gray, warped_denoised, warped_binary = binarize(warped)

    # Step 6: Prepare the coordinates of the 120 bubbles
    coordinates = get_bubble_coordinates()

    # Step 7: Find the answer tables in the aligned sheet
    table = find_answer_table(warped_binary)

    bubble_width = BUBBLE_SIZE
    bubble_height = BUBBLE_SIZE
    table_scale = (1.0, 1.0)

    if table is not None:

        table_scale = get_table_scale(table)

        coordinates = map_coordinates(coordinates, table)

        # The bubbles change size with the tables, so the boxes must change too
        bubble_width = int(round(BUBBLE_SIZE * table_scale[0]))
        bubble_height = int(round(BUBBLE_SIZE * table_scale[1]))

    else:

        warnings.append("The answer tables were not found, the template coordinates are used")

    boxes = get_bubble_boxes(coordinates, bubble_width, bubble_height)

    regions = get_question_regions(coordinates, bubble_width, bubble_height)

    # Step 8: Say clearly whether every step worked
    if table is None:
        status = "table_not_found"
    elif warnings:
        status = "ok_with_warnings"
    else:
        status = "ok"

    for message in warnings:
        print("Warning:", message)

    # Step 9: Return everything Stage 3 needs
    return {
        "original": image,
        "gray": gray,
        "corners": corners,
        "matrix": matrix,
        "rotation": rotation,
        "warped": warped,
        "warped_gray": warped_gray,
        "warped_denoised": warped_denoised,
        "warped_binary": warped_binary,
        "table": table,
        "table_scale": table_scale,
        "bubble_size": (bubble_width, bubble_height),
        "bubble_coordinates": coordinates,
        "bubble_boxes": boxes,
        "question_regions": regions,
        "status": status,
        # coordinates_reliable is True only when the answer table was detected
        # inside a sheet that was really found in the photo. In that case the
        # bubble coordinates were moved onto the real table, so they describe
        # this image. It is False when the table was not found (the template
        # coordinates are returned unchanged) and also False when the sheet
        # border was not detected and the whole image was used instead.
        # It never means that the 120 bubbles were detected one by one.
        "coordinates_reliable": (table is not None) and sheet_found,
        "warnings": warnings
    }


def draw_result(result):

    # Step 1: Copy the aligned sheet
    output = result["warped"].copy()

    # Step 2: Draw one ellipse over every bubble box
    for question in sorted(result["bubble_boxes"]):

        for option in OPTIONS:

            x, y, w, h = result["bubble_boxes"][question][option]

            center = (x + w // 2, y + h // 2)

            axes = (w // 2, h // 2)

            cv2.ellipse(
                output,
                center,
                axes,
                0,
                0,
                360,
                (0, 255, 0),
                2
            )

    return output
