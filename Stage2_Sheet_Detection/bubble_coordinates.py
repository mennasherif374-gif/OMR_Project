"""
bubble_coordinates.py
Stage 2 - Part 3: find the answer tables, build the coordinates of the
120 bubbles and the regions of the questions.
"""

import cv2

from config import (
    BUBBLE_SIZE,
    ROW_START_Y,
    ROW_STEP_Y,
    LEFT_COLUMNS_X,
    RIGHT_COLUMNS_X,
    OPTIONS,
    TABLE_X,
    TABLE_Y,
    TABLE_WIDTH,
    TABLE_HEIGHT
)


def get_bubble_coordinates():

    coordinates = {}

    # Step 1: The template has 15 rows and 2 tables
    for row in range(15):

        y = int(round(ROW_START_Y + row * ROW_STEP_Y))

        # Step 2: Questions 1 - 15 in the left table
        question = row + 1

        coordinates[question] = {}

        for index, x in enumerate(LEFT_COLUMNS_X):

            coordinates[question][OPTIONS[index]] = (
                int(round(x)),
                y
            )

        # Step 3: Questions 16 - 30 in the right table
        question = row + 16

        coordinates[question] = {}

        for index, x in enumerate(RIGHT_COLUMNS_X):

            coordinates[question][OPTIONS[index]] = (
                int(round(x)),
                y
            )

    return coordinates


def get_bubble_boxes(coordinates, bubble_width=BUBBLE_SIZE, bubble_height=BUBBLE_SIZE):

    boxes = {}

    # Step 1: Half of the bubble size, used to go from the center to the box
    half_width = bubble_width / 2.0
    half_height = bubble_height / 2.0

    # Step 2: Convert every center to a box (x, y, w, h)
    for question in sorted(coordinates):

        boxes[question] = {}

        for option in OPTIONS:

            x, y = coordinates[question][option]

            boxes[question][option] = (
                int(round(x - half_width)),
                int(round(y - half_height)),
                int(round(bubble_width)),
                int(round(bubble_height))
            )

    return boxes


def find_answer_table(binary):

    height, width = binary.shape

    # Step 1: Invert the image so the lines become white
    inverted = cv2.bitwise_not(binary)

    # Step 2: Find all contours
    contours, _ = cv2.findContours(
        inverted,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best = None

    # Step 3: The sheet is already aligned to the template size,
    #         so the answer tables must be almost at the same place and size
    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w == 0 or h == 0:
            continue

        # Size: close to the tables area in the template
        if abs(w - TABLE_WIDTH) > 0.10 * TABLE_WIDTH:
            continue

        if abs(h - TABLE_HEIGHT) > 0.10 * TABLE_HEIGHT:
            continue

        # Position: close to the tables area in the template
        if abs(x - TABLE_X) > 0.05 * width:
            continue

        if abs(y - TABLE_Y) > 0.05 * height:
            continue

        # Step 4: If more than one contour matches, keep the biggest one
        area = cv2.contourArea(contour)

        if best is None or area > best[4]:

            best = (x, y, w, h, area)

    if best is None:
        return None

    return best[:4]


def get_table_scale(table):

    x, y, w, h = table

    # How much the tables changed size compared to the template
    return w / TABLE_WIDTH, h / TABLE_HEIGHT


def map_coordinates(coordinates, table):

    x, y, w, h = table

    # Step 1: How much the tables moved and changed size in this image
    scale_x, scale_y = get_table_scale(table)

    mapped = {}

    # Step 2: Move every bubble from the template position to the real position
    for question in sorted(coordinates):

        mapped[question] = {}

        for option in OPTIONS:

            tx, ty = coordinates[question][option]

            mx = x + (tx - TABLE_X) * scale_x
            my = y + (ty - TABLE_Y) * scale_y

            mapped[question][option] = (
                int(round(mx)),
                int(round(my))
            )

    return mapped


def get_question_regions(coordinates, bubble_width=BUBBLE_SIZE, bubble_height=BUBBLE_SIZE):

    regions = {}

    half_width = bubble_width / 2.0
    half_height = bubble_height / 2.0

    # Step 1: Every question has one row and 4 option boxes
    for question in sorted(coordinates):

        options = coordinates[question]

        xs = [options[option][0] for option in OPTIONS]
        ys = [options[option][1] for option in OPTIONS]

        # Step 2: The row of the question (x, y, w, h)
        row = (
            int(round(min(xs) - bubble_width)),
            int(round(min(ys) - half_height)),
            int(round(max(xs) - min(xs) + 2 * bubble_width)),
            int(round(bubble_height))
        )

        # Step 3: A box around every option
        boxes = {}

        for option in OPTIONS:

            x, y = options[option]

            boxes[option] = (
                int(round(x - half_width)),
                int(round(y - half_height)),
                int(round(bubble_width)),
                int(round(bubble_height))
            )

        regions[question] = {
            "row": row,
            "options": boxes
        }

    return regions
