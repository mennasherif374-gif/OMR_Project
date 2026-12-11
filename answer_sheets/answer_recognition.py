
import cv2
import numpy as np


def organize_bubbles(bubbles):

    # Step 1: Sort bubbles by vertical position
    bubbles = sorted(bubbles, key=lambda b: b[1])

    rows = []

    # Step 2: Group bubbles into rows
    for bubble in bubbles:

        x, y, w, h = bubble
        center_y = y + h // 2

        added = False

        for row in rows:

            row_center = np.mean([
                b[1] + b[3] // 2 for b in row
            ])

            if abs(center_y - row_center) < 15:

                row.append(bubble)
                added = True
                break

        if not added:
            rows.append([bubble])

    # Step 3: Sort bubbles horizontally in each row
    for row in rows:
        row.sort(key=lambda b: b[0])

    return rows


def calculate_fill_ratio(binary_image, bubble):

    x, y, w, h = bubble

    # Use the inner area only, ignoring the circle border
    margin_x = int(w * 0.30)
    margin_y = int(h * 0.30)

    inner = binary_image[
        y + margin_y : y + h - margin_y,
        x + margin_x : x + w - margin_x
    ]

    if inner.size == 0:
        return 0

    # Count black pixels
    black_pixels = np.sum(inner < 128)

    total_pixels = inner.size

    fill_ratio = black_pixels / total_pixels

    return fill_ratio


def recognize_answers(binary_image, bubbles):

    # Step 1: Organize bubbles into rows
    rows = organize_bubbles(bubbles)

    if len(rows) != 15:
        print("Warning: Expected 15 rows, found:", len(rows))
        return {}

    answers = {}

    options = ["A", "B", "C", "D"]

    # Step 2: Process each row
    for row_index, row in enumerate(rows):

        if len(row) != 8:
            print(
                f"Warning: Row {row_index + 1} "
                f"has {len(row)} bubbles instead of 8"
            )
            continue

        # Left side: Questions 1-15
        # Right side: Questions 16-30
        groups = [
            row[:4],
            row[4:]
        ]

        for side, group in enumerate(groups):

            question_number = (
                row_index + 1
                if side == 0
                else row_index + 16
            )

            ratios = []

            # Step 3: Calculate fill ratio
            for bubble in group:

                ratio = calculate_fill_ratio(
                    binary_image,
                    bubble
                )

                ratios.append(ratio)

            # Step 4: Detect selected answers
            threshold = 0.25

            marked = [
                i for i, ratio in enumerate(ratios)
                if ratio >= threshold
            ]

            if len(marked) == 0:

                answer = "Blank"

            elif len(marked) > 1:

                answer = "Multiple"

            else:

                answer = options[marked[0]]

            answers[question_number] = answer

    return answers
