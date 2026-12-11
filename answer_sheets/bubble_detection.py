
import cv2
import numpy as np


def cluster_positions(values, threshold):
    """Group nearby center coordinates into one position."""

    values = sorted(values)
    clusters = []

    for value in values:
        if not clusters:
            clusters.append([value])
            continue

        current_center = np.mean(clusters[-1])

        if abs(value - current_center) < threshold:
            clusters[-1].append(value)
        else:
            clusters.append([value])

    return [int(round(np.mean(group))) for group in clusters]


def detect_bubbles(binary_image):

    height, width = binary_image.shape

    # Step 1: Invert binary image
    inverted = cv2.bitwise_not(binary_image)

    # Step 2: Find contours
    contours, _ = cv2.findContours(
        inverted,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    # Step 3: Filter contours
    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        aspect_ratio = w / float(h)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = (
            4 * np.pi * area
        ) / (perimeter * perimeter)

        if (
            0.015 * width < w < 0.05 * width
            and 0.015 * height < h < 0.05 * height
            and 0.75 < aspect_ratio < 1.25
            and 0.30 < circularity < 1.3
        ):
            center_x = x + w // 2
            center_y = y + h // 2

            if (
                0.15 * width < center_x < 0.92 * width
                and 0.32 * height < center_y < 0.95 * height
            ):
                candidates.append((x, y, w, h))

    # Step 4: Remove duplicate detections
    candidates.sort(
        key=lambda b: b[2] * b[3],
        reverse=True
    )

    bubbles = []

    for candidate in candidates:

        x, y, w, h = candidate

        center_x = x + w // 2
        center_y = y + h // 2

        duplicate = False

        for bx, by, bw, bh in bubbles:

            other_x = bx + bw // 2
            other_y = by + bh // 2

            distance = np.sqrt(
                (center_x - other_x) ** 2
                + (center_y - other_y) ** 2
            )

            if distance < 10:
                duplicate = True
                break

        if not duplicate:
            bubbles.append(candidate)

    # Step 5: Estimate bubble grid positions
    x_centers = [
        x + w // 2
        for x, y, w, h in bubbles
    ]

    y_centers = [
        y + h // 2
        for x, y, w, h in bubbles
    ]

    columns = cluster_positions(x_centers, 30)
    rows = cluster_positions(y_centers, 25)

    print("\nGrid columns detected:", len(columns))
    print("Grid rows detected:", len(rows))

    # Step 6: Reconstruct missing bubble positions
    if len(columns) != 8 or len(rows) != 15:
        print("Warning: Could not determine the complete bubble grid.")
        return sorted(bubbles, key=lambda b: (b[1], b[0]))

    bubble_width = int(round(np.median([b[2] for b in bubbles])))
    bubble_height = int(round(np.median([b[3] for b in bubbles])))

    grid_bubbles = []

    for center_y in rows:
        for center_x in columns:

            x = center_x - bubble_width // 2
            y = center_y - bubble_height // 2

            grid_bubbles.append(
                (x, y, bubble_width, bubble_height)
            )

    print("Reconstructed grid bubbles:", len(grid_bubbles))

    return grid_bubbles
