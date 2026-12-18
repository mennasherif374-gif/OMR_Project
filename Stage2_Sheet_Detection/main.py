"""
main.py
Runs the complete Stage 2 process on one image and saves the results.

Run it from the project root:
    python Stage2_Sheet_Detection/main.py
    python Stage2_Sheet_Detection/main.py my_photo.jpg
"""

import os
import sys

import cv2

from stage2 import process_sheet, draw_result


if __name__ == "__main__":

    os.makedirs("results", exist_ok=True)

    if len(sys.argv) > 1:

        path = sys.argv[1]

    else:

        path = "answer_sheets/answer_filled.png"

        if not os.path.exists(path):

            print("Usage: python main.py path/to/answer_sheet.jpg")
            sys.exit(1)

    result = process_sheet(path)

    if result is not None:

        print("Status:", result["status"])

        print("Coordinates reliable:", result["coordinates_reliable"])

        print("Sheet corners:", result["corners"].astype(int).tolist())

        print("Rotation:", result["rotation"], "degrees")

        print("Table:", result["table"])

        print("Bubble size:", result["bubble_size"])

        print("Questions:", len(result["bubble_coordinates"]))

        cv2.imwrite("results/stage2_warped.png", result["warped"])

        cv2.imwrite("results/stage2_bubbles.png", draw_result(result))

        print("Saved: results/stage2_warped.png")
        print("Saved: results/stage2_bubbles.png")
