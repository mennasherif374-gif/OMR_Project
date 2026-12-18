
import cv2
import matplotlib.pyplot as plt
import sys
sys.path.append("Stage2_Sheet_Detection")
from stage2 import process_sheet

from preprocessing import preprocess_image
from bubble_detection import detect_bubbles
from part3_bubble_detection import recognize_answers


# ==========================================
# Step 1: Image Preprocessing
# ==========================================

result = process_sheet("answer_sheets/answer_filled.png")

if result is None:
    print("Could not process the sheet")
    exit()

original = result["warped"]
gray = result["warped_gray"]
denoised = result["warped_denoised"]
binary = result["warped_binary"]


if original is not None:

    # ==========================================
    # Step 2: Bubble Detection
    # ==========================================

    bubbles = detect_bubbles(binary)

    print("\n========== BUBBLE DETECTION ==========")
    print("Detected bubbles:", len(bubbles))

    if len(bubbles) != 120:
        print("Warning: Expected 120 bubbles!")

    # ==========================================
    # Step 3: Debug Bubble Detection by Rows
    # ==========================================

    bubbles_sorted = sorted(
        bubbles,
        key=lambda b: b[1]
    )

    rows = []

    for bubble in bubbles_sorted:

        x, y, w, h = bubble
        center_y = y + h // 2

        found = False

        for row in rows:

            row_center = sum(
                b[1] + b[3] // 2 for b in row
            ) / len(row)

            if abs(center_y - row_center) < 15:

                row.append(bubble)
                found = True
                break

        # Create a new row if no matching row was found
        if not found:
            rows.append([bubble])

    print("\n========== ROW DEBUG ==========")

    for i, row in enumerate(rows):

        row.sort(key=lambda b: b[0])

        print(f"\nRow {i+1}: {len(row)} bubbles")

        for bubble in row:

            x, y, w, h = bubble

            print(
                f"x={x}, y={y}, "
                f"w={w}, h={h}"
            )

    print("================================")

    # ==========================================
    # Step 4: Answer Recognition
    # ==========================================

    answers = recognize_answers(binary, bubbles)
    if not answers:
        print("Could not read the answers from this sheet.")
        print("No grade will be calculated.")
        exit()


    print("\n========== STUDENT ANSWERS ==========")

    for question, answer in sorted(answers.items()):

        print(f"Question {question}: {answer}")

    print("====================================")

    # ==========================================
    # Step 5: Draw Detected Bubbles
    # ==========================================

    detected_image = original.copy()

    for (x, y, w, h) in bubbles:

        center = (x + w // 2, y + h // 2)

        cv2.circle(
            detected_image,
            center,
            max(w, h) // 2,
            (0, 255, 0),
            2
        )

    # ==========================================
    # Step 6: Display Results
    # ==========================================

    images = [
        original,
        gray,
        denoised,
        binary,
        detected_image
    ]

    titles = [
        "Original Filled Sheet",
        "Grayscale",
        "Noise Removal",
        "Otsu Thresholding",
        "Bubble Detection"
    ]

    plt.figure(figsize=(14, 10))

    for i in range(5):

        plt.subplot(2, 3, i + 1)

        if i == 0 or i == 4:

            plt.imshow(
                cv2.cvtColor(
                    images[i],
                    cv2.COLOR_BGR2RGB
                )
            )

        else:

            plt.imshow(
                images[i],
                cmap="gray"
            )

        plt.title(titles[i])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    # ==========================================
    # Step 7: Save Results
    # ==========================================

    cv2.imwrite(
        "results/detected_filled_bubbles.png",
        detected_image
    )

    print("\nAnswer recognition completed successfully!")

    # ==========================================
    # Step 8: Grading (Stage 4 - grading.py)
    # ==========================================

    import os
    import sys

    sys.path.insert(0, os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    ))
    import grading

    grading.print_report(
        grading.grade_exam(grading.ANSWER_KEY, answers)
    )

else:

    print("Error: Could not process the answer sheet!")
