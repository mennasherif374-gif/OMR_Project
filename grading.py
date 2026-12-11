"""
OMR Project - Stage 4: Answer Evaluation & Grading

This file compares the student's answers (read from the provided sample sheet)
with the project's SAMPLE answer key.

IMPORTANT:
- ANSWER_KEY is the sample key created earlier for testing; it is not an official exam key.
- STUDENT_ANSWERS were read manually from the Otsu-thresholded sheet in the screenshot.
- When Stage 3 is ready, replace STUDENT_ANSWERS with the dictionary returned by Bubble Detection.
"""

ANSWER_KEY = {
    1: "C",  2: "A",  3: "D",  4: "B",  5: "C",
    6: "A",  7: "B",  8: "D",  9: "A", 10: "C",
    11: "B", 12: "D", 13: "A", 14: "C", 15: "B",
    16: "A", 17: "D", 18: "B", 19: "C", 20: "A",
    21: "D", 22: "C", 23: "B", 24: "A", 25: "D",
    26: "C", 27: "A", 28: "B", 29: "D", 30: "C"
}

# Answers visually read from the Otsu Thresholding panel (sample image).
# These are temporary test inputs until Stage 3 returns answers automatically.
STUDENT_ANSWERS = {
    1: "C",  2: "A",  3: "D",  4: "B",  5: "C",
    6: "A",  7: "D",  8: "B",  9: "C", 10: "A",
    11: "D", 12: "B", 13: "C", 14: "A", 15: "B",
    16: "B", 17: "D", 18: "A", 19: "C", 20: "B",
    21: "D", 22: "A", 23: "C", 24: "B", 25: "A",
    26: "D", 27: "C", 28: "B", 29: "A", 30: "D"
}


def grade_exam(answer_key, student_answers):
    """Compare answers and return detailed results and summary statistics."""
    correct = 0
    wrong = 0
    unanswered = 0
    multiple = 0
    details = []

    for question, correct_answer in answer_key.items():
        student_answer = student_answers.get(question)

        if student_answer is None or student_answer == "":
            status = "Unanswered"
            unanswered += 1
        elif str(student_answer).upper() == "MULTIPLE":
            status = "Multiple Answers"
            multiple += 1
        elif str(student_answer).upper() == correct_answer.upper():
            status = "Correct"
            correct += 1
        else:
            status = "Wrong"
            wrong += 1

        details.append({
            "question": question,
            "correct_answer": correct_answer,
            "student_answer": student_answer,
            "status": status
        })

    total = len(answer_key)
    percentage = (correct / total * 100) if total else 0

    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "unanswered": unanswered,
        "multiple": multiple,
        "score": correct,
        "percentage": percentage,
        "details": details
    }


def print_report(result):
    """Print a readable report in the terminal."""
    print("\n========== OMR EXAM RESULTS ==========")
    print(f"Total Questions : {result['total']}")
    print(f"Correct         : {result['correct']}")
    print(f"Wrong           : {result['wrong']}")
    print(f"Unanswered      : {result['unanswered']}")
    print(f"Multiple        : {result['multiple']}")
    print("--------------------------------------")
    print(f"Final Grade     : {result['score']} / {result['total']}")
    print(f"Percentage      : {result['percentage']:.2f}%")
    print("--------------------------------------")
    print("Question | Key | Student | Result")
    print("--------------------------------------")

    for item in result["details"]:
        student = item["student_answer"]
        student = student if student not in (None, "") else "-"
        print(
            f"{item['question']:>8} | "
            f"{item['correct_answer']:^3} | "
            f"{student:^7} | "
            f"{item['status']}"
        )

    print("======================================\n")


if __name__ == "__main__":
    results = grade_exam(ANSWER_KEY, STUDENT_ANSWERS)
    print_report(results)
