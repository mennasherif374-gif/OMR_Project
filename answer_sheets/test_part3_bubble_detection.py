# -*- coding: utf-8 -*-
"""
اختبارات الجزء الثالث (Bubble Detection) على كود الفريق الحقيقي.

بتشتغل على:
  * answer_sheets/answer.png          (التمبلت الفاضي عندهم)
  * answer_sheets/answer_filled.png   (الورقة المظللة اللي هم عملوها)

وفيها اختبارات بتظلل دوائر بنفسها على التمبلت الفاضي عشان تتأكد إن
السؤال الفاضي والمظلل بأكتر من اختيار بيتقرا صح.

التشغيل من جوه فولدر answer_sheets (جنب باقي ملفات الفريق):

    python -m unittest test_part3_bubble_detection -v

أو من أي مكان:

    python test_part3_bubble_detection.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (HERE, ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import part3_bubble_detection as p3

try:
    import preprocessing
    import bubble_detection
    import answer_recognition
    import grading
    HAS_TEAM = True
except ImportError:                                    # pragma: no cover
    HAS_TEAM = False


def sheet_path(name):
    """مكان صورة الورقة: جنبي، أو في answer_sheets، أو في الفولدر اللي فوق."""
    candidates = [
        os.path.join(HERE, name),
        os.path.join(HERE, "answer_sheets", name),
        os.path.join(os.path.dirname(HERE), "answer_sheets", name),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise unittest.SkipTest("مش لاقي الصورة %s جنب الاختبار" % name)


def read_pipeline(image_path):
    """نفس ترتيب main.py بتاع الفريق: preprocessing ثم bubble_detection."""
    original, gray, denoised, binary = preprocessing.preprocess_image(image_path)
    if original is None:
        raise AssertionError("preprocessing مقدرش يقرا الصورة: %s" % image_path)
    bubbles = bubble_detection.detect_bubbles(binary)
    return original, binary, bubbles


def draw_mark(image, box, scale=0.45):
    """نظلل دائرة زي تظليل الطالب، جوه المربع اللي detect_bubbles رجّعه."""
    x, y, w, h = box
    centre = (int(x + w / 2), int(y + h / 2))
    radius = max(2, int(max(w, h) * scale))
    return cv2.circle(image, centre, radius, (0, 0, 0), -1)


class DecisionTests(unittest.TestCase):
    """decide() منطق صافي، فبيتختبر من غير صورة."""

    def row(self, ratios):
        table = np.zeros((p3.QUESTION_COUNT, 4), np.float32)
        table[0] = ratios
        return p3.decide(table)[0]

    def test_single_mark(self):
        answer = self.row([0.02, 0.91, 0.03, 0.05])
        self.assertEqual(answer["choice"], "B")
        self.assertIsNone(answer["flag"])

    def test_blank_question(self):
        answer = self.row([0.02, 0.01, 0.04, 0.03])
        self.assertIsNone(answer["choice"])
        self.assertEqual(answer["flag"], "blank")

    def test_two_marks_is_flagged(self):
        answer = self.row([0.80, 0.03, 0.77, 0.02])
        self.assertEqual(answer["flag"], "multiple")
        self.assertEqual(answer["choice"], "A")

    def test_faint_mark_is_uncertain(self):
        answer = self.row([0.0, 0.28, 0.0, 0.0])
        self.assertEqual(answer["flag"], "uncertain")
        self.assertEqual(answer["choice"], "B")

    def test_first_choice_is_reported_as_a(self):
        self.assertEqual(self.row([0.9, 0, 0, 0])["choice"], "A")

    def test_thirty_questions(self):
        table = np.zeros((p3.QUESTION_COUNT, 4), np.float32)
        answers = p3.decide(table)
        self.assertEqual(len(answers), 30)
        self.assertEqual([a["question"] for a in answers], list(range(1, 31)))


@unittest.skipUnless(HAS_TEAM, "ملفات الفريق (preprocessing / bubble_detection / answer_recognition / grading) مش موجودة")
class TeamPipelineTests(unittest.TestCase):
    """الجزء الثالث على مخرجات الفريق الحقيقية."""

    def test_grid_is_complete_on_their_template(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer.png"))
        grid = p3.check_grid(bubbles)
        self.assertEqual(grid["bubbles"], 120)
        self.assertEqual(grid["rows"], 15)
        self.assertEqual(set(grid["per_row"]), {8})
        self.assertEqual(grid["match"], 1.0)

    def test_filled_sheet_reads_like_their_answer_recognition(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer_filled.png"))
        mine = p3.recognize_answers(binary, bubbles, verbose=False)
        theirs = answer_recognition.recognize_answers(binary, bubbles)
        self.assertEqual(mine, theirs)
        self.assertEqual(len(mine), 30)

    def test_filled_sheet_matches_their_hand_read_answers(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer_filled.png"))
        mine = p3.recognize_answers(binary, bubbles, verbose=False)
        self.assertEqual(mine, grading.STUDENT_ANSWERS)

    def test_filled_sheet_grades_with_their_stage_four(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer_filled.png"))
        mine = p3.recognize_answers(binary, bubbles, verbose=False)
        result = grading.grade_exam(grading.ANSWER_KEY, mine)
        self.assertEqual(result["total"], 30)
        self.assertEqual(
            result["correct"] + result["wrong"] + result["unanswered"] + result["multiple"],
            30)

    def test_no_flags_on_a_clean_sheet(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer_filled.png"))
        reading = p3.read_sheet(binary, bubbles)
        self.assertEqual(reading["blank"], [])
        self.assertEqual(reading["multiple"], [])
        self.assertEqual(reading["doubtful"], [])
        self.assertEqual(reading["confidence"], 1.0)

    def test_blank_sheet_is_refused_not_guessed(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer.png"))
        with self.assertRaises(p3.LowConfidenceError):
            p3.read_sheet(binary, bubbles)
        self.assertEqual(p3.recognize_answers(binary, bubbles, verbose=False), {})

    def test_broken_detection_is_refused(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer.png"))
        with self.assertRaises(p3.LowConfidenceError):
            p3.read_sheet(binary, bubbles[:60])

    def test_one_mark_on_the_blank_template(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer.png"))
        boxes = p3.organize_questions(bubbles)
        image = original.copy()
        draw_mark(image, boxes[0][1])          # السؤال 1 / اختيار B
        path = tempfile.mkstemp(suffix=".png")[1]
        try:
            cv2.imwrite(path, image)
            _, binary2, bubbles2 = read_pipeline(path)
            reading = p3.read_sheet(binary2, bubbles2)
            self.assertEqual(reading["answers"][0]["choice"], "B")
            self.assertIsNone(reading["answers"][0]["flag"])
            self.assertEqual(len(reading["blank"]), 29)
        finally:
            os.remove(path)

    def test_two_marks_are_reported_as_multiple(self):
        original, binary, bubbles = read_pipeline(sheet_path("answer.png"))
        boxes = p3.organize_questions(bubbles)
        image = original.copy()
        draw_mark(image, boxes[0][1])          # B
        draw_mark(image, boxes[0][3])          # D
        path = tempfile.mkstemp(suffix=".png")[1]
        try:
            cv2.imwrite(path, image)
            _, binary2, bubbles2 = read_pipeline(path)
            reading = p3.read_sheet(binary2, bubbles2)
            self.assertEqual(reading["multiple"], [1])
            self.assertEqual(reading["answers"][0]["flag"], "multiple")
            self.assertEqual(p3.recognize_answers(binary2, bubbles2, verbose=False)[1], "Multiple")
        finally:
            os.remove(path)

    def test_question_sixteen_is_the_right_column(self):
        """اتفاقية الفريق: العمود الشمال 1..15 واليمين 16..30."""
        original, binary, bubbles = read_pipeline(sheet_path("answer_filled.png"))
        boxes = p3.organize_questions(bubbles)
        self.assertEqual(len(boxes), 30)
        # السؤال 16 هو أول سؤال في العمود اليمين في أول صف
        row0 = p3.group_rows(bubbles)[0]
        self.assertEqual(boxes[15], tuple(row0[4:8]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
