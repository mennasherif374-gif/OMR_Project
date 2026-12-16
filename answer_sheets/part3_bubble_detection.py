# -*- coding: utf-8 -*-
"""
Part 3 — Bubble Detection  (الشخص الثالث)  —  نسخة مدمجة مع كود الفريق
=====================================================================
المسؤولية: قراءة اختيارات الطالب من الورقة بعد ما الفريق يجهّزها.

مكان الملف في البايبلاين بتاع الفريق:

    preprocessing.preprocess_image(path)      # الجزء الأول
        -> (original, gray, denoised, binary)
    bubble_detection.detect_bubbles(binary)   # اكتشاف الدوائر
        -> [(x, y, w, h), ...]  120 مربع
    part3_bubble_detection.read_sheet(binary, bubbles)   # <-- الملف ده
        -> answers
    grading.grade_exam(ANSWER_KEY, answers)

ملاحظات مهمة عن كود الفريق زي ما هو موجود فعلاً:
  * مفيش جزء تاني (Sheet Detection & Alignment) في الريبو، فمفيش Warping
    ولا تمبلت بإحداثيات ثابتة. الورقة بتتقري زي ما هي.
  * صورة الـ binary جاية من Otsu في preprocessing.py، يعني الحبر أسود (0)
    والورق أبيض (255) — عكس النسخة القديمة بتاعتي اللي كانت الحبر فيها 255.
  * الشبكة 15 صف × 8 دوائر = 120 دائرة، وكل صف فيه سؤالين:
    أول 4 دوائر = الأسئلة 1..15، وآخر 4 دوائر = الأسئلة 16..30.

المنطق بتاعي زي ما هو: نسبة السواد جوه كل دائرة، وقرار لكل سؤال
(A/B/C/D أو فاضي أو متعدد أو غير مؤكد)، ورفض الورقة لو القراءة مش موثوقة
بدل ما نطلّع درجة غلط.

الاستخدام من main.py بتاع الفريق (سطر واحد يتغير):

    from part3_bubble_detection import recognize_answers   # بدل answer_recognition
"""

import numpy as np
import cv2

# --- شكل ورقة الفريق (ثابت في كودهم: 15 صف × 8 دوائر) ----------------------
ROWS = 15
BUBBLES_PER_ROW = 8
CHOICES = ("A", "B", "C", "D")
QUESTIONS_PER_COLUMN = 15
QUESTION_COUNT = ROWS * 2          # 30 سؤال، سؤالين في كل صف

# --- حدود القراءة (متظبطة على ورقتهم answer.png / answer_filled.png) -------
INNER_FACTOR = 0.55      # نقرا الدايرة الداخلية 55% من نصف القطر بس
INK_MAX = 128            # البكسل اللي قيمته أقل من كده يعتبر حبر (Otsu بتاعهم)
BLANK_MAX = 0.22         # أقل من كده: مفيش حاجة متظللة
MARKED_MIN = 0.35        # أكبر من كده: تظليل حقيقي
MULTIPLE_MIN = 0.35      # اختيار تاني بنفس السواد ده = تظليل مزدوج
MULTIPLE_MARGIN = 0.30   # ... وقريب من أغمق واحد
MAX_UNCERTAIN = 0.25     # أكتر من 25% أسئلة مش واضحة -> نرفض نصّح
GRID_MIN_MATCH = 0.95    # نسبة الدوائر اللي لازم تتطابق مع شبكة 15×8
ROW_TOLERANCE = 0.40     # تحمّل تجميع الصفوف كنسبة من المسافة بين الصفين


class LowConfidenceError(Exception):
    """الورقة اتقريت بس الاختيارات مش واضحة كفاية نصحح عليها."""

    kind = "quality"


def bubble_dark_ratio(binary_image, box, inner_factor=INNER_FACTOR):
    """نسبة السواد جوه الدايرة الداخلية لمربع واحد (0.0 .. 1.0).

    box = (x, y, w, h) زي ما detect_bubbles بيرجّعها.
    بنقري دايرة جوه المربع مش المربع كله، عشان إطار الدائرة المطبوع
    ميتحسبش كإنه تظليل.
    """
    x, y, w, h = box
    cx = x + w / 2.0
    cy = y + h / 2.0
    radius = max(w, h) / 2.0

    reach = int(np.ceil(radius)) + 1
    height, width = binary_image.shape[:2]
    x0 = max(0, int(round(cx)) - reach)
    x1 = min(width, int(round(cx)) + reach + 1)
    y0 = max(0, int(round(cy)) - reach)
    y1 = min(height, int(round(cy)) + reach + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    patch = binary_image[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inner = radius * inner_factor
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= inner * inner
    if mask.sum() == 0:
        return 0.0

    return float(np.mean(patch[mask] < INK_MAX))


def read_ratios(binary_image, bubbles):
    """مصفوفة (30, 4) فيها نسبة السواد لكل اختيار في كل سؤال."""
    boxes = organize_questions(bubbles)
    ratios = np.zeros((QUESTION_COUNT, len(CHOICES)), dtype=np.float32)
    for q in range(QUESTION_COUNT):
        for c in range(len(CHOICES)):
            ratios[q, c] = bubble_dark_ratio(binary_image, boxes[q][c])
    return ratios


def group_rows(bubbles):
    """تجميع الدوائر في صفوف حسب إحداثي y، وترتيب كل صف من الشمال لليمين."""
    bubbles = list(bubbles)
    if not bubbles:
        return []

    y_centers = [y + h / 2.0 for x, y, w, h in bubbles]
    span = max(y_centers) - min(y_centers)
    pitch = span / float(ROWS - 1) if span > 0 else 1.0
    tolerance = max(2.0, pitch * ROW_TOLERANCE)

    order = sorted(range(len(bubbles)), key=lambda i: y_centers[i])
    rows = []
    for i in order:
        if rows and abs(y_centers[i] - rows[-1]["center"]) < tolerance:
            rows[-1]["items"].append(bubbles[i])
            rows[-1]["center"] = float(np.mean([b[1] + b[3] / 2.0 for b in rows[-1]["items"]]))
        else:
            rows.append({"center": y_centers[i], "items": [bubbles[i]]})

    for row in rows:
        row["items"].sort(key=lambda b: b[0])
    return [row["items"] for row in rows]


def organize_questions(bubbles):
    """30 سؤال، كل سؤال فيه 4 مربعات بالترتيب A B C D.

    نفس اتفاقية الفريق: في كل صف أول 4 دوائر = سؤال في العمود الشمال،
    وآخر 4 = سؤال في العمود اليمين.
    """
    rows = group_rows(bubbles)
    if len(rows) != ROWS:
        raise LowConfidenceError(
            "عدد صفوف الدوائر %d بدل %d. الورقة مش هي التمبلت المتفق عليه "
            "أو الورقة مش متصورة كاملة." % (len(rows), ROWS))

    for row in rows:
        if len(row) != BUBBLES_PER_ROW:
            raise LowConfidenceError(
                "فيه صف فيه %d دوائر بدل %d. الورقة مش واضحة كفاية."
                % (len(row), BUBBLES_PER_ROW))

    # العمود الشمال كله الأول (1..15) وبعده العمود اليمين (16..30)،
    # زي ما answer_recognition عند الفريق بيعمل بالظبط.
    left = [tuple(row[:len(CHOICES)]) for row in rows]
    right = [tuple(row[len(CHOICES):]) for row in rows]
    return left + right


def check_grid(bubbles):
    """بديل فحص التمبلت: هل الدوائر مكوّنة شبكة 15×8 منتظمة؟

    في النسخة القديمة كنت بأتأكد إن الدوائر المطبوعة في مكانها في التمبلت
    الثابت. الفريق مش بيستخدم Warping ولا تمبلت، فالمكافئ الصح هنا إن
    الشبكة اللي اتكشفت كاملة ومنتظمة — لو مش كده يبقى الاكتشاف نفسه غلط.
    """
    bubbles = list(bubbles)
    report = {
        "bubbles": len(bubbles),
        "rows": 0,
        "per_row": [],
        "row_pitch": 0.0,
        "col_pitch": 0.0,
        "match": 0.0,
    }
    if not bubbles:
        return report

    rows = group_rows(bubbles)
    report["rows"] = len(rows)
    report["per_row"] = [len(r) for r in rows]

    centers_y = [float(np.mean([b[1] + b[3] / 2.0 for b in row])) for row in rows]
    if len(centers_y) > 1:
        report["row_pitch"] = float(np.median(np.diff(sorted(centers_y))))

    widths = [b[2] for b in bubbles]
    heights = [b[3] for b in bubbles]
    report["box_size"] = (int(np.median(widths)), int(np.median(heights)))

    good = sum(len(row) for row in rows if len(row) == BUBBLES_PER_ROW)
    report["match"] = round(good / float(ROWS * BUBBLES_PER_ROW), 3)

    xs = sorted(set(int(round(b[0] + b[2] / 2.0)) for b in bubbles))
    if len(xs) > 1:
        report["col_pitch"] = float(np.median(np.diff(xs)))
    return report


def decide(ratios):
    """تحويل نسب السواد الأربعة لكل سؤال إلى إجابة واحدة."""
    answers = []
    for q in range(QUESTION_COUNT):
        row = [(float(ratios[q, c]), c) for c in range(len(CHOICES))]
        row.sort(reverse=True)
        top_ratio, top_c = row[0]
        second_ratio, _ = row[1]

        choice = None
        flag = None

        if top_ratio < BLANK_MAX:
            flag = "blank"
        elif second_ratio >= MULTIPLE_MIN and (top_ratio - second_ratio) < MULTIPLE_MARGIN:
            flag = "multiple"
            choice = CHOICES[top_c]
        elif top_ratio < MARKED_MIN:
            flag = "uncertain"
            choice = CHOICES[top_c]
        else:
            choice = CHOICES[top_c]

        answers.append({
            "question": q + 1,
            "choice": choice,
            "flag": flag,
            "ratios": {CHOICES[c]: round(float(ratios[q, c]), 3)
                       for c in range(len(CHOICES))},
            "confidence": (round(top_ratio - second_ratio, 3) if flag != "blank"
                           else round(1.0 - top_ratio, 3)),
        })
    return answers


def read_sheet(binary_image, bubbles):
    """قراءة الـ30 سؤال من مخرجات الفريق.

    binary_image: صورة Otsu من preprocessing.preprocess_image (الحبر 0).
    bubbles:      قائمة (x, y, w, h) من bubble_detection.detect_bubbles.

    بترمي LowConfidenceError بدل ما ترجّع درجة مش موثوقة.
    """
    grid = check_grid(bubbles)
    if grid["match"] < GRID_MIN_MATCH:
        raise LowConfidenceError(
            "شبكة الدوائر مش مكتملة (%d دائرة، %d صف، مطابقة %.0f%%). "
            "الورقة مش هي التمبلت المتفق عليه أو الصورة مش واضحة."
            % (grid["bubbles"], grid["rows"], grid["match"] * 100))

    ratios = read_ratios(binary_image, bubbles)
    answers = decide(ratios)

    doubtful = [a["question"] for a in answers if a["flag"] == "uncertain"]
    multiple = [a["question"] for a in answers if a["flag"] == "multiple"]
    blank = [a["question"] for a in answers if a["flag"] == "blank"]

    uncertain_ratio = len(doubtful) / float(QUESTION_COUNT)

    warnings = []
    if doubtful:
        warnings.append("أسئلة قراءتها غير مؤكدة: " + "، ".join(str(q) for q in doubtful))
    if multiple:
        warnings.append("أسئلة فيها أكتر من اختيار مظلل: " + "، ".join(str(q) for q in multiple))

    if len(blank) == QUESTION_COUNT:
        raise LowConfidenceError(
            "مفيش أي إجابة مقروءة على الورقة. اتأكد إن الورقة متصورة كاملة وإن "
            "الطالب مظلل بالقلم.")

    if uncertain_ratio > MAX_UNCERTAIN:
        raise LowConfidenceError(
            "قراءة الورقة غير موثوقة: %d سؤال من 30 مش واضح. صوّري الورقة تاني "
            "بإضاءة أحسن وبتركيز." % len(doubtful))

    return {
        "answers": answers,
        "ratios": ratios.tolist(),
        "grid": grid,
        "doubtful": doubtful,
        "multiple": multiple,
        "blank": blank,
        "warnings": warnings,
        "confidence": round(1.0 - uncertain_ratio, 3),
    }


def recognize_answers(binary_image, bubbles, verbose=True):
    """نفس عقد answer_recognition.recognize_answers عند الفريق.

    بترجّع {رقم السؤال: "A"/"B"/"C"/"D"/"Blank"/"Multiple"} عشان grading.py
    يشتغل زي ما هو. ولو الورقة مش مقروءة بترجّع {} (زي كودهم بالظبط)
    بدل ما ترمي Exception في نص main.py.
    """
    try:
        reading = read_sheet(binary_image, bubbles)
    except LowConfidenceError as exc:
        if verbose:
            print("Warning: could not read this sheet reliably.")
            print(str(exc))
        return {}

    result = {}
    for answer in reading["answers"]:
        if answer["flag"] == "blank":
            result[answer["question"]] = "Blank"
        elif answer["flag"] == "multiple":
            result[answer["question"]] = "Multiple"
        else:
            result[answer["question"]] = answer["choice"]
    return result


def draw_debug(binary_image, bubbles, reading=None):
    """صورة عليها الدوائر المكتشفة والإجابة اللي اتقريت (للعرض في المناقشة)."""
    if len(binary_image.shape) == 2:
        canvas = cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = binary_image.copy()

    for box in bubbles:
        x, y, w, h = box
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (0, 200, 0), 1)

    if reading:
        boxes = organize_questions(bubbles)
        for answer in reading["answers"]:
            q = answer["question"] - 1
            if answer["choice"] is None:
                continue
            colour = (0, 160, 0)
            if answer["flag"] == "multiple":
                colour = (0, 0, 220)
            elif answer["flag"] in ("blank", "uncertain"):
                colour = (0, 140, 255)
            idx = CHOICES.index(answer["choice"])
            x, y, w, h = boxes[q][idx]
            cv2.circle(canvas, (int(x + w / 2), int(y + h / 2)), int(w * 0.7), colour, 2)
            cv2.putText(canvas, answer["choice"], (int(x + w), int(y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
    return canvas


if __name__ == "__main__":
    print("Part 3 — Bubble Detection (team version)")
    print("rows %d, bubbles per row %d, questions %d" % (ROWS, BUBBLES_PER_ROW, QUESTION_COUNT))
