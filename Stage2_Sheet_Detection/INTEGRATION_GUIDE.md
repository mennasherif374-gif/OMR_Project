# INTEGRATION_GUIDE — Stage 2: Sheet Detection & Alignment

هذا الملف يشرح لباقي الفريق كيف تُستخدم المرحلة الثانية عند بدء الدمج.
المرحلة الثانية **مستقلة تمامًا** ولا تستورد أي شيء من المراحل الأخرى.

---

## 1. مكان الفولدر

```
OMR_Project-main/
├── Stage2_Sheet_Detection/     <-- فولدر المرحلة الثانية
├── answer_sheets/              <-- المراحل 1 و 3 و 5
└── grading.py                  <-- المرحلة 4
```

الفولدر يجب أن يبقى بجوار `answer_sheets` في جذر المشروع.

---

## 2. وظيفة كل ملف

| الملف | الوظيفة |
|---|---|
| `config.py` | كل الثوابت: 1024×1536، مقاس الدايرة، أماكن الـ120 دايرة، الاختيارات، مساحة جدول الإجابات |
| `sheet_detection.py` | اكتشاف حدود ورقة الإجابة في الصورة وترتيب الزوايا الأربع |
| `sheet_alignment.py` | تصحيح الميل (Perspective) والدوران، وتحويل الورقة المصححة إلى صورة بيناري |
| `bubble_coordinates.py` | اكتشاف جدول الإجابات، تحويل الإحداثيات على الجدول الحقيقي، صناديق الدواير، ومناطق الأسئلة |
| `stage2.py` | **نقطة الدخول**: `process_sheet()` و `draw_result()` |
| `main.py` | تشغيل المرحلة الثانية وحدها على صورة وحفظ النتائج |
| `__init__.py` | تصدير الدوال لو استُخدم الفولدر كـ package |

---

## 3. كيف يُستورد `process_sheet` عند الدمج

المرحلة الثانية ليست package مثبتًا، لذلك يُضاف مسار الفولدر إلى `sys.path` أولًا.
هذا المثال من داخل `answer_sheets/main.py` (المرحلة الخامسة):

```python
import os
import sys

STAGE2_FOLDER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "Stage2_Sheet_Detection"
)

sys.path.append(STAGE2_FOLDER)

from stage2 import process_sheet
```

**تنبيه:** طريقة إضافة المسار تعتمد على مكان تشغيل المشروع وتنظيم المجلدات.
لو الملفات كلها في نفس الفولدر بعد الدمج، يكفي:

```python
from stage2 import process_sheet
```

---

## 4. كيف تُستدعى الدالة

```python
result = process_sheet("path/to/answer_sheet.jpg")
```

- المدخل: مسار صورة ورقة الإجابة (صورة موبايل عادية).
- لو الصورة غير موجودة، أو صغيرة جدًا، أو الورقة غير ظاهرة فيها → الدالة تطبع رسالة خطأ وترجع `None`.

```python
if result is None:
    print("Could not process the sheet")
```

---

## 5. البيانات التي ترجعها المرحلة الثانية

`process_sheet` ترجع dictionary بالمفاتيح التالية (الأسماء ثابتة ولا تتغير):

| المفتاح | النوع | المحتوى |
|---|---|---|
| `warped` | صورة BGR | الورقة بعد تصحيح الميل، مقاسها 1024×1536 |
| `warped_binary` | صورة | الورقة المصححة بعد الـ Thresholding (أبيض/أسود) — **هذا ما تستخدمه المرحلة الثالثة** |
| `warped_gray` | صورة | تدرج رمادي للورقة المصححة |
| `warped_denoised` | صورة | الورقة المصححة بعد تقليل الضوضاء |
| `bubble_coordinates` | dict | `{question: {"A": (x, y), "B": ..., "C": ..., "D": ...}}` — مراكز الـ120 دايرة، الأسئلة 1–30 |
| `bubble_boxes` | dict | `{question: {"A": (x, y, w, h), ...}}` — صناديق الـ120 دايرة |
| `question_regions` | dict | `{question: {"row": (x, y, w, h), "options": {...}}}` — 30 منطقة سؤال، كل سؤال 4 اختيارات |
| `coordinates_reliable` | bool | هل الإحداثيات موثوقة (التفاصيل في القسم 7) |
| `status` | نص | `"ok"` أو `"ok_with_warnings"` أو `"table_not_found"` |
| `warnings` | list | رسائل تحذير نصية (فارغة لو كل خطوة نجحت) |
| `table` | tuple أو None | مكان جدول الإجابات `(x, y, w, h)` |
| `table_scale` | tuple | معامل تصغير/تكبير الجدول بالنسبة للـ template |
| `bubble_size` | tuple | `(width, height)` للدايرة بعد التصغير |
| `rotation` | int | الدوران الذي تم تصحيحه: 0 أو 90 أو 180 أو 270 |
| `corners` | ndarray | الزوايا الأربع للورقة في الصورة الأصلية |
| `matrix` | ndarray | مصفوفة التحويل المنظوري |
| `original`, `gray` | صورة | الصورة الأصلية وتدرجها الرمادي |

دوال مساعدة متاحة أيضًا:

```python
from stage2 import draw_result   # ترسم الـ120 دايرة على الورقة المصححة
image = draw_result(result)
```

---

## 6. كيف تستخدم المرحلة الثالثة (Person 3) هذه المخرجات

المرحلة الثالثة لا تحتاج أي تعديل في كودها. المطلوب فقط أن تُغذّى بالورقة **بعد التصحيح** بدل الصورة الأصلية:

```python
from stage2 import process_sheet
from bubble_detection import detect_bubbles
from part3_bubble_detection import recognize_answers

result = process_sheet(image_path)

if result is not None:

    bubbles = detect_bubbles(result["warped_binary"])

    answers = recognize_answers(result["warped_binary"], bubbles)
```

- `result["warped_binary"]` هي الصورة التي كانت تُمرَّر سابقًا باسم `binary` من المرحلة الأولى.
- `result["bubble_boxes"]` جاهزة لو المرحلة الثالثة أرادت استخدام إحداثيات المرحلة الثانية مباشرة بدل إعادة اكتشاف الدواير.
- المرحلة الثانية لا تستدعي أي دالة من المرحلة الثالثة، ولا العكس.

---

## 7. فحص `coordinates_reliable` قبل الاعتماد على الإحداثيات

| القيمة | المعنى |
|---|---|
| `True` | تم اكتشاف حواف الورقة في الصورة، وتم اكتشاف جدول الإجابات داخلها، والإحداثيات مُحوَّلة على الجدول الحقيقي في هذه الصورة |
| `False` | إما أن جدول الإجابات لم يُكتشف (فالإحداثيات هي إحداثيات الـ template كما هي)، أو أن حواف الورقة لم تُكتشف واستُخدمت الصورة كلها كورقة |

**مهم:** القيمة `False` لا تعني أن البرنامج فشل، لكنها تعني أن الإحداثيات **غير مؤكدة**.
لذلك على المرحلة الثالثة:

- لو `coordinates_reliable == True` → يمكن الاعتماد على `bubble_boxes` مباشرة.
- لو `coordinates_reliable == False` → الأفضل أن تكتشف المرحلة الثالثة الدواير بنفسها من `warped_binary` (وهو ما يفعله `detect_bubbles` أصلًا)، أو أن تُظهر للمستخدم تحذيرًا.

```python
if not result["coordinates_reliable"]:
    print("Warning: bubble coordinates are not confirmed for this image")
```

---

## 8. ملاحظات ثابتة

- أبعاد الصورة المصححة: **1024 × 1536**.
- عدد الأسئلة: **30** (1–15 في الجدول الأيسر، 16–30 في الجدول الأيمن).
- عدد الاختيارات: **4** (A / B / C / D).
- عدد الدواير: **120**.
- تغيير تصميم الورقة يتطلب تعديل الثوابت في `config.py` فقط.
