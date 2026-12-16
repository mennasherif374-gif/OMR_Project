# Stage 2 — Sheet Detection & Alignment (OMR Exam Correction)

المرحلة الثانية من مشروع **Automatic Exam Paper Correction System (OMR)**.
تأخذ مخرجات المرحلة الأولى (صورة ورقة الإجابة بعد المعالجة) وتُخرج: الورقة مستقيمة (Bird's-Eye)، ومناطق الأسئلة، وإحداثيات الدوائر الـ120 (30 سؤالًا × A/B/C/D) جاهزة للمرحلة الثالثة.
**لا يحتوي هذا الفولدر على ملفات المراحل 1 أو 3 أو 4** — موجودة في المشروع الأساسي.

---
## 1) وظيفة كل ملف

| الملف | ضروري للدمج؟ | الوظيفة |
|---|---|---|
| `sheet_alignment.py` | **نعم** | كود المرحلة الثانية (الدالة الرئيسية `process_sheet`) |
| `template_layout.py` | **نعم** | ثوابت الـ Template: إحداثيات الدوائر الـ120 وحدود الجداول والمربعات السوداء (يستورده `sheet_alignment.py`) |
| `template_reference.png` | **نعم** | صورة الـ Template المرجعية، يستخدمها `sheet_alignment.py` في خطة SIFT |
| `requirements.txt` | نعم | المكتبات المطلوبة |
| `run_phase2_demo.py` | لا | مثال تشغيل: المرحلة 1 ثم 2 على صورة، مع عرض الصور الوسيطة |
| `test_phase2.py` | لا | الاختبارات الآلية (58 اختبارًا) |
| `phase1_locator.py` | لا | يجد مجلد المرحلة 1 لأجل `run_phase2_demo.py` و`test_phase2.py` فقط |
| `calibrate_template.py` | لا | يولّد `template_layout.py` من `answer.png` (يُستخدم فقط لو تغير تصميم الورقة) |
| `real_samples/` | لا | ورقة حقيقية مظللة (بعد تصحيح المرحلة 2) يستخدمها اختبار رقم 21 |
| `sample_images/` | لا | 13 صورة تجربة (10 يجب أن تنجح و3 `reject_*` يجب أن تُرفض) — مولَّدة بالكمبيوتر |

للدمج تكفي **ثلاثة ملفات**: `sheet_alignment.py` + `template_layout.py` + `template_reference.png`.

## 2) Dependencies
```
pip install -r requirements.txt
```
- `opencv-python` (يلزم 4.4 أو أحدث لوجود SIFT؛ تم الاختبار على 5.0)
- `numpy`
- `matplotlib` (اختياري، لعرض الصور فقط)
- Python 3 (تم الاختبار على 3.13)

## 3) التركيب والربط
**أ) الدمج داخل كود المشروع:** انسخي الملفات الثلاثة إلى نفس المجلد الذي فيه `preprocessing.py` (مجلد `answer_sheets/`)، ثم:
```python
from preprocessing import preprocess_image                       # المرحلة 1
from sheet_alignment import process_sheet, SheetDetectionError   # المرحلة 2

original, gray, denoised, binary = preprocess_image(image_path)  # المرحلة 1
try:
    result = process_sheet(original, gray, denoised, binary)     # المرحلة 2
except SheetDetectionError as e:
    print(e)                      # رسالة واضحة، ولا تُرجَع نتيجة خاطئة أبدًا
```
**ب) تشغيل الفولدر كما هو للتجربة:** ضعي `Stage2_Sheet_Detection` بجانب `answer_sheets` (في جذر المشروع)، ثم من داخله:
```
python test_phase2.py                                  # الاختبارات (تحتاج preprocessing.py و answer.png و answer_filled.png من المشروع)
python run_phase2_demo.py path/to/photo.jpg            # تجربة صورة (أضيفي --no-show لحفظ الصور فقط)
```
(رسائل الخطأ في `phase1_locator.py` تذكر اسم الفولدر القديم `OMR_Phase2`، والمقصود هو هذا الفولدر.)

## 4) Input / Output
**Input:** القيم الأربع التي تُرجعها `preprocess_image(path)` في المرحلة 1 بنفس الترتيب:
`original` (BGR, uint8) · `gray` (uint8) · `denoised` (uint8) · `binary` (uint8، قيمه 0/255 فقط). الأربع بنفس الأبعاد.

**Output:** كائن `Phase2Result`:

| الحقل | المحتوى |
|---|---|
| `warped_original`, `warped_gray`, `warped_denoised` | الورقة مستقيمة، دائمًا **1024×1536** |
| `warped_binary` | `binary` القادم من المرحلة 1 بعد التصحيح كما هو |
| `warped_binary_sheet` | **أبيض/أسود محسوب على الورقة المصححة نفسها** (0 = حبر، 255 = ورق). الأنسب لقراءة التظليل في الصور الحقيقية |
| `bubble_coordinates` | `{سؤال: {"A": (x, y), "B": ..., "C": ..., "D": ...}}` مراكز الدوائر، الأسئلة 1–30 |
| `bubble_boxes` | `{سؤال: {"A": (x, y, w, h), ...}}` (الحجم 37×37) |
| `question_regions` | `{سؤال: {"row", "number", "options"}}` كلها `(x, y, w, h)` |
| `table_regions` | `left_table, right_table, left_answers, right_answers, answer_area` |
| `matrix`, `inverse_matrix`, `corners` | التحويل (صورة ← Canvas) وزوايا الورقة في الصورة الأصلية |
| `method`, `alignment_score`, `bubble_ring_score`, `refined`, `elastic`, `warnings`, `debug` | معلومات تشخيصية |

الأسئلة 1–15 في الجدول الأيسر و16–30 في الأيمن.

## 5) الدوال الأساسية
| الدالة | الاستخدام |
|---|---|
| `process_sheet(original, gray, denoised, binary, verbose=True)` → `Phase2Result` | **نقطة الدخول.** ترفع `SheetDetectionError` إذا لم تُكتشف الورقة، أو كانت مقصوصة، أو لم تتطابق الدوائر مع الـ Template |
| `result.get_bubble(question, option)` → `(x, y)` | مركز دائرة، مثال `get_bubble(5, "C")` |
| `result.get_bubble_box(question, option)` → `(x, y, w, h)` | صندوق دائرة |
| `result.get_question_bubbles(question)` → `[A, B, C, D]` | الصناديق الأربعة لسؤال |
| `result.all_boxes()` → قائمة 120 `(x, y, w, h)` مرتبة بـ `(y, x)` | بنفس صيغة قائمة الدوائر في المرحلة 3 |
| `binarize_warped_sheet(warped_gray)` → uint8 | تُستدعى داخل `process_sheet` وتنتج `warped_binary_sheet` |
| `check_phase1_output(...)`, `order_corners(pts)`, `validate_corner_order(corners, image_shape)` | التحقق من مدخلات المرحلة 1 وترتيب الزوايا |
| `save_debug_images(result, out_dir, prefix="phase2")`, `show_debug(result)` | حفظ/عرض الصور الوسيطة |
| `SheetDetectionError` | استثناء فشل الاكتشاف (الخاصية `attempts` تحتوي سبب رفض كل خطة) |

**كيف تجد الورقة:** أكبر Contour رباعي ← المربعات السوداء على الحافتين ← تسجيل SIFT مع الـ Template. لا يُقبل أي مرشح إلا بعد التحقق: تطابق الدوائر الـ120، وعدم خروج أي جزء من الورقة عن الصورة. وإن كانت الورقة غير مسطحة (`result.elastic == True`) يُطبَّق تصحيح ناعم، وعندها تصف `matrix`/`corners` الجزء المنظوري فقط.

## 6) الربط بالمرحلة الثالثة
```python
binary = result.warped_binary_sheet          # أو result.warped_gray
x, y   = result.get_bubble(5, "C")
x, y, w, h = result.get_bubble_box(5, "C")
roi = binary[y:y+h, x:x+w]                   # للعدّ داخل الدائرة (شغل المرحلة 3)

boxes = result.all_boxes()                   # 120 صندوقًا
answers = recognize_answers(binary, boxes)   # دالة المرحلة 3 في مشروعكم (من answer_recognition.py)
```
تم التحقق قبل التسليم من أن `recognize_answers(result.warped_binary_sheet, result.all_boxes())` في الملف الموجود بمشروعكم تقرأ هذه المخرجات وتُرجع 30 إجابة (وسؤال بتظليل مزدوج رجع `'Multiple'`). هذا التحقق على ورقة حقيقية واحدة.

## 7) الاختبار وحدوده
- `python test_phase2.py` ← **58/58 ناجح** وقت التجميع (صور مائلة/منظورية/مقلوبة/مطبوعة على A4/ورقة غير مسطحة/تظليل فاتح + حالات رفض + ورقة حقيقية واحدة مظللة).
- **ما اتجرّب:** صورة حقيقية واحدة فقط مصوَّرة بالموبايل؛ الباقي صور مولَّدة بالكمبيوتر.
- Template واحد فقط (30 سؤالًا، عمودان، A–D). لتصميم آخر أعيدي `calibrate_template.py`.
- ثوابت `warped_binary_sheet` (`BINARY_INK_RATIO`, `BINARY_CLOSE` في `sheet_alignment.py`) مضبوطة على تلك الورقة وقد تحتاج تعديلًا مع ورق أو قلم مختلف.
- لا يعالج الورقة المثنية أو الانعكاس الضوئي الشديد.
