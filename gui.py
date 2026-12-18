# -*- coding: utf-8 -*-
"""
OMR Exam Correction System - GUI
================================
Run:
    py -3.13 gui.py
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

# ---------------------------------------------------------------------------
# Team stage paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

for folder in (
    os.path.join(ROOT, "Stage2_Sheet_Detection"),
    os.path.join(ROOT, "answer_sheets"),
    ROOT,
):
    if folder not in sys.path:
        sys.path.insert(0, folder)

from stage2 import process_sheet                       # Stage 2
from bubble_detection import detect_bubbles            # Stage 3
from part3_bubble_detection import read_sheet, LowConfidenceError
import grading                                          # Stage 4


# ---------------------------------------------------------------------------
# Palette 
# ---------------------------------------------------------------------------
NAVY = "#173B57"
ORANGE = "#E58A35"
ORANGE_DARK = "#CC7A2B"
BG = "#F3F6FA"
WHITE = "#FFFFFF"
INK = "#263445"
MUTED = "#718096"
LINE = "#DCE4EC"
HEAD_BG = "#E8EEF5"
ROW_LINE = "#EDF1F5"

OK_BG, OK_FG = "#E3F6EB", "#21834D"
BAD_BG, BAD_FG = "#FDE9E7", "#B83A31"
BLANK_BG, BLANK_FG = "#FFF2D9", "#9A6500"

CHOICES = ("A", "B", "C", "D")


# ---------------------------------------------------------------------------
# 1) Integration: from an image path to a full result
# ---------------------------------------------------------------------------
def correct_exam(image_path, answer_key=None):
    """Run every stage and return one dictionary for the interface."""
    answer_key = grading.ANSWER_KEY if answer_key is None else answer_key

    out = {"ok": False, "message": "", "answers": {}, "grade": None,
            "warped": None, "warnings": []}

    # ---- Stage 2: sheet detection and alignment ----
    stage2 = process_sheet(image_path)
    if stage2 is None:
        out["message"] = ("Could not read this image, or no answer sheet "
                            "was found in it.")
        return out

    out["warped"] = stage2["warped"]
    out["warnings"] = list(stage2.get("warnings", []))

    binary = stage2["warped_binary"]

    # ---- Stage 3: bubble detection and answer recognition ----
    bubbles = detect_bubbles(binary)

    try:
        reading = read_sheet(binary, bubbles)
    except LowConfidenceError as exc:
        out["message"] = "This sheet could not be read reliably.\n" + str(exc)
        return out

    
    answers = {}
    for item in reading["answers"]:
        if item["flag"] == "blank":
            continue
        if item["flag"] == "multiple":
            answers[item["question"]] = "Multiple"
        else:
            answers[item["question"]] = item["choice"]

    # ---- Stage 4: grading ----
    out["answers"] = answers
    out["grade"] = grading.grade_exam(answer_key, answers)
    out["ok"] = True
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_page_scroll(root, bg):
    """A canvas that holds the whole page, with one vertical scrollbar."""
    holder = tk.Frame(root, bg=bg)
    holder.pack(fill="both", expand=True)

    canvas = tk.Canvas(holder, bg=bg, highlightthickness=0, bd=0)
    scroll = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)

    page = tk.Frame(canvas, bg=bg)
    window = canvas.create_window((0, 0), window=page, anchor="nw")

    page.bind("<Configure>",
                lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

    def _resize(event):
        width = min(event.width, 1080)
        canvas.itemconfigure(window, width=width)
        canvas.coords(window, max(0, (event.width - width) // 2), 0)

    canvas.bind("<Configure>", _resize)
    canvas.configure(yscrollcommand=scroll.set)

    canvas.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    def _wheel(event):
        canvas.yview_scroll(int(-event.delta / 120), "units")

    canvas.bind_all("<MouseWheel>", _wheel)
    return page


# ---------------------------------------------------------------------------
# 2) The interface
# ---------------------------------------------------------------------------
class OmrApp:
    TOTAL_QUESTIONS = 30

    def __init__(self, root):
        self.root = root
        self.root.title("OMR Exam Correction System")
        self.root.configure(bg=BG)

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        self.root.geometry("%dx%d" % (min(1180, screen_w - 60),
                                        min(820, screen_h - 80)))
        self.root.minsize(900, 600)

        self.photo = None
        self.current_pil = None
        self.key_vars = {}
        self.student_vars = {}

        self._build_styles()
        self.page = make_page_scroll(self.root, BG)
        self._build_header()
        self._build_page()
        self.reset_view()

    # -----------------------------------------------------------------------
    def _build_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"),
                        foreground=WHITE, background=ORANGE,
                        borderwidth=0, focusthickness=0, padding=(18, 9))
        style.map("Primary.TButton",
                    background=[("active", ORANGE_DARK), ("disabled", "#E8C49B")])

        style.configure("Secondary.TButton", font=("Segoe UI", 10, "bold"),
                        foreground=NAVY, background="#DCE6EF",
                        borderwidth=0, focusthickness=0, padding=(18, 9))
        style.map("Secondary.TButton", background=[("active", "#CBD9E6")])

        style.configure("Light.TButton", font=("Segoe UI", 10),
                        foreground="#526477", background=WHITE,
                        borderwidth=1, relief="solid", padding=(18, 9))
        style.map("Light.TButton", background=[("active", "#F0F4F8")])

        style.configure("Omr.TCombobox", padding=4, arrowsize=12)

    # -----------------------------------------------------------------------
    def _build_header(self):
        header = tk.Frame(self.page, bg=NAVY)
        header.pack(fill="x")

        tk.Label(header, text="OMR EXAM CORRECTION SYSTEM",
                    font=("Segoe UI", 19, "bold"), bg=NAVY, fg=WHITE
                    ).pack(pady=(18, 3))
        tk.Label(header, text="Answer Evaluation & Grading",
                    font=("Segoe UI", 10), bg=NAVY, fg="#D7E7F3").pack(pady=(0, 18))

    # -----------------------------------------------------------------------
    def _build_page(self):
        page = tk.Frame(self.page, bg=BG)
        page.pack(fill="both", expand=True, padx=30, pady=16)

        # ---- intro row ----
        intro = tk.Frame(page, bg=BG)
        intro.pack(fill="x")

        left = tk.Frame(intro, bg=BG)
        left.pack(side="left", anchor="w")
        tk.Label(left, text="Exam Answer Evaluation", font=("Segoe UI", 15, "bold"),
                    bg=BG, fg=NAVY).pack(anchor="w")
        tk.Label(left, text="Choose the answer key and the student's answers, "
                            "then correct the exam.",
                    font=("Segoe UI", 9), bg=BG, fg=MUTED).pack(anchor="w")

        tk.Label(intro, text="Prototype · %d Questions" % self.TOTAL_QUESTIONS,
                    font=("Segoe UI", 9), bg=BG, fg=MUTED).pack(side="right")

        # ---- input card ----
        card = tk.Frame(page, bg=WHITE, highlightbackground=LINE,
                        highlightthickness=1)
        card.pack(fill="x", pady=(12, 0))

        head = tk.Frame(card, bg=HEAD_BG)
        head.pack(fill="x")
        for index, text in enumerate(("Question", "Correct Answer",
                                        "Student Answer")):
            head.grid_columnconfigure(index, weight=1, uniform="in")
            tk.Label(head, text=text, font=("Segoe UI", 9, "bold"),
                        bg=HEAD_BG, fg=INK, pady=9).grid(
                row=0, column=index, sticky="nsew")

        self.input_area = tk.Frame(card, bg=WHITE)
        self.input_area.pack(fill="x")
        self._build_input_rows()

        # ---- actions ----
        actions = tk.Frame(page, bg=BG)
        actions.pack(fill="x", pady=(12, 0))

        ttk.Button(actions, text="Upload Image", style="Primary.TButton",
                    command=self.upload_image).pack(side="left")
        ttk.Button(actions, text="Process & Correct", style="Secondary.TButton",
                    command=self.grade_from_table).pack(side="left", padx=10)
        ttk.Button(actions, text="Load Sample", style="Light.TButton",
                    command=self.load_sample).pack(side="left")
        ttk.Button(actions, text="Clear", style="Light.TButton",
                    command=self.clear_all).pack(side="left", padx=10)

        self.file_label = tk.Label(actions, text="No image loaded",
                                    font=("Segoe UI", 9), bg=BG, fg=MUTED)
        self.file_label.pack(side="right")

        # ---- counters ----
        tk.Label(page, text="Correction Results", font=("Segoe UI", 15, "bold"),
                    bg=BG, fg=NAVY).pack(anchor="w", pady=(18, 8))

        stats = tk.Frame(page, bg=BG)
        stats.pack(fill="x")

        self.stat_labels = {}
        for index, (key, title, colour) in enumerate((
                ("total", "TOTAL QUESTIONS", NAVY),
                ("correct", "CORRECT", OK_FG),
                ("wrong", "WRONG", BAD_FG),
                ("unanswered", "UNANSWERED", BLANK_FG))):
            box = tk.Frame(stats, bg=WHITE, highlightbackground=LINE,
                            highlightthickness=1)
            box.grid(row=0, column=index, sticky="nsew",
                        padx=(0 if index == 0 else 12, 0))
            stats.columnconfigure(index, weight=1)

            tk.Label(box, text=title, font=("Segoe UI", 8, "bold"),
                        bg=WHITE, fg=MUTED).pack(pady=(11, 2))
            value = tk.Label(box, text="—", font=("Segoe UI", 20, "bold"),
                                bg=WHITE, fg=colour)
            value.pack(pady=(0, 11))
            self.stat_labels[key] = value

        # ---- results card ----
        results = tk.Frame(page, bg=WHITE, highlightbackground=LINE,
                            highlightthickness=1)
        results.pack(fill="x", pady=(14, 0))

        rhead = tk.Frame(results, bg=HEAD_BG)
        rhead.pack(fill="x")
        for index, text in enumerate(("Question", "Correct Answer",
                                        "Student Answer", "Result")):
            rhead.grid_columnconfigure(index, weight=1, uniform="re")
            tk.Label(rhead, text=text, font=("Segoe UI", 9, "bold"),
                        bg=HEAD_BG, fg=INK, pady=9).grid(
                row=0, column=index, sticky="nsew")

        self.results_area = tk.Frame(results, bg=WHITE)
        self.results_area.pack(fill="x")
        self._build_results_placeholder()

        # ---- grade bar ----
        bar = tk.Frame(page, bg=NAVY)
        bar.pack(fill="x", pady=(14, 0))

        self.grade_label = tk.Label(
            bar, text="Final Grade: — / %d    |    Percentage: —" % self.TOTAL_QUESTIONS,
            font=("Segoe UI", 13, "bold"), bg=NAVY, fg=WHITE)
        self.grade_label.pack(pady=13)

        # ---- note ----
        self.note = tk.Label(
            page, text="Student answers are read from the sheet by Stage 3; "
                        "you can also change them by hand before correcting.",
            font=("Segoe UI", 8), bg=BG, fg=MUTED, anchor="w")
        self.note.pack(fill="x", pady=(10, 0))

    # -----------------------------------------------------------------------
    def _build_input_rows(self):
        for child in self.input_area.winfo_children():
            child.destroy()

        self.key_vars = {}
        self.student_vars = {}

        for number in range(1, self.TOTAL_QUESTIONS + 1):
            row = tk.Frame(self.input_area, bg=WHITE)
            row.pack(fill="x")
            tk.Frame(row, bg=ROW_LINE, height=1).pack(fill="x")

            body = tk.Frame(row, bg=WHITE)
            body.pack(fill="x", pady=5)
            for index in range(3):
                body.grid_columnconfigure(index, weight=1, uniform="in")

            tk.Label(body, text="Question %d" % number, font=("Segoe UI", 9),
                        bg=WHITE, fg=INK).grid(row=0, column=0, sticky="nsew")

            key_var = tk.StringVar(value="")
            ttk.Combobox(body, textvariable=key_var, values=[""] + list(CHOICES),
                            state="readonly", width=14, style="Omr.TCombobox"
                            ).grid(row=0, column=1)
            self.key_vars[number] = key_var

            student_var = tk.StringVar(value="")
            ttk.Combobox(body, textvariable=student_var,
                            values=[""] + list(CHOICES),
                            state="readonly", width=14, style="Omr.TCombobox"
                            ).grid(row=0, column=2)
            self.student_vars[number] = student_var

    # -----------------------------------------------------------------------
    def _build_results_placeholder(self):
        for child in self.results_area.winfo_children():
            child.destroy()
        tk.Label(self.results_area,
                    text="Your correction results will appear here.",
                    font=("Segoe UI", 9), bg=WHITE, fg=MUTED,
                    pady=24).pack()

    # -----------------------------------------------------------------------
    def _render_results(self, details):
        for child in self.results_area.winfo_children():
            child.destroy()

        for item in details:
            row = tk.Frame(self.results_area, bg=WHITE)
            row.pack(fill="x")
            tk.Frame(row, bg=ROW_LINE, height=1).pack(fill="x")

            body = tk.Frame(row, bg=WHITE)
            body.pack(fill="x", pady=5)
            for index in range(4):
                body.grid_columnconfigure(index, weight=1, uniform="re")

            student = item["student_answer"]
            student = "—" if student in (None, "") else str(student)

            tk.Label(body, text="Question %d" % item["question"],
                        font=("Segoe UI", 9), bg=WHITE, fg=INK
                        ).grid(row=0, column=0, sticky="nsew")
            tk.Label(body, text=item["correct_answer"], font=("Segoe UI", 9),
                        bg=WHITE, fg=INK).grid(row=0, column=1, sticky="nsew")
            tk.Label(body, text=student, font=("Segoe UI", 9),
                        bg=WHITE, fg=INK).grid(row=0, column=2, sticky="nsew")

            status = item["status"]
            if status == "Correct":
                bg, fg = OK_BG, OK_FG
            elif status == "Wrong":
                bg, fg = BAD_BG, BAD_FG
            else:
                bg, fg = BLANK_BG, BLANK_FG

            tk.Label(body, text=" %s " % status, font=("Segoe UI", 8, "bold"),
                        bg=bg, fg=fg, padx=8, pady=2
                        ).grid(row=0, column=3)

    # -----------------------------------------------------------------------
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Choose the answer sheet image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"),
                        ("All files", "*.*")])
        if not path:
            return

        self.file_label.config(text=os.path.basename(path))
        self.note.config(text="Reading the sheet...")
        self.root.update_idletasks()

        result = correct_exam(path)

        if not result["ok"]:
            self.note.config(
                text="Student answers are read from the sheet by Stage 3; "
                        "you can also change them by hand before correcting.")
            messagebox.showwarning("Could not correct this sheet",
                                    result["message"])
            return

        for number, var in self.key_vars.items():
            var.set(grading.ANSWER_KEY.get(number, ""))

        for number, var in self.student_vars.items():
            answer = result["answers"].get(number, "")
            if answer in CHOICES:
                var.set(answer)
            else:
                var.set("")

        self.grade_from_table()

        warnings = [w for w in result["warnings"] if w]
        self.note.config(
            text=("Answers read from the sheet." if not warnings
                    else "Answers read from the sheet. Note: " + warnings[0]))

    # -----------------------------------------------------------------------
    def reset_view(self):
        for var in self.key_vars.values():
            var.set("")
        for var in self.student_vars.values():
            var.set("")

        for label in self.stat_labels.values():
            label.config(text="—")

        self.grade_label.config(
            text="Final Grade: — / %d    |    Percentage: —" % self.TOTAL_QUESTIONS)
        self._build_results_placeholder()
        self.file_label.config(text="No image loaded")
        self.note.config(
            text="Upload an answer sheet to read it, or press Load Sample "
                    "to try the interface with the sample answers.")

    # -----------------------------------------------------------------------
    def grade_from_table(self):
        answer_key = {number: var.get() for number, var in self.key_vars.items()}

        if not all(answer_key.values()):
            self.note.config(
                text="Set the correct answer for every question first, or "
                        "upload a sheet so the key is filled in automatically.")
            return

        student_answers = {}
        for number, var in self.student_vars.items():
            value = var.get()
            if value:
                student_answers[number] = value

        grade = grading.grade_exam(answer_key, student_answers)

        self.stat_labels["total"].config(text=str(grade["total"]))
        self.stat_labels["correct"].config(text=str(grade["correct"]))
        self.stat_labels["wrong"].config(text=str(grade["wrong"]))
        self.stat_labels["unanswered"].config(text=str(grade["unanswered"]))

        self.grade_label.config(
            text="Final Grade: %d / %d    |    Percentage: %.1f%%" % (
                grade["score"], grade["total"], grade["percentage"]))

        self._render_results(grade["details"])

    # -----------------------------------------------------------------------
    def load_sample(self):
        for number, var in self.key_vars.items():
            var.set(grading.ANSWER_KEY.get(number, ""))

        sample = grading.STUDENT_ANSWERS
        for number, var in self.student_vars.items():
            var.set(sample.get(number, ""))

        self.file_label.config(text="Sample answers")
        self.grade_from_table()
        self.note.config(
            text="Sample answers loaded. Use Upload Image to read a real sheet.")

    # -----------------------------------------------------------------------
    def clear_all(self):
        self.reset_view()


def main():
    root = tk.Tk()
    OmrApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
