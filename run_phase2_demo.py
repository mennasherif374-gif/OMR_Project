"""
run_phase2_demo.py  --  runs Phase 1 then Phase 2 on one image and shows/saves the results.
Also shows the exact calling pattern to copy into the team's main.py.

    python run_phase2_demo.py path/to/photo.jpg            # shows the plots
    python run_phase2_demo.py path/to/photo.jpg --no-show  # only saves images to phase2_output/
"""
import argparse
import os
import sys

import phase1_locator

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--phase1-dir", default=None)
ap.add_argument("--no-show", action="store_true")
args = ap.parse_args()
phase1_locator.setup_paths(args.phase1_dir)

from preprocessing import preprocess_image                       # Phase 1 (unchanged)
from sheet_alignment import process_sheet, SheetDetectionError   # Phase 2
from sheet_alignment import save_debug_images, show_debug

# ---------------- this is the part to copy into main.py ----------------
original, gray, denoised, binary = preprocess_image(args.image)   # Phase 1
try:
    result = process_sheet(original, gray, denoised, binary)      # Phase 2
except SheetDetectionError as e:
    print(e)                                                      # clear message, no wrong result
    sys.exit(1)

# For Phase 3:
#   result.warped_binary_sheet (recommended) / result.warped_binary / result.warped_gray / result.warped_original   (1024x1536)
#   result.bubble_coordinates[q]["A"]  -> (x, y) centre        q = 1..30
#   result.bubble_boxes[q]["A"]        -> (x, y, w, h)
#   result.all_boxes()                 -> flat list of 120 (x, y, w, h) like Phase 1 detect_bubbles()
# -------------------------------------------------------------------------

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase2_output")
save_debug_images(result, out)
print("Debug images saved in:", out)
print("Q1 A centre:", result.get_bubble(1, "A"), "| Q30 D box:", result.get_bubble_box(30, "D"))
if not args.no_show:
    show_debug(result)
