"""
Stage 2 - Sheet Detection and Alignment.

This file lets other files import the Stage 2 functions.
It adds this folder to the Python path, so the imports below work
whether the folder is used as a folder or as a package.

The next stage only needs:

    from stage2 import process_sheet
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import CANVAS_WIDTH, CANVAS_HEIGHT, BUBBLE_SIZE, OPTIONS

from sheet_detection import order_corners, find_sheet_corners
from sheet_alignment import align_sheet, align_and_orient, binarize, is_upside_down
from bubble_coordinates import (
    get_bubble_coordinates,
    get_bubble_boxes,
    find_answer_table,
    map_coordinates,
    get_question_regions
)
from stage2 import process_sheet, draw_result
