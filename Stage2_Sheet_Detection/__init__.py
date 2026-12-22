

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
