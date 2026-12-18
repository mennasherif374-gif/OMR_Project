"""
config.py
All the fixed values of the answer sheet template.
Change the numbers here only if the answer sheet design changes.
"""


import cv2
import numpy as np


# The answer sheet template is 1024 x 1536 pixels
CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 1536

# The size of one bubble in the template (same size used in Stage 3)
BUBBLE_SIZE = 37

# Positions of the bubbles in the template
ROW_START_Y = 510.5
ROW_STEP_Y = 59.7
LEFT_COLUMNS_X = [219.5, 300.8, 382.0, 463.0]
RIGHT_COLUMNS_X = [657.8, 739.0, 820.0, 901.0]
OPTIONS = ["A", "B", "C", "D"]

# The dark header line of the answer tables in the template
HEADER_TOP = 417
HEADER_BOTTOM = 480

# The area of the answer tables inside the template
TABLE_X = 79.5
TABLE_Y = 417.0
TABLE_WIDTH = 866.0
TABLE_HEIGHT = 960.0

# The shape of the answer sheet (1024 / 1536)
SHEET_RATIO = CANVAS_WIDTH / CANVAS_HEIGHT
SHEET_RATIO_TOLERANCE = 0.12
