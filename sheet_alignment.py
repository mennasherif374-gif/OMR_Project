"""
sheet_alignment.py  --  PHASE 2: Answer-Sheet Detection & Alignment
====================================================================

Project : Automatic Exam Paper Correction System (OMR)  -  Digital Image Processing
Scope   : ONLY Phase 2.  This file does NOT do preprocessing (Phase 1), bubble
          detection / fill measurement (Phase 3), grading (Phase 4) or GUI (Phase 5).

INPUT  (exactly what Phase 1 `preprocess_image(path)` returns, in the same order)
    original  : BGR uint8  (H, W, 3)
    gray      : uint8      (H, W)
    denoised  : uint8      (H, W)      (median-blurred gray)
    binary    : uint8      (H, W)      values {0, 255}   (Otsu)

OUTPUT  -> `Phase2Result`  (see class below), the important members being
    warped_original / warped_gray / warped_denoised / warped_binary / warped_binary_sheet
                       : the sheet seen from above, ALWAYS 1024 x 1536 (template size)
    bubble_coordinates : {question: {"A": (x, y), "B": ..., "C": ..., "D": ...}}   (centres)
    bubble_boxes       : {question: {"A": (x, y, w, h), ...}}  (same format as Phase 1 boxes)
    question_regions   : {question: {"row":..., "number":..., "options":...}}  (x, y, w, h)
    table_regions      : left / right table and answer-area rectangles

How the sheet is found (a candidate is accepted ONLY if it passes verification)
    1. largest 4-corner contour of the Phase-1 binary image  (white paper on dark background)
    2. same on the inverted binary image                      (dark paper / light background)
    3. largest 4-corner contour of the Canny edges            (when Otsu merges paper + table)
    4. fallback: the black alignment squares along the sheet edges
    5. last resort (real photos with glare / faint edge squares): SIFT registration of the photo
       with `template_reference.png`
    If the sheet is not perfectly flat (curl, uneven printing) a smooth non-rigid correction fitted
    on the printed bubble rings is applied on top (`Phase2Result.elastic`), only when it measurably helps.
    Verification = after warping, the alignment marks must appear exactly where the template
    has them, and the warp must not cut any part of the paper (all 4 corners inside the photo).
    If nothing passes, `SheetDetectionError` is raised with a clear message
    (no wrong result is ever returned silently).
"""

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

import template_layout as T

__all__ = [
    "binarize_warped_sheet",
    "SheetDetectionError", "Phase2Result", "process_sheet",
    "check_phase1_output", "order_corners", "validate_corner_order",
    "save_debug_images", "show_debug",
]

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
CANVAS_W, CANVAS_H = T.CANVAS_W, T.CANVAS_H           # 1024 x 1536
# Canvas corners in the order  top-left, top-right, bottom-right, bottom-left
DST_CORNERS = np.array([[0, 0], [CANVAS_W - 1, 0],
                        [CANVAS_W - 1, CANVAS_H - 1], [0, CANVAS_H - 1]], np.float32)

MIN_PAPER_AREA_RATIO = 0.10     # paper must cover >= 10 % of the photo
PAD = 10                        # black border added before findContours (see _contour_candidates)
MARKER_SCORE_MIN = 0.55         # minimum alignment-mark score (1.0 = perfect, 0 = random)
RING_SCORE_MIN = 0.60           # minimum bubble-ring score: checks the INTERIOR of the sheet too
COVERAGE_MIN = 0.995            # >= 99.5 % of the canvas must come from real photo pixels
MAX_CANDIDATES_PER_SOURCE = 4

# Feature-matching (SIFT) registration against the template: last-resort strategy for real photos
FEATURE_MAX_SIDE = 1800         # photos larger than this are shrunk for matching only
FEATURE_MIN_INLIERS = 40        # minimum consistent matches for a homography to be believed
_TEMPLATE_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "template_reference.png")


class SheetDetectionError(Exception):
    """Raised when the answer sheet cannot be located / aligned reliably."""

    def __init__(self, message, attempts=None):
        super().__init__(message)
        self.attempts = attempts or []


# ----------------------------------------------------------------------------
# Output container
# ----------------------------------------------------------------------------
@dataclass
class Phase2Result:
    # --- aligned images (all CANVAS_W x CANVAS_H) ---
    warped_original: np.ndarray
    warped_gray: np.ndarray
    warped_denoised: np.ndarray
    warped_binary: np.ndarray            # {0,255}: Phase 1's binary, warped (can be weak on real photos)
    warped_binary_sheet: np.ndarray      # {0,255}: binary computed on the straightened sheet (recommended)
    # --- geometry ---
    matrix: np.ndarray                   # 3x3, photo pixels  -> canvas pixels
    inverse_matrix: np.ndarray           # 3x3, canvas pixels -> photo pixels
    corners: np.ndarray                  # (4,2) paper corners in the PHOTO: TL, TR, BR, BL
    # --- layout (template based, canvas coordinates) ---
    bubble_coordinates: dict             # {q: {"A": (x, y), ...}}   centres
    bubble_boxes: dict                   # {q: {"A": (x, y, w, h), ...}}
    question_regions: dict               # {q: {"row": (x,y,w,h), "number": ..., "options": ...}}
    table_regions: dict
    # --- diagnostics ---
    method: str = ""                     # which strategy found the paper
    alignment_score: float = 0.0         # alignment-mark score, 1.0 = perfect
    bubble_ring_score: float = 0.0       # how well the 120 printed rings line up (1.0 = perfect)
    refined: bool = False                # refined with the alignment marks?
    elastic: bool = False                # non-flat paper: smooth non-rigid correction applied
                                         # (then `matrix`/`corners` are only the perspective part)
    warnings: list = field(default_factory=list)
    debug: dict = field(default_factory=dict)

    # ---- convenience accessors for Phase 3 ----
    def get_bubble(self, question, option):
        """Centre (x, y) of bubble `option` ('A'..'D') of `question` (1..30)."""
        return self.bubble_coordinates[question][option.upper()]

    def get_bubble_box(self, question, option):
        """Bounding box (x, y, w, h) of that bubble (same format as Phase 1 boxes)."""
        return self.bubble_boxes[question][option.upper()]

    def get_question_bubbles(self, question):
        """The 4 boxes of one question as a list [A, B, C, D] of (x, y, w, h)."""
        return [self.bubble_boxes[question][o] for o in T.OPTIONS]

    def all_boxes(self):
        """All 120 boxes as ONE flat list [(x,y,w,h), ...] sorted by (y, x) -- the same kind of
        list Phase 1 `detect_bubbles()` returns, so Phase-1/3 helper functions accept it."""
        boxes = [b for q in self.bubble_boxes.values() for b in q.values()]
        return sorted(boxes, key=lambda b: (b[1], b[0]))


# ----------------------------------------------------------------------------
# 0) Input checking (we never assume what Phase 1 gave us - we verify it)
# ----------------------------------------------------------------------------
def check_phase1_output(original, gray, denoised, binary):
    """Validate the 4 images returned by Phase 1 `preprocess_image`.  Raises on problems."""
    if any(x is None for x in (original, gray, denoised, binary)):
        raise SheetDetectionError(
            "Phase 1 returned None (the image could not be read). "
            "Check the image path before calling Phase 2.")
    for name, img in (("original", original), ("gray", gray),
                      ("denoised", denoised), ("binary", binary)):
        if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
            raise ValueError(f"Phase 2: '{name}' must be a uint8 numpy array.")
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("Phase 2: 'original' must be a 3-channel BGR image.")
    for name, img in (("gray", gray), ("denoised", denoised), ("binary", binary)):
        if img.ndim != 2:
            raise ValueError(f"Phase 2: '{name}' must be single-channel.")
    h, w = original.shape[:2]
    if not (gray.shape == denoised.shape == binary.shape == (h, w)):
        raise ValueError("Phase 2: the 4 images from Phase 1 do not have the same size.")
    if not set(np.unique(binary).tolist()) <= {0, 255}:
        raise ValueError("Phase 2: 'binary' is not a 0/255 image - is it really Phase 1's output?")
    if min(h, w) < 300:
        raise SheetDetectionError(f"Image is too small ({w}x{h}) to detect the sheet reliably.")


# ----------------------------------------------------------------------------
# 1) Corner helpers
# ----------------------------------------------------------------------------
def order_corners(pts):
    """Order 4 points clockwise (on screen), starting from the top-left-most one.
    Returns [TL, TR, BR, BL] for an upright sheet (a rotated sheet is just a cyclic shift;
    `_align_with_quad` tries all 4 shifts and keeps the right one)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                          # increasing angle = clockwise (y points down)
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -start, axis=0)


def validate_corner_order(corners, image_shape):
    """Check that 4 ordered corners form a sane convex, clockwise quadrilateral that looks like
    a sheet of paper.  Returns (ok: bool, reason: str)."""
    p = np.asarray(corners, np.float32).reshape(4, 2)
    h, w = image_shape[:2]
    sides = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
    if min(sides) < 0.1 * min(h, w):
        return False, "a side of the quadrilateral is too short"
    # convex + clockwise: all cross products have the same (positive) sign
    cross = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    if not all(v > 0 for v in cross):
        return False, "corners are not convex / not in clockwise order"
    # interior angles close to 90 degrees (perspective allows some deviation)
    for i in range(4):
        a, b, c = p[i - 1], p[i], p[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if not 45 <= ang <= 135:
            return False, f"corner angle {ang:.0f} deg is not paper-like"
    # opposite sides must be of similar length, and the aspect must look like the template (1.5)
    if not (0.4 < sides[0] / sides[2] < 2.5 and 0.4 < sides[1] / sides[3] < 2.5):
        return False, "opposite sides are very different in length"
    pair_a = (sides[0] + sides[2]) / 2            # top/bottom pair
    pair_b = (sides[1] + sides[3]) / 2            # left/right pair
    aspect = max(pair_a, pair_b) / min(pair_a, pair_b)
    if not 1.1 <= aspect <= 2.3:
        return False, f"aspect ratio {aspect:.2f} does not look like the answer sheet (~1.5)"
    return True, "ok"


# ----------------------------------------------------------------------------
# 2) Candidate quadrilaterals (paper outline)
# ----------------------------------------------------------------------------
def _approx_quad(contour):
    """Reduce a contour to 4 corners using its convex hull + increasing epsilon."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) < 4:
            break
    return None


def _refine_quad_by_lines(quad, pts):
    """Sub-pixel corner refinement: fit a straight line to the contour points of every side and
    intersect neighbouring lines.  Falls back to the original corners if anything looks wrong."""
    lines, lengths = [], []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = b - a
        length = float(np.linalg.norm(d))
        u = d / length
        n = np.array([-u[1], u[0]], np.float32)
        rel = pts - a
        t = rel @ u / length
        dist = np.abs(rel @ n)
        sel = pts[(t > 0.1) & (t < 0.9) & (dist < max(4.0, 0.02 * length))]
        if len(sel) < 8:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
        lengths.append(length)
    new = []
    for i in range(4):
        p, d = lines[i - 1]          # previous side
        q, e = lines[i]              # this side  -> their intersection is corner i
        A = np.array([d, -e]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        t = np.linalg.solve(A, q - p)
        new.append(p + t[0] * d)
    new = np.array(new, np.float32)
    if np.max(np.linalg.norm(new - quad, axis=1)) > 0.05 * max(lengths):
        return quad
    return new


def _contour_candidates(mask, label, image_shape):
    """Largest 4-corner contours of a mask in which the PAPER is white.
    A black border (PAD px) is added first: if the sheet touches the image border (e.g. a scan),
    its contour would otherwise be 'swallowed' by the image frame and lose its real corners."""
    h, w = image_shape[:2]
    k = max(3, int(0.004 * max(h, w))) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))   # remove thin bridges/noise
    padded = cv2.copyMakeBorder(mask, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)
    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:MAX_CANDIDATES_PER_SOURCE]
    out = []
    for c in cnts:
        if cv2.contourArea(c) < MIN_PAPER_AREA_RATIO * h * w:
            break
        quad = _approx_quad(c)
        if quad is None:
            out.append((label, None, "contour does not reduce to 4 corners"))
            continue
        quad = order_corners(quad - PAD)
        quad = _refine_quad_by_lines(quad, c.reshape(-1, 2).astype(np.float32) - PAD)
        quad = order_corners(quad)
        ok, why = validate_corner_order(quad, image_shape)
        out.append((label, quad if ok else None, "ok" if ok else why))
    if not out:
        out.append((label, None, "no contour large enough to be the paper"))
    return out


def _edge_mask(denoised):
    """Canny edges, thickened and closed so the paper outline becomes one connected blob."""
    h, w = denoised.shape
    med = float(np.median(denoised))
    edges = cv2.Canny(denoised, int(max(0, 0.66 * med)), int(min(255, 1.33 * med)))
    k = max(3, int(0.006 * max(h, w))) | 1
    edges = cv2.dilate(edges, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))


# ----------------------------------------------------------------------------
# 3) Warping + verification with the alignment marks
# ----------------------------------------------------------------------------
def _scale_of(M):
    """Approx. 'source pixels per canvas pixel' of a transform (used to pre-blur before shrinking)."""
    inv = np.linalg.inv(M)
    p = cv2.perspectiveTransform(np.array([[[0, CANVAS_H / 2], [CANVAS_W, CANVAS_H / 2]]], np.float32), inv)[0]
    return float(np.linalg.norm(p[1] - p[0]) / CANVAS_W)


def _prefilter(img, M):
    """When the photo is much larger than the canvas, blur slightly first so thin lines survive."""
    s = _scale_of(M)
    if s > 1.6:
        return cv2.GaussianBlur(img, (0, 0), sigmaX=0.5 * s)
    return img


def _warp(img, M, binary=False, maps=None):
    """Photo -> canvas.  `maps` = optional (map_x, map_y) from `_elastic_maps` (non-flat paper);
    otherwise a plain perspective warp with M."""
    src = _prefilter(img, M)
    if maps is None:
        out = cv2.warpPerspective(src, M, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        out = cv2.remap(src, maps[0], maps[1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if binary:       # a warped binary image is resampled linearly then re-binarised at the midpoint
        out = np.where(out > 127, 255, 0).astype(np.uint8)
    return out


def _coverage(M, src_shape, maps=None):
    """Fraction of canvas pixels that come from INSIDE the photo (1.0 = paper completely visible)."""
    ones = np.full(src_shape[:2], 255, np.uint8)
    if maps is None:
        cov = cv2.warpPerspective(ones, M, (CANVAS_W, CANVAS_H), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        cov = cv2.remap(ones, maps[0], maps[1], cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return float(np.count_nonzero(cov) / cov.size)


_MARK_LEFT = np.array(T.MARKERS_LEFT, np.float32)
_MARK_RIGHT = np.array(T.MARKERS_RIGHT, np.float32)
_MARK_ALL = np.vstack([_MARK_LEFT, _MARK_RIGHT])
_GAPS = np.vstack([(c[:-1] + c[1:]) / 2 for c in (_MARK_LEFT, _MARK_RIGHT)])   # blank spots between marks


def _patch_mean(integral, pts, rx, ry):
    x0 = np.clip(np.round(pts[:, 0] - rx).astype(int), 0, CANVAS_W)
    x1 = np.clip(np.round(pts[:, 0] + rx + 1).astype(int), 0, CANVAS_W)
    y0 = np.clip(np.round(pts[:, 1] - ry).astype(int), 0, CANVAS_H)
    y1 = np.clip(np.round(pts[:, 1] + ry + 1).astype(int), 0, CANVAS_H)
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    s = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return s / area


def _marker_score(warped_binary, tolerant=False):
    """How well the warped image matches the template's edge alignment marks.
    +1 for black exactly on the marks, -1 for black in the blanks between them.
    1.0 = perfect, ~0 = wrong alignment/orientation.  `tolerant` also tries small shifts
    (used only to choose the sheet orientation before the fine refinement)."""
    dark = (warped_binary == 0).astype(np.float32)
    integral = cv2.integral(dark, sdepth=cv2.CV_32F)
    shifts = [(0, 0)] if not tolerant else [(dx, dy) for dx in (-6, 0, 6) for dy in range(-12, 13, 3)]
    best = -1.0
    for dx, dy in shifts:
        off = np.array([dx, dy], np.float32)
        on = _patch_mean(integral, _MARK_ALL + off, 4, 2).mean()
        gap = _patch_mean(integral, _GAPS + off, 4, 2).mean()
        best = max(best, float(on - gap))
    return best


def _detect_marks_in_canvas(warped_binary):
    """Centroids of the dark rectangles near the left/right edges of the warped sheet."""
    ink = (warped_binary == 0).astype(np.uint8) * 255
    strip = np.zeros_like(ink)
    strip[:, :70] = ink[:, :70]
    strip[:, CANVAS_W - 70:] = ink[:, CANVAS_W - 70:]
    cnts, _ = cv2.findContours(strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = []
    for c in cnts:
        a = cv2.contourArea(c)
        if 100 < a < 1500:
            m = cv2.moments(c)
            pts.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
    return np.array(pts, np.float32).reshape(-1, 2)


def _refine_with_marks(binary, M):
    """Fine alignment: compare the detected alignment marks with the template's and correct the
    transform with a RANSAC homography.  Returns (M_new, score) or (M, None) if not possible."""
    for tol in (14.0, 8.0):
        wb = _warp(binary, M, binary=True)
        det = _detect_marks_in_canvas(wb)
        if len(det) < 24:
            return M, None
        d = np.linalg.norm(det[:, None, :] - _MARK_ALL[None, :, :], axis=2)
        nearest = d.argmin(axis=1)
        keep = d[np.arange(len(det)), nearest] < tol
        # one detection per template mark (keep the closest)
        pairs = {}
        for i in np.where(keep)[0]:
            j = int(nearest[i])
            if j not in pairs or d[i, j] < d[pairs[j], j]:
                pairs[j] = i
        if len(pairs) < 24:
            return M, None
        src = np.array([det[i] for i in pairs.values()], np.float32)
        dst = np.array([_MARK_ALL[j] for j in pairs.keys()], np.float32)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
        if H is None or inl.sum() < 0.7 * len(src):
            return M, None
        shift = cv2.perspectiveTransform(DST_CORNERS.reshape(1, -1, 2), H)[0] - DST_CORNERS
        if np.abs(shift).max() > 60:                    # a correction this big means a wrong match
            return M, None
        M = H @ M
    return M, _marker_score(_warp(binary, M, binary=True))


def _scores(binary, gray, M):
    """(alignment-mark score, bubble-ring score) of a candidate transform."""
    marks = _marker_score(_warp(binary, M, binary=True))
    ring = bubble_ring_score(_warp(gray, M), _COORDS)
    return marks, ring


def _align_with_quad(binary, gray, quad):
    """Try the 4 possible orientations of the quad, keep the best, then refine with the marks.
    Returns (M, marks_score, ring_score, refined_flag)."""
    best = None
    for r in range(4):
        src = np.roll(quad, -r, axis=0).astype(np.float32)
        M = cv2.getPerspectiveTransform(src, DST_CORNERS)
        s = _marker_score(_warp(binary, M, binary=True), tolerant=True)
        if best is None or s > best[0]:
            best = (s, M)
    _, M0 = best
    s0, r0 = _scores(binary, gray, M0)
    M1, s1 = _refine_with_marks(binary, M0)
    if s1 is not None:
        s1, r1 = _scores(binary, gray, M1)
        if s1 + r1 >= s0 + r0:             # keep whichever matches the template better overall
            return M1, s1, r1, True
    return M0, s0, r0, False


# ----------------------------------------------------------------------------
# 4) Fallback: detect the sheet from its black alignment squares
# ----------------------------------------------------------------------------
def _find_mark_blobs(binary):
    """Dark, rectangular, small blobs (candidates for the alignment squares)."""
    h, w = binary.shape
    ink = (binary == 0).astype(np.uint8) * 255
    # RETR_LIST (not EXTERNAL): when the paper sits on a DARK background the squares are black
    # islands nested inside the white paper, which itself is nested inside the dark background,
    # so RETR_EXTERNAL would never return them.
    cnts, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    pts, areas = [], []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (1.5e-5 * h * w < a < 1.2e-3 * h * w):
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if min(rw, rh) < 3 or a / (rw * rh) < 0.85 or max(rw, rh) / min(rw, rh) > 3.5:
            continue                                    # circles (0.78) and text are rejected here
        pts.append((cx, cy))
        areas.append(a)
    return np.array(pts, np.float32).reshape(-1, 2), np.array(areas, np.float32)


def _ransac_line(P, tol, rng, min_dist, iters=500):
    best = None
    n = len(P)
    if n < 2:
        return None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = P[j] - P[i]
        L = float(np.hypot(*d))
        if L < min_dist:
            continue
        nrm = np.array([-d[1], d[0]]) / L
        inl = np.where(np.abs((P - P[i]) @ nrm) < tol)[0]
        if best is None or len(inl) > len(best):
            best = inl
    if best is None or len(best) < 3:
        return None
    vx, vy, x0, y0 = cv2.fitLine(P[best], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()      # re-fit
    nrm = np.array([-vy, vx])
    return np.where(np.abs((P - np.array([x0, y0])) @ nrm) < tol)[0]


def _marker_fallback_transforms(binary):
    """Candidate transforms (photo -> canvas) computed ONLY from the alignment squares.
    Uses the end marks of the two edge columns as 4 anchors."""
    h, w = binary.shape
    P, areas = _find_mark_blobs(binary)
    if len(P) < 24:
        return [], f"only {len(P)} alignment-square candidates found"
    diag = float(np.hypot(h, w))
    tol = max(2.5, 0.0025 * diag)
    rng = np.random.default_rng(0)

    first = _ransac_line(P, tol, rng, 0.2 * diag)
    if first is None or len(first) < 12:
        return [], "could not find the first column of alignment squares"
    rest = np.setdiff1d(np.arange(len(P)), first)
    second_rel = _ransac_line(P[rest], tol, rng, 0.2 * diag)
    if second_rel is None or len(second_rel) < 12:
        return [], "could not find the second column of alignment squares"
    second = rest[second_rel]

    sets = []
    for idx in (first, second):
        vx, vy, _, _ = cv2.fitLine(P[idx], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        sets.append([idx, np.array([vx, vy])])
    if np.dot(sets[0][1], sets[1][1]) < 0:
        sets[1][1] = -sets[1][1]
    ends = []
    for idx, u in sets:
        med = float(np.median(areas[idx]))
        idx = idx[(areas[idx] > 0.25 * med) & (areas[idx] < 4.0 * med)]       # drop odd-sized blobs
        order = idx[np.argsort(P[idx] @ u)]
        ends.append((P[order[0]], areas[order[0]], P[order[-1]], areas[order[-1]], med))
    if np.dot(sets[0][1], sets[1][1]) < 0.9:
        return [], "the two columns of alignment squares are not parallel"

    out = []
    (a1, a1a, a2, a2a, amed), (b1, b1a, b2, b2a, bmed) = ends
    # (left_top, left_bottom, right_top, right_bottom, big_bottom?)  for the 4 orientations
    hyps = [(a1, a1a, a2, a2a, amed, b1, b1a, b2, b2a, bmed),
            (a2, a2a, a1, a1a, amed, b2, b2a, b1, b1a, bmed),
            (b1, b1a, b2, b2a, bmed, a1, a1a, a2, a2a, amed),
            (b2, b2a, b1, b1a, bmed, a2, a2a, a1, a1a, amed)]
    for lt, lta, lb, lba, lmed, rt, rta, rb, rba, rmed in hyps:
        if lta > 1.6 * lmed or rta > 1.6 * rmed:        # the TOP end marks are never the big squares
            continue
        src = np.array([lt, rt, rb, lb], np.float32)      # TL, TR, BR, BL in the photo
        cross = [(src[(i + 1) % 4][0] - src[i][0]) * (src[(i + 2) % 4][1] - src[(i + 1) % 4][1])
                 - (src[(i + 1) % 4][1] - src[i][1]) * (src[(i + 2) % 4][0] - src[(i + 1) % 4][0])
                 for i in range(4)]
        if not all(c > 0 for c in cross):                 # mirror image -> impossible for a real photo
            continue
        # The end blobs of each column are the template's first / last marks, but one end mark may
        # be missed (blur, glare).  So also try "one mark further in" for each anchor; the
        # candidates are ranked by how well the other marks line up, and verified later.
        l_bots = [_MARK_LEFT[-1], _MARK_LEFT[-2]] if lba > 1.6 * lmed else [_MARK_LEFT[-2], _MARK_LEFT[-3]]
        r_bots = [_MARK_RIGHT[-1], _MARK_RIGHT[-2]] if rba > 1.6 * rmed else [_MARK_RIGHT[-2], _MARK_RIGHT[-3]]
        for l_top in (_MARK_LEFT[0], _MARK_LEFT[1]):
            for r_top in (_MARK_RIGHT[0], _MARK_RIGHT[1]):
                for l_bot in l_bots:
                    for r_bot in r_bots:
                        dst = np.array([l_top, r_top, r_bot, l_bot], np.float32)
                        out.append(cv2.getPerspectiveTransform(src, dst))
    if not out:
        return [], "alignment squares found but their layout does not match the template"
    out.sort(key=lambda M: -_marker_score(_warp(binary, M, binary=True), tolerant=True))
    return out[:4], "ok"


# ----------------------------------------------------------------------------
# 4b) Last resort: register the photo to the template image with SIFT features
# ----------------------------------------------------------------------------
# Real photos (glare on glass, a printer that makes the edge squares faint, paper margins...)
# can break both the paper outline and the edge squares.  The printed content itself (logo, text,
# numbers, table) is a unique pattern, so matching it against the template gives the transform
# directly.  The result still has to pass the same verification (bubble rings + no cropping).
_feature_cache = {}


def _make_detector():
    return cv2.SIFT_create(nfeatures=5000) if hasattr(cv2, "SIFT_create") else None


def _template_features():
    if "t" not in _feature_cache:
        ref = cv2.imread(_TEMPLATE_REF, cv2.IMREAD_GRAYSCALE)
        det = _make_detector()
        if ref is None or det is None:
            _feature_cache["t"] = None
        else:
            kp, des = det.detectAndCompute(ref, None)
            _feature_cache["t"] = (kp, des)
    return _feature_cache["t"]


def _match_to_template(det, img, kp_t, des_t, thr):
    """Homography img -> template (canvas) from SIFT matches, or (None, n_matches)."""
    kp, des = det.detectAndCompute(img, None)
    if des is None or len(kp) < 20:
        return None, 0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des_t, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < 12:
        return None, len(good)
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([kp_t[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, thr)
    if H is None:
        return None, len(good)
    inl = inl.ravel().astype(bool)
    n = int(inl.sum())
    if n < FEATURE_MIN_INLIERS:
        return None, n
    d = dst[inl]                      # the consistent matches must cover a large part of the sheet
    if np.ptp(d[:, 0]) < 0.5 * CANVAS_W or np.ptp(d[:, 1]) < 0.5 * CANVAS_H:
        return None, n
    return H, n


def _feature_transform(gray):
    """Transform photo -> canvas by SIFT registration.  Returns (M, message)."""
    tf = _template_features()
    if tf is None:
        return None, "template_reference.png missing next to sheet_alignment.py, or OpenCV has no SIFT"
    kp_t, des_t = tf
    det = _make_detector()
    h, w = gray.shape
    f = min(1.0, FEATURE_MAX_SIDE / max(h, w))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    H, n = _match_to_template(det, small, kp_t, des_t, 4.0)
    if H is None:
        return None, f"only {n} consistent feature matches with the template (need {FEATURE_MIN_INLIERS})"
    M = H @ np.diag([f, f, 1.0])
    # second pass on the roughly rectified sheet: same scale as the template -> more precise
    H2, n2 = _match_to_template(det, _warp(gray, M), kp_t, des_t, 3.0)
    if H2 is not None:
        M = H2 @ M
    ok, why = validate_corner_order(_canvas_corners_in_photo(M), gray.shape)
    if not ok:
        return None, f"feature-matching transform is not paper-like ({why})"
    return M, "ok"


# ----------------------------------------------------------------------------
# 4c) Non-flat paper: smooth non-rigid correction on top of the perspective transform
# ----------------------------------------------------------------------------
ELASTIC_TRIGGER = 0.93          # only tried when the bubble-ring score is below this
_POLY_TERMS = lambda p: np.stack([np.ones(len(p)), p[:, 0] / CANVAS_W, p[:, 1] / CANVAS_H,
                                  (p[:, 0] / CANVAS_W) ** 2, p[:, 0] * p[:, 1] / (CANVAS_W * CANVAS_H),
                                  (p[:, 1] / CANVAS_H) ** 2], axis=1)
_RING_HALF = 24                 # half-size of the synthetic ring template (px)
_RING_SEARCH = 20               # how far (px) a printed ring may be from its template position


def _ring_template():
    yy, xx = np.mgrid[-_RING_HALF:_RING_HALF + 1, -_RING_HALF:_RING_HALF + 1].astype(np.float32)
    d = np.hypot(xx, yy)
    return 255.0 * np.clip((np.abs(d - 17.2) - 1.0) / 1.2, 0, 1)      # dark ring on a light background


def _measure_ring_offsets(warped_gray):
    """Where is each printed bubble ring REALLY, relative to its template position?  Locates the 120
    rings by correlating a synthetic ring with the grey image (shape only; it does not look at
    whether a bubble is filled).  Returns (template_points, offsets) for the rings found."""
    tpl = _ring_template()
    g = warped_gray.astype(np.float32)
    pts, offs = [], []
    r = _RING_HALF + _RING_SEARCH
    for opts in _COORDS.values():
        for cx, cy in opts.values():
            x0, y0 = cx - r, cy - r
            if x0 < 0 or y0 < 0 or cx + r + 1 > CANVAS_W or cy + r + 1 > CANVAS_H:
                continue
            win = g[y0:cy + r + 1, x0:cx + r + 1]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx < 0.25:
                continue
            px, py = loc
            dx = dy = 0.0                                   # sub-pixel (parabola) refinement
            if 0 < px < res.shape[1] - 1:
                l, c, rr = res[py, px - 1], res[py, px], res[py, px + 1]
                dx = 0.5 * (l - rr) / (l - 2 * c + rr + 1e-9)
            if 0 < py < res.shape[0] - 1:
                u, c, dn = res[py - 1, px], res[py, px], res[py + 1, px]
                dy = 0.5 * (u - dn) / (u - 2 * c + dn + 1e-9)
            c_found = np.array([x0 + px + dx + _RING_HALF, y0 + py + dy + _RING_HALF])
            pts.append((cx, cy))
            offs.append(c_found - np.array([cx, cy]))
    return np.array(pts, np.float32).reshape(-1, 2), np.array(offs, np.float32).reshape(-1, 2)


def _offset_stats(warped_gray):
    """(median, 95th percentile, count) of the distance between each printed ring and its template
    position.  This is a much finer alignment measure than `bubble_ring_score` (it sees 2-3 px)."""
    _, offs = _measure_ring_offsets(warped_gray)
    if len(offs) < 40:
        return None
    mag = np.linalg.norm(offs, axis=1)
    return float(np.median(mag)), float(np.percentile(mag, 95)), len(mag)


def _elastic_maps(gray, M):
    """A printed sheet is rarely perfectly flat (curl, bent corner, uneven printer scaling) and a
    single homography then drifts by several pixels toward one corner.  The printed rings are
    located directly (`_measure_ring_offsets`); a smooth quadratic displacement field is fitted
    robustly to those measurements and folded into remap tables.  Repeated up to 3 times.
    Returns (map_x, map_y) for `_warp(..., maps=...)`, or None if it cannot be estimated."""
    gx, gy = np.meshgrid(np.arange(CANVAS_W, dtype=np.float32), np.arange(CANVAS_H, dtype=np.float32))
    T = np.stack([gx.ravel(), gy.ravel()], axis=1)
    P = cv2.perspectiveTransform(T.reshape(1, -1, 2), np.linalg.inv(M))[0]
    mapx = P[:, 0].reshape(CANVAS_H, CANVAS_W).astype(np.float32)
    mapy = P[:, 1].reshape(CANVAS_H, CANVAS_W).astype(np.float32)
    changed = False
    for _ in range(3):
        warped = cv2.remap(_prefilter(gray, M), mapx, mapy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        pts, offs = _measure_ring_offsets(warped)
        if len(pts) < 40:
            return (mapx, mapy) if changed else None
        A = _POLY_TERMS(pts)
        use = np.ones(len(pts), bool)
        for _ in range(5):                                  # robust fit: drop outliers, refit
            coef = np.linalg.lstsq(A[use], offs[use], rcond=None)[0]
            res = np.linalg.norm(A @ coef - offs, axis=1)
            use = res < max(1.5, 3.0 * float(np.median(res[use])))
            if use.sum() < 40:
                return (mapx, mapy) if changed else None
        # evaluate the field only inside the region that was actually measured (bubble area); outside
        # it the edge value is kept constant, so a quadratic cannot blow up over the header / margins
        lo, hi = pts[use].min(axis=0), pts[use].max(axis=0)
        field = (_POLY_TERMS(np.clip(T, lo, hi)) @ coef).astype(np.float32)
        if np.abs(field).max() > 40:                                  # implausible -> do not trust
            return (mapx, mapy) if changed else None
        Rx = (T[:, 0] + field[:, 0]).reshape(CANVAS_H, CANVAS_W).astype(np.float32)
        Ry = (T[:, 1] + field[:, 1]).reshape(CANVAS_H, CANVAS_W).astype(np.float32)
        mapx = cv2.remap(mapx, Rx, Ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mapy = cv2.remap(mapy, Rx, Ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        changed = True
        if float(np.median(np.linalg.norm(offs[use], axis=1))) < 0.8:
            break
    return (mapx, mapy) if changed else None


# ----------------------------------------------------------------------------
# 5) Template layout (regions + bubble coordinates) in canvas coordinates
# ----------------------------------------------------------------------------
def _rect(x0, y0, x1, y1):
    return (int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0)))


def build_layout():
    """Build all template-based data.  Identical for every sheet (it lives in canvas space)."""
    half = T.BUBBLE_SIZE // 2
    coords, boxes, regions = {}, {}, {}
    for q in range(1, T.NUM_QUESTIONS + 1):
        left_side = q <= T.QUESTIONS_PER_COLUMN
        row = (q - 1) % T.QUESTIONS_PER_COLUMN
        tx = T.LEFT_TABLE_X if left_side else T.RIGHT_TABLE_X
        y0, y1 = T.ROW_BOUNDS_Y[row], T.ROW_BOUNDS_Y[row + 1]
        coords[q], boxes[q] = {}, {}
        for opt, (cx, cy) in zip(T.OPTIONS, T.BUBBLE_CENTERS[q]):
            cx_i, cy_i = int(round(cx)), int(round(cy))
            coords[q][opt] = (cx_i, cy_i)
            boxes[q][opt] = (cx_i - half, cy_i - half, T.BUBBLE_SIZE, T.BUBBLE_SIZE)
        regions[q] = {"row": _rect(tx[0], y0, tx[2], y1),
                      "number": _rect(tx[0], y0, tx[1], y1),
                      "options": _rect(tx[1], y0, tx[2], y1)}
    top, bottom = T.HEADER_Y[0], T.ROW_BOUNDS_Y[-1]
    first_row = T.ROW_BOUNDS_Y[0]
    tables = {
        "left_table": _rect(T.LEFT_TABLE_X[0], top, T.LEFT_TABLE_X[2], bottom),
        "right_table": _rect(T.RIGHT_TABLE_X[0], top, T.RIGHT_TABLE_X[2], bottom),
        "left_answers": _rect(T.LEFT_TABLE_X[1], first_row, T.LEFT_TABLE_X[2], bottom),
        "right_answers": _rect(T.RIGHT_TABLE_X[1], first_row, T.RIGHT_TABLE_X[2], bottom),
        "answer_area": _rect(T.LEFT_TABLE_X[0], top, T.RIGHT_TABLE_X[2], bottom),
    }
    return coords, boxes, regions, tables


def validate_layout(coords, boxes):
    """Sanity checks on the layout: 30 questions x 4 options, all inside the canvas, in order."""
    if sorted(coords) != list(range(1, T.NUM_QUESTIONS + 1)):
        raise AssertionError("layout does not contain questions 1..30")
    for q, opts in coords.items():
        if list(opts) != list(T.OPTIONS):
            raise AssertionError(f"question {q} does not have options A-D")
        xs = [opts[o][0] for o in T.OPTIONS]
        if xs != sorted(xs):
            raise AssertionError(f"question {q}: options are not ordered left-to-right")
        for o in T.OPTIONS:
            x, y, w, h = boxes[q][o]
            if x < 0 or y < 0 or x + w > CANVAS_W or y + h > CANVAS_H:
                raise AssertionError(f"bubble {q}{o} is outside the canvas")


_COORDS = build_layout()[0]        # template coordinates (canvas space), used by the ring check


def bubble_ring_score(warped_gray, coords):
    """Independent alignment check that does NOT depend on Phase 1's thresholding:
    every printed bubble has a dark ring (empty OR filled).  For each of the 120 template
    coordinates we compare the grey level on the ring (radius ~17 px) with the paper just
    outside it (radius 24 px).  Score = fraction of bubbles whose ring is clearly darker,
    1.0 = all 120 rings exactly where the template says, ~0 = misaligned."""
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    g = warped_gray.astype(np.float32)

    def ring_mean(cx, cy, r):
        xs = np.clip(np.round(cx + r * np.cos(ang)).astype(int), 0, CANVAS_W - 1)
        ys = np.clip(np.round(cy + r * np.sin(ang)).astype(int), 0, CANVAS_H - 1)
        return float(g[ys, xs].mean())

    good = 0
    total = 0
    for opts in coords.values():
        for cx, cy in opts.values():
            ring = min(ring_mean(cx, cy, r) for r in (16.2, 17.2, 18.2))
            outside = ring_mean(cx, cy, 24.0)
            good += (outside - ring) > 18
            total += 1
    return good / total


# ----------------------------------------------------------------------------
# 6b) Binary image computed ON THE STRAIGHTENED SHEET (extra output for Phase 3)
# ----------------------------------------------------------------------------
def _make_bubble_zones():
    z = np.zeros((CANVAS_H, CANVAS_W), np.uint8)
    for opts in _COORDS.values():
        for cx, cy in opts.values():
            cv2.circle(z, (cx, cy), 22, 255, -1)
    return z


_BUBBLE_ZONES = _make_bubble_zones()     # discs (r=22 px) around the 120 template bubbles


BINARY_INK_RATIO = 0.86         # a pixel is "ink" if it is darker than 86 % of the local paper brightness
BINARY_CLOSE = 7                # px; joins the gaps of hatched pencil / pen shading (rings stay open)


def binarize_warped_sheet(warped_gray):
    """Black/white version of the warped sheet (0 = ink, 255 = paper), computed from `warped_gray`.

    Why it exists: Phase 1's binary is one global Otsu threshold over the WHOLE photo.  A dark or
    coloured background, a shadow or a reflection moves that threshold, and light pen / pencil
    marks then turn half-white.  After Phase 2 only the sheet is left, so the decision can be taken
    on the sheet alone:
      1. estimate the local paper brightness and divide it out (removes shadows / uneven light),
      2. ink = anything more than ~14 % darker than the paper (a RELATIVE threshold: Otsu picks a
         threshold between the darkest ink and the paper and so loses light pencil marks),
      3. a small closing joins the white gaps of hatched shading.
    This does NOT replace Phase 1's output (`warped_binary` is still provided unchanged)."""
    g = cv2.GaussianBlur(warped_gray, (0, 0), 1.0)
    # paper brightness estimate: a closing removes thin dark ink (rings, text, filled bubbles < 45 px)
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
    bg = cv2.GaussianBlur(bg, (0, 0), 12)
    norm = np.clip(g.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255)
    ink = (norm < BINARY_INK_RATIO * 255).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BINARY_CLOSE, BINARY_CLOSE))
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    ink = np.where(_BUBBLE_ZONES > 0, closed, ink)       # close the shading gaps ONLY inside bubbles,
    return np.where(ink > 0, 0, 255).astype(np.uint8)     # so digits / lines elsewhere stay sharp


# ----------------------------------------------------------------------------
# 6) Debug drawing
# ----------------------------------------------------------------------------
def _draw_paper_detection(original, corners, method):
    img = original.copy()
    t = max(2, int(0.004 * max(img.shape[:2])))
    pts = corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, (0, 255, 0), t)
    for i, (x, y) in enumerate(corners):
        cv2.circle(img, (int(x), int(y)), 3 * t, (0, 0, 255), -1)
        cv2.putText(img, ["TL", "TR", "BR", "BL"][i], (int(x) + 4 * t, int(y) + 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.0012 * max(img.shape[:2]) + 0.5, (255, 0, 0), t)
    cv2.putText(img, f"method: {method}", (10, 10 + 6 * t), cv2.FONT_HERSHEY_SIMPLEX,
                0.0012 * max(img.shape[:2]) + 0.5, (0, 140, 255), t)
    return img


def draw_layout_overlay(warped_original, coords, regions, tables):
    """Warped sheet + tables (blue), question rows (yellow), bubbles (green) and labels."""
    img = warped_original.copy()
    for name in ("left_table", "right_table"):
        x, y, w, h = tables[name]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
    for name in ("left_answers", "right_answers"):
        x, y, w, h = tables[name]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 255), 2)
    for q, reg in regions.items():
        x, y, w, h = reg["row"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 255), 1)
        nx, ny, nw, nh = reg["number"]
        cv2.putText(img, f"Q{q}", (nx + 4, ny + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    for q, opts in coords.items():
        for o, (cx, cy) in opts.items():
            cv2.circle(img, (cx, cy), int(T.BUBBLE_RADIUS), (0, 200, 0), 2)
            cv2.circle(img, (cx, cy), 2, (0, 0, 255), -1)
            if q in (1, 16):
                cv2.putText(img, o, (cx - 6, cy - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    return img


def save_debug_images(result, out_dir, prefix="phase2"):
    """Write every debug image of a result to `out_dir` (works without a display)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    for name, img in result.debug.items():
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_{name}.png"), img)


def show_debug(result):
    """Show the important intermediate images with matplotlib (same style as Phase 1 main.py)."""
    import matplotlib.pyplot as plt
    names = ["1_paper_detection", "2_warped_sheet", "3_layout_overlay",
             "4_warped_binary", "5_binary_from_warped_gray"]
    titles = ["Paper detection (contour / corners)", "Warped sheet (bird's-eye)",
              "Question regions + bubble coordinates", "Phase 1 binary, warped (as given)",
              "Binary computed on the warped sheet (recommended)"]
    plt.figure(figsize=(15, 10))
    for i, (n, t) in enumerate(zip(names, titles)):
        plt.subplot(2, 3, i + 1)
        img = result.debug[n]
        plt.imshow(img, cmap="gray") if img.ndim == 2 else plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(t, fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# 7) Main entry point
# ----------------------------------------------------------------------------
def _canvas_corners_in_photo(M):
    inv = np.linalg.inv(M)
    return cv2.perspectiveTransform(DST_CORNERS.reshape(1, -1, 2), inv)[0]


def process_sheet(original, gray, denoised, binary, verbose=True):
    """
    Phase 2 entry point.  Call it with the four values returned by Phase 1:

        original, gray, denoised, binary = preprocess_image(path)
        result = process_sheet(original, gray, denoised, binary)

    Returns a `Phase2Result`.  Raises `SheetDetectionError` (with a readable message and the list
    of strategies that were tried) when the sheet is not found / is cropped / fails verification.
    """
    check_phase1_output(original, gray, denoised, binary)
    h, w = binary.shape
    attempts = []                     # human-readable log of everything that was tried
    accepted = None                   # (M, score, refined, method)

    def consider(method, M, score, ring, refined, need_marks=True):
        """Final acceptance tests for a candidate transform."""
        nonlocal accepted
        if need_marks and score < MARKER_SCORE_MIN:
            attempts.append(f"{method}: rejected - alignment marks do not match the template "
                            f"(score {score:.2f} < {MARKER_SCORE_MIN})")
            return False
        if ring < RING_SCORE_MIN:
            attempts.append(f"{method}: rejected - the 120 bubble rings do not line up with the template "
                            f"(score {ring:.2f} < {RING_SCORE_MIN}); the sheet may be partly cut off "
                            f"by the photo edge or badly distorted")
            return False
        cov = _coverage(M, (h, w))
        if cov < COVERAGE_MIN:
            attempts.append(f"{method}: rejected - part of the paper is outside the photo "
                            f"(only {cov * 100:.1f}% of the sheet is visible; retake the photo "
                            f"with all 4 corners inside the frame)")
            return False
        accepted = (M, score, ring, refined, method)
        return True

    # ---- strategies 1-3: paper outline from contours -------------------------------------
    sources = [("contour(binary)", binary),
               ("contour(inverted binary)", cv2.bitwise_not(binary)),
               ("contour(edges)", _edge_mask(denoised))]
    for label, mask in sources:
        if accepted:
            break
        for lab, quad, why in _contour_candidates(mask, label, (h, w)):
            if quad is None:
                attempts.append(f"{lab}: skipped - {why}")
                continue
            M, score, ring, refined = _align_with_quad(binary, gray, quad)
            if consider(lab, M, score, ring, refined):
                break

    # ---- strategy 4: alignment squares ---------------------------------------------------
    if not accepted:
        transforms, why = _marker_fallback_transforms(binary)
        if not transforms:
            attempts.append(f"alignment-squares fallback: {why}")
        best = None
        for M in transforms:
            M2, s2 = _refine_with_marks(binary, M)
            if s2 is None:
                M2 = M
            s2, r2 = _scores(binary, gray, M2)
            if best is None or s2 + r2 > best[1] + best[2]:
                best = (M2, s2, r2)
        if best is not None:
            consider("alignment-squares fallback", best[0], best[1], best[2], True)

    # ---- strategy 5: SIFT registration with the template image --------------------------
    if not accepted:
        M, why = _feature_transform(gray)
        if M is None:
            attempts.append(f"feature matching (SIFT): {why}")
        else:
            marks, ring = _scores(binary, gray, M)
            # the edge squares may be unreadable in Phase 1's binary; many consistent matches over the
            # whole sheet + matching bubble rings + no cropping is the evidence used instead
            consider("feature matching (SIFT)", M, marks, ring, False, need_marks=False)

    if not accepted:
        msg = ("Answer sheet NOT detected - no valid result was produced.\n  - "
               + "\n  - ".join(attempts)
               + "\nTips: photograph the whole sheet (all 4 corners and the black edge squares visible), "
                 "on a plain background, with even lighting.")
        raise SheetDetectionError(msg, attempts)

    M, score, ring, refined, method = accepted
    corners = _canvas_corners_in_photo(M)

    # ---- optional: non-flat paper -------------------------------------------------------------
    # Measure where the printed rings really are.  If they are off by more than ~1 px (typical of a
    # curled sheet or uneven printer scaling) try the smooth non-rigid correction, and keep it ONLY
    # if it measurably improves the fit and does not push the sheet outside the photo.
    maps = None
    st0 = _offset_stats(_warp(gray, M))
    needs = ring < ELASTIC_TRIGGER or (st0 is not None and (st0[0] > 1.0 or st0[1] > 2.5))
    if needs:
        el = _elastic_maps(gray, M)
        if el is not None and _coverage(M, (h, w), el) >= COVERAGE_MIN:
            g_el = _warp(gray, M, maps=el)
            st1 = _offset_stats(g_el)
            ring_el = bubble_ring_score(g_el, _COORDS)
            better = (st1[0] < 0.85 * st0[0] and st1[1] <= 1.2 * st0[1]) if (st0 and st1) else ring_el > ring + 0.02
            if better:
                maps, ring = el, max(ring, ring_el)
                score = _marker_score(_warp(binary, M, binary=True, maps=el))

    # ---- build the result -------------------------------------------------------------------
    coords, boxes, regions, tables = build_layout()
    validate_layout(coords, boxes)

    warped_original = _warp(original, M, maps=maps)
    warped_gray = _warp(gray, M, maps=maps)
    warped_denoised = _warp(denoised, M, maps=maps)
    warped_binary = _warp(binary, M, binary=True, maps=maps)
    warped_binary_sheet = binarize_warped_sheet(warped_gray)

    warnings = []
    if method.startswith("feature") and score < MARKER_SCORE_MIN:
        warnings.append("the black edge squares are not clear in Phase 1's binary image "
                        f"(mark score {score:.2f}); alignment was verified with the bubble rings instead")
    if maps is not None:
        warnings.append("the paper is not perfectly flat: a smooth non-rigid correction was applied "
                        "(matrix/corners describe only the perspective part)")
    if ring < 0.6:
        warnings.append(f"bubble rings match the template poorly (score {ring:.2f}); "
                        "check the debug images")

    debug = {
        "1_paper_detection": _draw_paper_detection(original, corners, method),
        "2_warped_sheet": warped_original,
        "3_layout_overlay": draw_layout_overlay(warped_original, coords, regions, tables),
        "4_warped_binary": warped_binary,
        "5_binary_from_warped_gray": warped_binary_sheet,
    }
    result = Phase2Result(
        warped_original=warped_original, warped_gray=warped_gray,
        warped_denoised=warped_denoised, warped_binary=warped_binary,
        warped_binary_sheet=warped_binary_sheet,
        matrix=M, inverse_matrix=np.linalg.inv(M), corners=corners.astype(np.float32),
        bubble_coordinates=coords, bubble_boxes=boxes,
        question_regions=regions, table_regions=tables,
        method=method, alignment_score=score, bubble_ring_score=ring,
        refined=refined, elastic=maps is not None, warnings=warnings, debug=debug)

    if verbose:
        print("\n========== PHASE 2: SHEET DETECTION & ALIGNMENT ==========")
        print(f"Method           : {method}")
        print(f"Alignment score  : {score:.3f}  (1.0 = perfect)   refined with marks: {refined}   "
              f"non-rigid correction: {maps is not None}")
        print(f"Bubble ring score: {ring:.3f}  (1.0 = perfect)")
        print(f"Output size      : {CANVAS_W}x{CANVAS_H}   questions: {len(coords)} x {len(T.OPTIONS)} options")
        for wmsg in warnings:
            print("WARNING:", wmsg)
        print("==========================================================")
    return result
