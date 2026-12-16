"""
test_phase2.py  --  automated tests for Phase 2 (sheet detection & alignment)
=============================================================================

What it does
------------
1. Takes the REAL template images from the Phase 1 folder (answer.png, answer_filled.png).
2. Builds many synthetic "phone photos" of them: different sizes, tilt, 90/180/270 rotation,
   perspective (keystone), backgrounds (dark / wood / blue / gradient / light / distractor),
   shadows, noise, blur, JPEG compression.  We KNOW the exact transform used for every photo,
   so the alignment error can be measured in pixels.
3. Runs the real pipeline:  Phase 1 `preprocess_image(photo)`  ->  Phase 2 `process_sheet(...)`.
4. Checks, for every photo:
      * the sheet was found and the error of all 120 bubble centres is small (pixels),
      * the 4 paper corners are inside the photo and nothing is cropped,
      * the layout has 30 questions x 4 options,
      * (optional, only if bubble_detection.py / answer_recognition.py exist next to Phase 1)
        extra [info] lines about how that code behaves on the warped image.
5. Negative tests: a photo with no paper, and a photo where the top edge is cut off
   -> Phase 2 must raise SheetDetectionError (never return a wrong result).
6. Saves all images to  tests_output/  (including summary_montage.png).

Run:   python test_phase2.py            (from the OMR_Phase2 folder)
       python test_phase2.py --phase1-dir path/to/answer_sheets
"""

import argparse
import contextlib
import io
import os
import sys
import time

import cv2
import numpy as np

import phase1_locator

INFO = []     # (case, template, phase1 bubble count, answers match) -- informational
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tests_output")

# ----------------------------------------------------------------------------
# Synthetic photo generator
# ----------------------------------------------------------------------------
def _background(W, H, kind, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "dark":
        base = np.dstack([np.full((H, W), v, np.float32) for v in (45, 42, 40)])
    elif kind == "wood":
        grain = 18 * np.sin(yy * 0.04 + 6 * np.sin(xx * 0.004) + rng.uniform(0, 6)) \
            + 8 * np.sin(yy * 0.31 + xx * 0.002)
        base = np.dstack([60 + grain, 95 + grain * 1.2, 140 + grain * 1.5])
    elif kind == "blue":
        base = np.dstack([np.full((H, W), v, np.float32) for v in (150, 95, 55)])
    elif kind == "gradient":
        g = (xx / W * 0.6 + yy / H * 0.4)
        base = np.dstack([30 + 90 * g, 30 + 95 * g, 30 + 100 * g])
    elif kind == "red":                # dark red cloth (like a real photo we received)
        base = np.dstack([np.full((H, W), v, np.float32) for v in (25, 25, 150)])
    elif kind == "light":              # light-grey table: the hard case for Otsu
        base = np.dstack([np.full((H, W), v, np.float32) for v in (188, 192, 196)])
    else:
        raise ValueError(kind)
    return base


def make_photo(template, size, rot=0.0, fit=0.82, jitter=0.0, keystone=0.0, bg="dark",
               seed=0, noise=5.0, blur=1.0, shadow=0.2, distractor=False,
               shift=(0, 0), allow_clip=False):
    """Returns (photo_bgr, H_template_to_photo)."""
    rng = np.random.default_rng(seed)
    W, H = size
    th, tw = template.shape[:2]
    swapped = int(round(rot / 90.0)) % 2 == 1 and abs(rot / 90.0 - round(rot / 90.0)) < 0.3
    ew, eh = (th, tw) if swapped else (tw, th)
    s = fit * min(W / ew, H / eh)
    local = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32) \
        - np.array([tw / 2, th / 2], np.float32)
    a = np.radians(rot)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    center = np.array([W / 2 + shift[0], H / 2 + shift[1]], np.float32)

    def build(scale):
        pts = (local * scale) @ R.T
        # keystone: the TOP edge of the sheet (before rotation) is farther away -> narrower
        k = keystone * tw * scale
        pts_k = (local * scale).copy()
        pts_k[0, 0] += k; pts_k[1, 0] -= k
        pts_k[0, 1] += 0.5 * k; pts_k[1, 1] += 0.5 * k
        pts = pts_k @ R.T
        pts += rng_j * np.array([tw * scale, th * scale], np.float32)
        return pts + center

    rng_j = rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32)
    scale = s
    m = 0.02
    for _ in range(60):
        dst = build(scale)
        inside = (dst[:, 0] > m * W).all() and (dst[:, 0] < (1 - m) * W).all() \
            and (dst[:, 1] > m * H).all() and (dst[:, 1] < (1 - m) * H).all()
        if inside or allow_clip:
            break
        scale *= 0.97
    dst = build(scale)
    src = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    photo = _background(W, H, bg, rng)
    # pre-filter before shrinking the template (avoids aliasing, like a real camera lens)
    sc = np.sqrt(abs(np.linalg.det(Hm[:2, :2])))
    t_img = template.copy()
    if sc < 0.7:
        t_img = cv2.GaussianBlur(t_img, (0, 0), 0.5 / sc)
    warped = cv2.warpPerspective(t_img, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full(template.shape[:2], 255, np.uint8), Hm, (W, H),
                               flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = (cv2.GaussianBlur(mask, (0, 0), 0.8).astype(np.float32) / 255.0)[..., None]
    photo = photo * (1 - alpha) + warped.astype(np.float32) * alpha

    if distractor:   # another white sheet / note next to the answer sheet
        photo = np.clip(photo, 0, 255).astype(np.uint8)
        for _ in range(2):
            rw, rh = int(rng.uniform(0.08, 0.16) * W), int(rng.uniform(0.05, 0.12) * H)
            for _try in range(20):
                x0, y0 = int(rng.uniform(0, W - rw)), int(rng.uniform(0, H - rh))
                if mask[y0:y0 + rh, x0:x0 + rw].max() == 0:
                    cv2.rectangle(photo, (x0, y0), (x0 + rw, y0 + rh), (235, 235, 235), -1)
                    cv2.putText(photo, "note", (x0 + 5, y0 + rh // 2), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (60, 60, 60), 2)
                    break
        photo = photo.astype(np.float32)

    # illumination gradient (shadow) + blur + sensor noise
    th_ = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = ((xx - W / 2) * np.cos(th_) + (yy - H / 2) * np.sin(th_)) / (0.5 * np.hypot(W, H))
    photo *= (1 + shadow * g)[..., None]
    if blur > 0:
        photo = cv2.GaussianBlur(photo, (0, 0), blur)
    photo += rng.normal(0, noise, photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    return photo, Hm


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def alignment_error(result, H_true, layout):
    """Pixel error (in canvas space) of all 120 bubble centres:  M(H(p)) should equal p."""
    pts = np.array([c for q in range(1, 31) for c in layout.BUBBLE_CENTERS[q]], np.float32)
    in_photo = cv2.perspectiveTransform(pts.reshape(1, -1, 2), H_true)
    back = cv2.perspectiveTransform(in_photo, result.matrix)[0]
    d = np.linalg.norm(back - pts, axis=1)
    return float(d.mean()), float(d.max())


def phase1_compat(result, P1, filled_reference_answers=None):
    """Feed our warped image to Phase 1's own detect_bubbles / recognize_answers (unchanged)."""
    if P1["detect_bubbles"] is None:
        return None, None, None
    with contextlib.redirect_stdout(io.StringIO()):
        det = P1["detect_bubbles"](result.warped_binary)
    n = len(det)
    # distance between Phase 1's detected centres and our template coordinates
    ours = np.array([[x + w // 2, y + h // 2] for x, y, w, h in result.all_boxes()], np.float32)
    theirs = np.array([[x + w // 2, y + h // 2] for x, y, w, h in det], np.float32)
    dist = np.nan
    if n:
        d = np.linalg.norm(ours[:, None, :] - theirs[None, :, :], axis=2).min(axis=1)
        dist = float(d.mean())
    with contextlib.redirect_stdout(io.StringIO()):
        ans = P1["recognize_answers"](result.warped_binary, result.all_boxes())
    return n, dist, ans


# ----------------------------------------------------------------------------
# Test cases
# ----------------------------------------------------------------------------
def build_cases():
    # name, template('empty'|'filled'), kwargs for make_photo
    return [
        ("01_mild_tilt",        "empty",  dict(size=(1200, 1600), rot=5,   jitter=0.01, bg="dark",     seed=1)),
        ("02_rot15_keystone",   "empty",  dict(size=(1280, 1706), rot=15,  keystone=0.08, bg="wood",   seed=2)),
        ("03_rot-20_blue_shadow", "empty", dict(size=(1000, 1500), rot=-20, jitter=0.02, bg="blue",   shadow=0.3, seed=3)),
        ("04_strong_keystone",  "empty",  dict(size=(1200, 1600), rot=3,   keystone=0.16, bg="gradient", seed=4)),
        ("05_large_3000x4000",  "empty",  dict(size=(3000, 4000), rot=-8,  keystone=0.06, bg="wood", blur=1.8, seed=5)),
        ("06_small_640x960",    "empty",  dict(size=(640, 960),   rot=7,   jitter=0.01, bg="dark", blur=0.8, seed=6)),
        ("07_landscape_rot90",  "empty",  dict(size=(1600, 1200), rot=90,  jitter=0.015, bg="dark", seed=7)),
        ("08_upside_down_190",  "empty",  dict(size=(1200, 1600), rot=190, jitter=0.01, bg="wood", seed=8)),
        ("09_rot270_landscape", "empty",  dict(size=(1600, 1200), rot=-85, keystone=0.05, bg="blue", seed=9)),
        ("10_light_table",      "empty",  dict(size=(1200, 1600), rot=8,   jitter=0.01, bg="light", seed=10)),
        ("11_filled_keystone",  "filled", dict(size=(1200, 1600), rot=-12, keystone=0.07, bg="dark", seed=11)),
        ("12_noisy_blurry_shadow", "empty", dict(size=(1200, 1600), rot=10, bg="dark", noise=14, shadow=0.45, blur=2.2, seed=12)),
        ("13_distractor_note",  "filled", dict(size=(1400, 1800), rot=4,   jitter=0.015, bg="dark", distractor=True, seed=13)),
        ("14_perspective_all",  "filled", dict(size=(1500, 2000), rot=-6,  jitter=0.04, keystone=0.05, bg="gradient", seed=14)),
    ]


def run_pipeline(photo_path, P1, SA):
    """Phase 1 -> Phase 2.  Returns (result or None, error_message or None, seconds)."""
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        original, gray, denoised, binary = P1["preprocess_image"](photo_path)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            res = SA.process_sheet(original, gray, denoised, binary, verbose=False)
        return res, None, time.time() - t0
    except SA.SheetDetectionError as e:
        return None, str(e), time.time() - t0


def label(img, text, color=(0, 0, 255)):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def thumb(img, h=380):
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-dir", default=None)
    ap.add_argument("--fuzz", type=int, default=24, help="number of random extra cases")
    args = ap.parse_args()

    p1dir = phase1_locator.setup_paths(args.phase1_dir)
    import preprocessing                                              # Phase 1 (required)
    import sheet_alignment as SA
    import template_layout as TL
    P1 = dict(preprocess_image=preprocessing.preprocess_image, detect_bubbles=None, recognize_answers=None)
    try:                     # OPTIONAL: only used for extra [info] lines, never for PASS/FAIL
        import bubble_detection, answer_recognition
        P1["detect_bubbles"] = bubble_detection.detect_bubbles
        P1["recognize_answers"] = answer_recognition.recognize_answers
    except ImportError:
        print("[note] bubble_detection.py / answer_recognition.py not found: the optional "
              "Phase-3 compatibility [info] lines are skipped (all PASS/FAIL tests are unaffected).")

    os.makedirs(OUT, exist_ok=True)
    templ = {"empty": cv2.imread(os.path.join(p1dir, "answer.png")),
             "filled": cv2.imread(os.path.join(p1dir, "answer_filled.png"))}
    for k, v in templ.items():
        if v is None:
            raise SystemExit(f"Template image '{k}' not found in {p1dir}")

    rows, thumbs, failures = [], [], []

    def record(name, ok, detail, cell=None):
        rows.append((name, ok, detail))
        if cell is not None:
            thumbs.append(cell)
        if not ok:
            failures.append(name)

    # ---------- reference answers of the filled sheet (Phase 1 pipeline, no warp) ----------
    ref_answers = None
    if P1["detect_bubbles"] is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            o, g, d, b = P1["preprocess_image"](os.path.join(p1dir, "answer_filled.png"))
            ref_boxes = P1["detect_bubbles"](b)
            ref_answers = P1["recognize_answers"](b, ref_boxes)

    # ---------- 0) layout sanity ----------
    coords, boxes, regions, tables = SA.build_layout()
    SA.validate_layout(coords, boxes)
    layout_ok = (len(coords) == 30 and all(len(v) == 4 for v in coords.values()))
    rows.append(("00_layout_30x4", layout_ok, "30 questions x 4 options, all inside 1024x1536"))
    if not layout_ok:
        failures.append("00_layout_30x4")

    # ---------- 1) clean template (no background, identity) ----------
    for nm, key, fn in (("00a_clean_empty_template", "empty", "answer.png"),
                        ("00b_clean_filled_template", "filled", "answer_filled.png")):
        res, err, dt = run_pipeline(os.path.join(p1dir, fn), P1, SA)
        if res is None:
            record(nm, False, "NOT DETECTED: " + err.splitlines()[0], np.zeros((380, 250, 3), np.uint8))
            continue
        e_mean, e_max = alignment_error(res, np.eye(3), TL)
        ok = e_mean < 1.5 and e_max < 4 and res.bubble_ring_score > 0.9
        record(nm, ok, f"{res.method}; err mean={e_mean:.2f}px max={e_max:.2f}px; ring={res.bubble_ring_score:.2f}",
               thumb(label(res.debug["3_layout_overlay"], nm, (0, 120, 0) if ok else (0, 0, 255))))

    # ---------- 2) synthetic photos ----------
    def run_photo_case(name, key, kw, expect_error=False):
        photo, Htrue = make_photo(templ[key], **kw)
        path = os.path.join(OUT, f"{name}_photo.jpg")
        cv2.imwrite(path, photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
        res, err, dt = run_pipeline(path, P1, SA)
        if expect_error:
            ok = res is None
            detail = ("correctly rejected: " + err.splitlines()[-3].strip(" -") if ok
                      else f"WRONGLY accepted ({res.method})")
            cell = thumb(label(photo, f"{name}: " + ("REJECTED (expected)" if ok else "ACCEPTED (BAD)"),
                               (0, 120, 0) if ok else (0, 0, 255)))
            return name, ok, detail, cell, res, Htrue, photo
        if res is None:
            cell = thumb(label(photo, f"{name}: NOT DETECTED", (0, 0, 255)))
            return name, False, "NOT DETECTED: " + err.splitlines()[1].strip(" -"), cell, res, Htrue, photo
        e_mean, e_max = alignment_error(res, Htrue, TL)
        n, dist, ans = phase1_compat(res, P1)
        # PASS/FAIL is decided ONLY by Phase 2's own job: geometry, no cropping, ring alignment.
        ok = e_mean < 2.5 and e_max < 6 and res.bubble_ring_score > 0.9
        # Informational: how Phase 1/3 code behaves on the warped image (depends on Phase 1's
        # global Otsu threshold, which is weak on shadows / blur, not on Phase 2's alignment).
        info = ""
        if n is not None:
            extra = ""
            if key == "filled":
                extra = f"; answers read with OUR boxes == unwarped reference: {ans == ref_answers}"
            info = f"; [info] Phase1 detect_bubbles={n}{extra}"
            INFO.append((name, key, n, (ans == ref_answers) if key == "filled" else None))
        detail = (f"{res.method}; err mean={e_mean:.2f}px max={e_max:.2f}px; ring={res.bubble_ring_score:.2f}; "
                  f"marks={res.alignment_score:.2f}{info}; {dt:.1f}s")
        cv2.imwrite(os.path.join(OUT, f"{name}_detect.png"), res.debug["1_paper_detection"])
        cv2.imwrite(os.path.join(OUT, f"{name}_warped.png"), res.warped_original)
        cv2.imwrite(os.path.join(OUT, f"{name}_overlay.png"), res.debug["3_layout_overlay"])
        cell = np.hstack([thumb(res.debug["1_paper_detection"], 300),
                          thumb(label(res.debug["3_layout_overlay"], f"{name} err {e_mean:.1f}px",
                                      (0, 120, 0) if ok else (0, 0, 255)), 300)])
        return name, ok, detail, cell, res, Htrue, photo

    for name, key, kw in build_cases():
        n, ok, detail, cell, *_ = run_photo_case(name, key, kw)
        record(n, ok, detail, cell)

    # ---------- 3) negative tests ----------
    rng = np.random.default_rng(99)
    noise_img = np.clip(rng.normal(90, 40, (1600, 1200, 3)), 0, 255).astype(np.uint8)
    noise_path = os.path.join(OUT, "15_neg_no_paper_photo.jpg")
    cv2.imwrite(noise_path, noise_img)
    res, err, _ = run_pipeline(noise_path, P1, SA)
    ok = res is None
    record("15_neg_no_paper", ok, "correctly rejected" if ok else "WRONGLY accepted",
           thumb(label(noise_img, "15_no_paper: " + ("REJECTED (expected)" if ok else "ACCEPTED (BAD)"),
                       (0, 120, 0) if ok else (0, 0, 255))))

    n, ok, detail, cell, *_ = run_photo_case(
        "16_neg_top_edge_cut", "empty",
        dict(size=(1200, 1600), rot=3, fit=0.95, bg="dark", seed=16, shift=(0, -330), allow_clip=True),
        expect_error=True)
    record(n, ok, detail, cell)

    # top edge cut only slightly: the black marks are still visible, so ONLY the
    # "paper outside the photo" check can catch it
    n, ok, detail, cell, *_ = run_photo_case(
        "17_neg_top_edge_slightly_cut", "empty",
        dict(size=(1200, 1600), rot=0, fit=0.95, bg="dark", seed=17, shift=(0, -65), allow_clip=True),
        expect_error=True)
    record(n, ok, detail, cell)

    # ---------- 3b) sheet PRINTED ON A4 (the real-world case) ----------
    # The template is 2:3 but A4 paper is 1:1.414, so a printed copy has white margins (or is
    # stretched).  The paper outline is then NOT the template frame -> alignment must rely on the
    # black edge squares.  Ground truth: template -> page -> photo.
    PW, PHh = 1240, 1754
    def a4_page(tpl, mode, margin):
        pg = np.full((PHh, PW, 3), 255, np.uint8)
        if mode == "margins":
            sc = min((PW - margin) / 1024, (PHh - 0.6 * margin) / 1536)
            w, h = int(1024 * sc), int(1536 * sc)
            x0, y0 = (PW - w) // 2, (PHh - h) // 2
        else:
            w, h, x0, y0 = PW, PHh, 0, 0
        pg[y0:y0 + h, x0:x0 + w] = cv2.resize(tpl, (w, h), interpolation=cv2.INTER_AREA)
        return pg, np.array([[w / 1024, 0, x0], [0, h / 1536, y0], [0, 0, 1]], np.float64)

    tpl_pts = np.array([c for q in range(1, 31) for c in TL.BUBBLE_CENTERS[q]], np.float32).reshape(1, -1, 2)
    a4_cases = [("18a_a4_margins_empty", "empty", "margins", 120, dict(rot=8, bg="dark", seed=70)),
                ("18b_a4_margins_filled", "filled", "margins", 120, dict(rot=-15, bg="wood", seed=71)),
                ("18c_a4_big_margins_empty", "empty", "margins", 300, dict(rot=5, bg="blue", seed=72)),
                ("18d_a4_big_margins_filled_upside", "filled", "margins", 300, dict(rot=185, bg="gradient", seed=73)),
                ("18e_a4_stretched_empty", "empty", "stretch", 0, dict(rot=-9, bg="light", seed=74)),
                ("18f_a4_stretched_filled", "filled", "stretch", 0, dict(rot=12, bg="wood", seed=75))]
    for nm, key, mode, margin, kw in a4_cases:
        pg, A = a4_page(templ[key], mode, margin)
        photo, Hm = make_photo(pg, size=(2400, 3400), keystone=0.05, jitter=0.01, shadow=0.2, **kw)
        path = os.path.join(OUT, f"{nm}_photo.jpg")
        cv2.imwrite(path, photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
        res, err, dt = run_pipeline(path, P1, SA)
        if res is None:
            record(nm, False, "NOT DETECTED: " + err.splitlines()[1].strip(" -"), thumb(label(photo, nm + ": NOT DETECTED")))
            continue
        back = cv2.perspectiveTransform(cv2.perspectiveTransform(cv2.perspectiveTransform(tpl_pts, A), Hm), res.matrix)[0]
        d = np.linalg.norm(back - tpl_pts[0], axis=1)
        ok = d.mean() < 2.5 and d.max() < 6 and res.bubble_ring_score > 0.9
        record(nm, ok, f"{res.method}; err mean={d.mean():.2f}px max={d.max():.2f}px; ring={res.bubble_ring_score:.2f}; {dt:.1f}s",
               thumb(label(res.debug["3_layout_overlay"], f"{nm} err {d.mean():.1f}px", (0, 120, 0) if ok else (0, 0, 255))))

    # ---------- 3c) NON-FLAT paper (curl / uneven printing) + SIFT strategy ----------
    # The printed sheet is deformed smoothly (up to ~14 px at the far corner, like the real photo we
    # saw), photographed with perspective, and Phase 2 must still put every bubble on its ring.
    # Metric: where are the printed rings relative to our coordinates (ring correlation, shape only).
    gxx, gyy = np.meshgrid(np.arange(1024, dtype=np.float32), np.arange(1536, dtype=np.float32))
    def deform(tpl, amp):
        dx = amp * (gyy / 1536) * (gxx / 1024)
        dy = 1.4 * amp * (gxx / 1024) * (gyy / 1536)
        return cv2.remap(tpl, gxx - dx, gyy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for nm, key, amp, kw in [("19a_nonflat_empty", "empty", 10, dict(rot=7, bg="dark", seed=80)),
                             ("19b_nonflat_filled", "filled", 10, dict(rot=-10, bg="wood", seed=81)),
                             ("19c_nonflat_strong_empty", "empty", 16, dict(rot=3, bg="blue", seed=82))]:
        photo, Hm = make_photo(deform(templ[key], amp), size=(1600, 2100), keystone=0.04, jitter=0.01, **kw)
        path = os.path.join(OUT, f"{nm}_photo.jpg")
        cv2.imwrite(path, photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
        res, err, dt = run_pipeline(path, P1, SA)
        if res is None:
            record(nm, False, "NOT DETECTED: " + err.splitlines()[1].strip(" -"), thumb(label(photo, nm + ": NOT DETECTED")))
            continue
        _, offs = SA._measure_ring_offsets(res.warped_gray)
        mag = np.linalg.norm(offs, axis=1)
        ok = len(mag) >= 60 and np.median(mag) < 1.5 and np.percentile(mag, 95) < 4 and res.bubble_ring_score > 0.9
        record(nm, ok, f"{res.method}; elastic={res.elastic}; ring offsets median={np.median(mag):.2f}px p95={np.percentile(mag, 95):.2f}px; "
                        f"ring={res.bubble_ring_score:.2f}; {dt:.1f}s",
               thumb(label(res.debug["3_layout_overlay"], f"{nm} med {np.median(mag):.1f}px", (0, 120, 0) if ok else (0, 0, 255))))

    # SIFT registration on its own (the strategy used when the outline and edge squares are unusable)
    for nm, key, kw in [("19d_sift_only_tilt", "empty", dict(rot=12, bg="wood", seed=83, keystone=0.06)),
                        ("19e_sift_only_filled", "filled", dict(rot=-18, bg="gradient", seed=84, keystone=0.05))]:
        photo, Hm = make_photo(templ[key], size=(1600, 2100), jitter=0.01, **kw)
        g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        Msift, why = SA._feature_transform(g)
        if Msift is None:
            record(nm, False, "SIFT registration failed: " + why, thumb(label(photo, nm + ": FAILED")))
            continue
        class _R: pass
        r_ = _R(); r_.matrix = Msift
        e_mean, e_max = alignment_error(r_, Hm, TL)
        ok = e_mean < 2.0 and e_max < 6
        record(nm, ok, f"SIFT only: err mean={e_mean:.2f}px max={e_max:.2f}px", thumb(label(photo, f"{nm} err {e_mean:.1f}px", (0, 120, 0) if ok else (0, 0, 255))))

    # ---------- 3d) LIGHT PEN / PENCIL MARKS on a dark red background ----------
    # Phase 1's global Otsu (computed over the whole photo) turns light marks half-white here.
    # The binary computed on the straightened sheet must still show every marked bubble.
    # (the tiny "which bubble is darkest" reader below lives ONLY in this test file)
    def fill_fraction(B, cx, cy, rad=11):
        yy, xx = np.mgrid[cy - rad:cy + rad + 1, cx - rad:cx + rad + 1]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
        return float((B[cy - rad:cy + rad + 1, cx - rad:cx + rad + 1][m] == 0).mean())

    for nm, seed, lvl_range in [("20a_light_marks_red_bg", 90, (0.50, 0.68)), ("20b_lighter_marks_red_bg", 91, (0.62, 0.75))]:
        rr_ = np.random.default_rng(seed)
        marked = templ["empty"].copy()
        gt = {}
        yy_, xx_ = np.mgrid[0:1536, 0:1024]
        for q in range(1, 31):
            k = int(rr_.integers(0, 4)); gt[q] = k
            cx, cy = TL.BUBBLE_CENTERS[q][k]
            m = (xx_ - cx) ** 2 + (yy_ - cy) ** 2 <= 14 ** 2
            lvl = 235 * rr_.uniform(*lvl_range)
            marked[m] = np.clip(lvl + rr_.normal(0, 10, (m.sum(), 1)), 0, 255)
        photo, Hm = make_photo(marked, size=(1600, 2100), rot=float(rr_.uniform(-12, 12)), keystone=0.05,
                               jitter=0.01, bg="red", seed=seed, shadow=0.25, blur=1.4)
        path = os.path.join(OUT, f"{nm}_photo.jpg")
        cv2.imwrite(path, photo, [cv2.IMWRITE_JPEG_QUALITY, 88])
        res, err, dt = run_pipeline(path, P1, SA)
        if res is None:
            record(nm, False, "NOT DETECTED: " + err.splitlines()[1].strip(" -"), thumb(label(photo, nm + ": NOT DETECTED")))
            continue
        def read(B):
            return sum(int(np.argmax([fill_fraction(B, *res.bubble_coordinates[q][o]) for o in "ABCD"])) == gt[q]
                       for q in range(1, 31))
        ok_new, ok_p1 = read(res.warped_binary_sheet), read(res.warped_binary)
        ok = ok_new >= 29
        record(nm, ok, f"{res.method}; marked bubbles found in the NEW sheet binary: {ok_new}/30 "
                       f"(Phase 1 binary warped: {ok_p1}/30, info only)",
               thumb(label(res.debug["5_binary_from_warped_gray"] if res.debug["5_binary_from_warped_gray"].ndim == 3
                           else cv2.cvtColor(res.debug["5_binary_from_warped_gray"], cv2.COLOR_GRAY2BGR),
                           f"{nm} {ok_new}/30", (0, 120, 0) if ok else (0, 0, 255))))

    # ---------- 3e) REAL printed sheet with pencil/pen marks (data from a real phone photo) ----------
    # `real_samples/warped_sheet_with_pencil_marks.jpg` is what Phase 2 produced from a real photo.
    # The marked bubbles were read BY EYE from the picture (Q24 is double-marked: B and D).
    real_path = os.path.join(HERE, "real_samples", "warped_sheet_with_pencil_marks.jpg")
    if os.path.isfile(real_path):
        real_truth = {1: "A", 2: "B", 3: "C", 4: "D", 5: "A", 6: "B", 7: "B", 8: "A", 9: "C", 10: "D", 11: "B",
                      12: "C", 13: "A", 14: "A", 15: "C", 16: "B", 17: "A", 18: "C", 19: "C", 20: "C", 21: "A",
                      22: "C", 23: "D", 24: "BD", 25: "B", 26: "A", 27: "B", 28: "A", 29: "B", 30: "C"}
        gray_real = cv2.cvtColor(cv2.imread(real_path), cv2.COLOR_BGR2GRAY)
        Bn = SA.binarize_warped_sheet(gray_real)
        def frac(B, cx, cy, rad=11):
            yy, xx = np.mgrid[cy - rad:cy + rad + 1, cx - rad:cx + rad + 1]
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
            return float((B[cy - rad:cy + rad + 1, cx - rad:cx + rad + 1][m] == 0).mean())
        marked_f, empty_f = [], []
        for q, opts in coords.items():
            for o, (cx, cy) in opts.items():
                (marked_f if o in real_truth[q] else empty_f).append(frac(Bn, cx, cy))
        ok = min(marked_f) >= 0.5 and max(empty_f) <= 0.2
        record("21_real_sheet_pencil_marks", ok,
               f"31 marked bubbles: lightest fill {min(marked_f):.2f}, mean {np.mean(marked_f):.2f}; "
               f"89 empty bubbles: max {max(empty_f):.2f}")
        # the same check on Phase 1's style of global Otsu over the sheet (info only)
    else:
        print("[note] real_samples/ not found: real-sheet binary test skipped")

    # ---------- 4) random fuzz ----------
    fuzz_ok = 0
    fuzz_err = []
    rr = np.random.default_rng(2024)
    for i in range(args.fuzz):
        W, Hh = [(1200, 1600), (900, 1200), (1600, 2100), (2400, 3200), (1080, 1920)][rr.integers(0, 5)]
        rot = float(rr.uniform(-25, 25)) + 90 * int(rr.integers(0, 4))
        if int(round(rot / 90)) % 2 == 1:
            W, Hh = Hh, W
        kw = dict(size=(W, Hh), rot=rot, jitter=float(rr.uniform(0, 0.03)), keystone=float(rr.uniform(0, 0.12)),
                  bg=["dark", "wood", "blue", "gradient", "light"][rr.integers(0, 5)],
                  noise=float(rr.uniform(2, 10)), blur=float(rr.uniform(0.6, 2.0)),
                  shadow=float(rr.uniform(0.0, 0.35)), distractor=bool(rr.integers(0, 2)),
                  fit=float(rr.uniform(0.7, 0.9)), seed=500 + i)
        nm = f"fuzz_{i:02d}"
        n, ok, detail, cell, res, Htrue, photo = run_photo_case(nm, "filled" if i % 2 else "empty", kw)
        fuzz_ok += ok
        if not ok:
            failures.append(nm)
        rows.append((nm, ok, f"rot={rot:.0f} bg={kw['bg']} size={W}x{Hh} | " + detail))
        thumbs.append(cell)

    # ---------- report ----------
    print("\n" + "=" * 100)
    print(" PHASE 2 TEST REPORT")
    print("=" * 100)
    for name, ok, detail in rows:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:28s} {detail}")
    total, passed = len(rows), sum(1 for r in rows if r[1])
    print("-" * 100)
    print(f"{passed}/{total} tests passed  (random fuzz: {fuzz_ok}/{args.fuzz})")
    if INFO:
        exact = sum(1 for i in INFO if i[2] == 120)
        filled = [i for i in INFO if i[3] is not None]
        print(f"[info] Phase 1 detect_bubbles on the warped Phase-1 binary found exactly 120 bubbles in "
              f"{exact}/{len(INFO)} photos; answers read from the filled sheet with Phase 2's coordinates "
              f"matched the reference in {sum(1 for i in filled if i[3])}/{len(filled)} filled photos.")
    print(f"Images saved in: {OUT}")

    # montage
    cells = [c if c.shape[0] == 380 or c.shape[0] == 300 else thumb(c) for c in thumbs]
    cols, line = 2, []
    montage_rows = []
    for c in cells:
        line.append(c)
        if len(line) == cols:
            montage_rows.append(line)
            line = []
    if line:
        montage_rows.append(line)
    row_imgs = []
    for line in montage_rows:
        hmax = max(c.shape[0] for c in line)
        padded = [cv2.copyMakeBorder(c, 0, hmax - c.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for c in line]
        row_imgs.append(np.hstack(padded))
    wmax = max(r.shape[1] for r in row_imgs)
    row_imgs = [cv2.copyMakeBorder(r, 0, 6, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in row_imgs]
    cv2.imwrite(os.path.join(OUT, "summary_montage.jpg"), np.vstack(row_imgs), [cv2.IMWRITE_JPEG_QUALITY, 80])
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
        for name, ok, detail in rows:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}\n")
        f.write(f"\n{passed}/{total} passed\n")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
