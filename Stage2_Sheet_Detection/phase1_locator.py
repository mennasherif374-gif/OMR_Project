"""
phase1_locator.py
Small helper used by test_phase2.py and run_phase2_demo.py to find your teammate's Phase 1
folder (the one that contains preprocessing.py) WITHOUT copying or modifying it.

Search order:  --phase1-dir argument / PHASE1_DIR env variable, then common relative locations.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find_phase1_dir(explicit=None):
    candidates = [explicit, os.environ.get("PHASE1_DIR"),
                  HERE,
                  os.path.join(HERE, "answer_sheets"),
                  os.path.join(HERE, "..", "answer_sheets"),
                  os.path.join(HERE, "..", "OMR_Project-main", "answer_sheets"),
                  os.path.join(HERE, "..", "..", "OMR_Project-main", "answer_sheets"),
                  os.path.join(os.getcwd(), "answer_sheets")]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "preprocessing.py")):
            return os.path.abspath(c)
    raise SystemExit(
        "Could not find Phase 1 (preprocessing.py).\n"
        "Put the OMR_Phase2 folder inside the project root (next to 'answer_sheets'), "
        "or run with  --phase1-dir path/to/answer_sheets  (or set PHASE1_DIR).")


def setup_paths(explicit=None):
    """Add Phase 1 folder + this folder to sys.path and return the Phase 1 folder."""
    p1 = find_phase1_dir(explicit)
    for p in (HERE, p1):
        if p not in sys.path:
            sys.path.insert(0, p)
    return p1
