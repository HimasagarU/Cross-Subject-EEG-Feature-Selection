"""STEW-specific fold result checker.

Reads fold zip archives from stew/runs/loso_standard/zips/ and prints
the n_results count from each fold_complete.json.  The original
mixed-dataset version in tools/ is left untouched.
"""

import glob
import json
import os
import zipfile

# ─────────────────────────────────────────────
# Path plumbing (STEW-specific)
# ─────────────────────────────────────────────
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

ZIP_DIR = os.path.join(STEW_ROOT, "runs", "loso_standard", "zips")


if __name__ == "__main__":
    pattern = os.path.join(ZIP_DIR, "*.zip")
    for f in sorted(glob.glob(pattern)):
        with zipfile.ZipFile(f) as z:
            try:
                data = json.loads(z.read("fold_complete.json").decode())
                print(f"{f}: {data.get('n_results', 0)}")
            except Exception as e:
                print(f"{f}: ERROR {e}")
