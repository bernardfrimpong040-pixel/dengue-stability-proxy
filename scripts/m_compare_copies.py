"""
m_compare_copies.py  --  is a fresh rerun of the whole pipeline identical to the working copy?
==========================================================================================
Why this script exists
  The project rule is that every number comes from a script.  The strongest check of that
  rule is to copy only the scripts and the raw data into an empty folder, run every
  script in the README's order, and compare what comes out with the working copy.

What it compares
  every file in data/derived/ and papers/tables/ (byte for byte), and every PNG in images/
  (pixel for pixel, since PNG metadata can differ).
Checks (stop with a clear error)
  C1 the fresh folder contains every derived file and table of the working copy;
  C2 report any file that differs; the run fails if any does.  A CSV whose numbers agree to
     relative 1e-12 (floating-point summation order) is reported separately, not as a difference.
Output: papers/tables/s10_fresh_summary.tex (a sentence for the Stage 10 report)
Run from the project root:  python scripts/m_compare_copies.py /path/to/fresh/copy
"""
import filecmp
import os
import sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRESH = sys.argv[1]
same, diff, missing, rounding = 0, [], [], []


def close_csv(a, b, tol=1e-12):
    """Same table up to floating-point rounding (relative 1e-12): text columns equal, numbers close."""
    import pandas as pd
    x, y = pd.read_csv(a), pd.read_csv(b)
    if x.shape != y.shape or list(x.columns) != list(y.columns):
        return False
    num = x.select_dtypes("number").columns
    if not x.drop(columns=num).equals(y.drop(columns=num)):
        return False
    return bool(np.allclose(x[num].to_numpy(float), y[num].to_numpy(float), rtol=tol, atol=tol, equal_nan=True))
for sub in ["data/derived", "papers/tables"]:
    for f in sorted(os.listdir(os.path.join(ROOT, sub))):
        a, b = os.path.join(ROOT, sub, f), os.path.join(FRESH, sub, f)
        if f == "s10_fresh_summary.tex":
            continue
        if not os.path.exists(b):
            missing.append(f"{sub}/{f}")
        elif filecmp.cmp(a, b, shallow=False):
            same += 1
        elif f.endswith(".csv") and close_csv(a, b):
            rounding.append(f"{sub}/{f}")
        else:
            diff.append(f"{sub}/{f}")
img_same = 0
for f in sorted(os.listdir(os.path.join(ROOT, "images"))):
    if not f.endswith(".png"):
        continue
    b = os.path.join(FRESH, "images", f)
    if not os.path.exists(b):
        missing.append(f"images/{f}")
    elif np.array_equal(np.asarray(Image.open(os.path.join(ROOT, "images", f))), np.asarray(Image.open(b))):
        img_same += 1
    else:
        diff.append(f"images/{f}")
if missing:
    sys.exit("STOP C1: missing in the fresh copy: " + ", ".join(missing))
if diff:
    sys.exit("STOP C2: files differ: " + ", ".join(diff))
txt = (f"The scripts and the raw data alone were copied into an empty folder and every script was run in the "
       f"order of the README. All {same + len(rounding)} derived data files and tables and all {img_same} figures were identical to "
       f"those of the working copy (files byte for byte, figures pixel for pixel)"
       + (f", except {len(rounding)} files whose numbers agree to within floating-point rounding (relative $10^{{-12}}$)"
          if rounding else "") + ".\n")
open(os.path.join(ROOT, "papers", "tables", "s10_fresh_summary.tex"), "w").write(txt)
print(txt)
print("ALL CHECKS PASSED")
