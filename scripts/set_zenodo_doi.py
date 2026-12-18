"""
set_zenodo_doi.py  --  put the reserved Zenodo DOI into every place that needs it

Usage (from the project folder):
    python scripts\\set_zenodo_doi.py 10.5281/zenodo.1234567

What it does
  1. checks that the argument looks like a Zenodo DOI (10.5281/zenodo.<digits>);
  2. replaces the placeholder in papers/ms_manuscript.tex (the \\ZenodoDOI line) and in
     LICENSE-DATA.md (the software citation);
  3. prints what it changed.  Then rebuild with build_all.ps1.
Running it again with a different DOI replaces the earlier one, so a typo can be corrected.

Checks (stop with a clear error)
  Z1 the DOI has the Zenodo form;
  Z2 each file contains exactly one DOI slot to fill.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stop(msg):
    sys.exit("STOP " + msg)


if len(sys.argv) != 2:
    stop("give the DOI, e.g.  python scripts\\set_zenodo_doi.py 10.5281/zenodo.1234567")
doi = sys.argv[1].strip()
doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)          # accept a pasted link too
if not re.fullmatch(r"10\.5281/zenodo\.\d+", doi):             # Z1
    stop(f"Z1: '{doi}' does not look like a Zenodo DOI (expected 10.5281/zenodo.<digits>)")

targets = [
    (os.path.join(ROOT, "papers", "ms_manuscript.tex"),
     r"(\\newcommand\{\\ZenodoDOI\}\{)[^}]*(\})", r"\g<1>" + doi + r"\g<2>"),
    (os.path.join(ROOT, "LICENSE-DATA.md"),
     r"(Zenodo\. doi:)(\[to be added when the release is archived\]|10\.5281/zenodo\.\d+)", r"\g<1>" + doi),
]
for path, pat, rep in targets:
    text = open(path, encoding="utf-8").read()
    n = len(re.findall(pat, text))
    if n != 1:                                                   # Z2
        stop(f"Z2: expected one DOI slot in {os.path.basename(path)}, found {n}")
    open(path, "w", encoding="utf-8").write(re.sub(pat, rep, text))
    print(f"set {doi} in {os.path.relpath(path, ROOT)}")
print("ALL CHECKS PASSED")
