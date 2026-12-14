"""
s6_citation_screen.py  --  how the works citing Rypdal & Sugihara (2019) use it
==============================================================================
Input: data/raw/openalex/rs2019_citing_2026-12-13.csv.  The list of citing works was
retrieved from the OpenAlex API on 13 December 2026 (query: works citing OpenAlex
W2947585147, the 2019 paper; OpenAlex reported 41 results).  Scripts in this
workspace cannot reach OpenAlex, so the list was saved by hand, verbatim, and each
work was classified by the author of the screen (see columns screened_from and
category):
  screened_from  title     : title only (the title shows the work is about something
                             else, e.g. COVID-19 machine learning or climate);
                 abstract  : title and abstract;
                 full_text : the paper was read.
  category       cites_only    : cites the paper without using its estimator;
                 applies_proxy : uses the estimator (or an index built on it) as a
                                 measure of the susceptible pool;
                 tests_proxy   : tests, extends or critiques the estimator.
This script tallies the classification and checks the file; it makes no judgement.

Checks (stop with a clear error)
  C1 41 works, no duplicated OpenAlex id, every row with a valid year, category and
     screening level;
  C2 every work classified 'applies_proxy' or 'tests_proxy' was screened from at least
     its abstract;
  C3 the two works that the manuscript cites as applying the proxy are classified so.
Output: data/derived/s6_citation_screen.csv (counts by category and screening level)
Run from the project root:  python scripts/s6_citation_screen.py
"""
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "data", "raw", "openalex", "rs2019_citing_2026-12-13.csv")
OUT = os.path.join(ROOT, "data", "derived", "s6_citation_screen.csv")
N_OPENALEX = 41
CATS = {"cites_only", "applies_proxy", "tests_proxy"}
LEVELS = {"title", "abstract", "full_text"}

d = pd.read_csv(F, dtype=str)
if len(d) != N_OPENALEX or d.openalex_id.duplicated().any():
    sys.exit(f"STOP C1: expected {N_OPENALEX} distinct works, found {len(d)}")
if not (d.category.isin(CATS).all() and d.screened_from.isin(LEVELS).all()
        and d.year.astype(int).between(2019, 2026).all()):
    sys.exit("STOP C1: invalid category, screening level or year")
strong = d[d.category != "cites_only"]
if (strong.screened_from == "title").any():
    sys.exit("STOP C2: a work classified as using or testing the proxy was screened from its title only")
need = {"10.1111/ele.13652", "10.1016/j.scitotenv.2022.160553"}
if not need <= set(d[d.category == "applies_proxy"].doi):
    sys.exit("STOP C3: Nova et al. 2021 and Ni et al. 2023 must be classified as applying the proxy")
print("C1-C3 passed")
tab = d.groupby(["category", "screened_from"]).size().rename("works").reset_index()
tot = pd.DataFrame([dict(category="all", screened_from="all", works=len(d))])
pd.concat([tab, tot]).to_csv(OUT, index=False)
print(tab.to_string(index=False))
print(f"{len(d)} citing works; applies_proxy {int((d.category == 'applies_proxy').sum())}, "
      f"tests_proxy {int((d.category == 'tests_proxy').sum())}; "
      f"COVID-19 titles {int(d.title.str.contains('COVID|coronavirus|SARS-CoV', case=False).sum())}")
