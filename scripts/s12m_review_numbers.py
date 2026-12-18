"""
s12m_review_numbers.py  --  numbers added in answer to the final submission audit (18 December 2026)

Why this script exists
  The final audit found four statements whose numbers were not written by any script:
  (1) the nominal held-out result for the growth term G given B, T and year (9 countries) was compared
      with the pre-specified test of G given year "in the same countries", but that test (HOG) pools all
      15 held-out countries.  Here the pre-specified test is pooled over the same 9 countries;
  (2) supplement section E listed 66 countries failing the seasonality rule and 17 failing the count rule,
      but table S6 has 155 - 60 = 95 failing; the rest have no complete assessment block, so their count
      rule cannot be evaluated.  Here that number is counted and the three reasons are checked to add up;
  (3) the strong-testing scenario was described as responding "25 times" more strongly; the code uses
      specimens ~ trend x (30 + 20 y) against trend x (300 + 4 y).  Here both ratios are read from the
      simulation script itself (slope ratio 5; slope relative to baseline 50);
  (4) the growth term given the previous season's size (16 countries) and given B and previous size
      (10 countries), from s7_pooled.csv, for the discussion.
  It reads only existing derived files and one script's constants; it runs no new analysis.

Checks (stop with a clear error)
  R1 the 9 countries are exactly those of the held-out testing sample with a defined G given B, T, year,
     and their number equals the macro TTAdjYGHoldK;
  R2 pooling all 15 held-out countries with the same function reproduces the macro HOG;
  R3 the three failure reasons together give exactly NFluExamined - 60 countries, and 60 equals the
     'Meeting the seasonality and count rules' row of s12l_flow.csv;
  R4 the strong-testing constants found in s8_sim_fullseason.py are (30, 20) and the baseline (300, 4);
  R5 the G rows of s7_pooled.csv are unique and round to the values in the supplement's table.
Outputs: papers/tables/s12m_numbers.tex and data/derived/s12m_review_numbers.csv
Run from the project root:  python scripts/s12m_review_numbers.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import ds_core as dc  # noqa: E402

DER, TAB = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "papers", "tables")


def stop(msg):
    sys.exit("STOP " + msg)


def macro(name):
    """Value of a LaTeX macro already written by an earlier script."""
    for f in sorted(os.listdir(TAB)):
        if f.endswith("numbers.tex") and f != "s12m_numbers.tex":
            m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}",
                          open(os.path.join(TAB, f), encoding="utf-8").read())
            if m:
                return m.group(1)
    stop(f"macro {name} not found")


def f2(x):
    """Two decimals with a true minus sign, as in the paper's tables."""
    s = f"{x:.2f}"
    if s == "-0.00":
        s = "0.00"
    return s.replace("-", r"\ensuremath{-}")


out, rows = {}, []

# (1) pre-specified held-out test of G given year, in the same 9 countries
T = pd.read_csv(os.path.join(DER, "s6_testing_sites.csv"))
nine = sorted(T[(T.set == "holdout") & T.pty_G_hat.notna()].country)
if len(nine) != int(macro("TTAdjYGHoldK")):
    stop(f"R1: {len(nine)} countries, macro TTAdjYGHoldK = {macro('TTAdjYGHoldK')}")
H = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv"))
if not set(nine) <= set(H.country):
    stop("R1: some of the 9 countries are not in s5_holdout_sites.csv")
r15 = dc.pooled_correlation(H.pr_G_hat, H.n_eff)
if f2(r15[0]) != macro("HOG"):
    stop(f"R2: all held-out countries give {r15[0]:.4f}, macro HOG = {macro('HOG')}")
g9 = H[H.country.isin(nine)]
r9 = dc.pooled_correlation(g9.pr_G_hat, g9.n_eff)
if r9[4] != len(nine):
    stop("R1: not every one of the 9 countries entered the pooling")
out.update(HOGnine=f2(r9[0]), HOGnineLo=f2(r9[1]), HOGnineHi=f2(r9[2]), HOGnineK=str(r9[4]))
rows.append(dict(item="G given year, pre-specified, same 9 held-out countries",
                 r=r9[0], lo=r9[1], hi=r9[2], k=r9[4]))
print(f"(1) G given year in the 9 countries: {r9[0]:.4f} [{r9[1]:.4f}, {r9[2]:.4f}]; "
      f"all {r15[4]}: {r15[0]:.4f}")

# (2) why 95 countries fail the seasonality and count rules
U = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
r2, md = U.seasonality_r2, U.median_count_in_blocks
fail_r2, fail_md, no_block = int((r2 < 0.20).sum()), int((md < 1).sum()), int(md.isna().sum())
fail_any = int(((r2 < 0.20) | (md < 1) | md.isna()).sum())
flow = pd.read_csv(os.path.join(DER, "s12l_flow.csv"))
meet = int(flow.loc[flow.stage == "Meeting the seasonality and count rules", "countries_main"].iloc[0])
if (fail_r2 != int(macro("NFluFailRtwo")) or fail_md != int(macro("NFluFailMed"))
        or fail_any != len(U) - meet or len(U) != int(macro("NFluExamined"))):
    stop(f"R3: {fail_r2}, {fail_md}, {no_block}; any {fail_any}; examined {len(U)}; meeting {meet}")
out.update(NFluNoBlock=str(no_block), NFluFailRules=str(fail_any))
rows.append(dict(item="countries with no complete assessment block", k=no_block))
rows.append(dict(item="countries failing seasonality or count rule (any reason)", k=fail_any))
print(f"(2) fail R2 {fail_r2}, fail count {fail_md}, no block {no_block}; any {fail_any} = "
      f"{len(U)} - {meet}")

# (3) strength of the strong testing response, read from the simulation code
src = open(os.path.join(ROOT, "scripts", "s8_sim_fullseason.py"), encoding="utf-8").read()
strong = re.search(r'"endotest_strong":\s*\([^()]*\(([\d.]+),\s*([\d.]+)\)\)', src)
base = re.search(r"SPEC_BASE,\s*SPEC_PER_POS\s*=\s*([\d.]+),\s*([\d.]+)", src)
if not strong or not base:
    stop("R4: testing constants not found in s8_sim_fullseason.py")
a_s, b_s = map(float, strong.groups())
a_b, b_b = map(float, base.groups())
if (a_s, b_s, a_b, b_b) != (30.0, 20.0, 300.0, 4.0):
    stop(f"R4: constants are {(a_s, b_s)} and {(a_b, b_b)}")
slope, rel = b_s / b_b, (b_s / a_s) / (b_b / a_b)
out.update(StrTestSlope=f"{slope:g}", StrTestRel=f"{rel:g}")
rows.append(dict(item="strong testing: slope ratio", r=slope))
rows.append(dict(item="strong testing: slope-to-baseline ratio", r=rel))
print(f"(3) strong testing: slope x{slope:g}, relative to baseline x{rel:g}")

# (4) growth term given the previous season's size (main protocol, all countries, size)
P = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
for key, sample, adjust in [("GPrev", "full", "prev"), ("GBPrev", "testing", "B_prev")]:
    g = P[(P.protocol == "main") & (P.group == "all") & (P["sample"] == sample)
          & (P.adjust == adjust) & (P.outcome == "size") & (P.predictor == "G_hat")]
    if len(g) != 1:
        stop(f"R5: {len(g)} rows for {key}")
    g = g.iloc[0]
    out.update({key: f2(g.r), key + "Lo": f2(g.lo), key + "Hi": f2(g.hi), key + "K": str(int(g.k))})
    rows.append(dict(item=f"G given {adjust} ({sample})", r=g.r, lo=g.lo, hi=g.hi, k=int(g.k)))
if (out["GPrev"], out["GBPrev"]) != ("0.66", "0.58"):
    stop(f"R5: {out['GPrev']}, {out['GBPrev']} differ from the supplement table")
print(f"(4) G given previous size {out['GPrev']} [{out['GPrevLo']}, {out['GPrevHi']}] "
      f"({out['GPrevK']}); given B and previous size {out['GBPrev']} ({out['GBPrevK']})")

with open(os.path.join(TAB, "s12m_numbers.tex"), "w", encoding="utf-8", newline="\n") as fh:
    fh.write("% written by scripts/s12m_review_numbers.py -- do not edit by hand\n")
    for k, v in out.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
pd.DataFrame(rows).to_csv(os.path.join(DER, "s12m_review_numbers.csv"), index=False)
print("ALL CHECKS PASSED")
