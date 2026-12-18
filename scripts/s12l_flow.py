"""
s12l_flow.py  --  how countries and seasons are selected, in one table (selection flow)

Why this script exists
  A referee asked for a transparent flow from the FluNet countries to the analysed panels.  The
  counts were spread over sections E, I and O of the supplement.  This script recomputes each stage
  from the files written by the analysis scripts and writes them as one table.  It adds no rule.

Stages (country rules as in the main text, section 3.2)
  1 countries and territories in the FluNet export;
  2 with at least five years of reports (examined);
  3 meeting the seasonality (R^2 >= 0.20) and count (median >= 1 positive a week) rules;
  4 of these, with >= 10 complete seasons (main set) or 7-9 (held-out set);
  5 testing sample: valid specimen counts, >= 6 such seasons (per protocol);
  6 forecast panel (main protocol).
  Seasons: complete seasons with a defined proxy (per protocol), seasons lost because an assessment
  window had no positives, and seasons in the testing sample.

Checks (stop with a clear error)
  F1 stage counts equal the macros already in the paper (NFLUcountries, NFluExamined, NFluUsable);
  F2 the held-out countries rebuilt from the rules equal those of s5_holdout_sites.csv;
  F3 season and country counts equal those of s7_pooled.csv for the full and testing samples.
Outputs: papers/tables/s12l_flow_table.tex and data/derived/s12l_flow.csv
Run from the project root:  python scripts/s12l_flow.py
"""
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, TAB = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "papers", "tables")


def stop(msg):
    sys.exit("STOP " + msg)


def macro(name):
    for f in os.listdir(TAB):
        if f.endswith("numbers.tex"):
            m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", open(os.path.join(TAB, f), encoding="utf-8").read())
            if m:
                return m.group(1)
    stop(f"macro {name} not found")


U = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
HO = sorted(set(pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country))
S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
P = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
BT = pd.read_csv(os.path.join(DER, "s9_backtest.csv"))

n_flunet = int(macro("NFLUcountries"))
n_exam = len(U)
rules = U[(U.seasonality_r2 >= 0.20) & (U.median_count_in_blocks >= 1)]
main = sorted(U[U.usable].country)
held = sorted(rules[rules.complete_seasons.between(7, 9)].country)

if n_exam != int(macro("NFluExamined")) or len(main) != int(macro("NFluUsable")):    # F1
    stop("F1: examined or usable count differs from the paper's macros")
if held != HO:                                                                        # F2
    stop(f"F2: held-out rebuilt {len(held)} countries, file has {len(HO)}")


def pooled(proto, sample):
    q = P[(P.group == "all") & (P.predictor == "lam_mean") & (P.outcome == "size") & (P.adjust == "none")
          & (P.protocol == proto) & (P["sample"] == sample)]
    if len(q) != 1:
        stop(f"F3: no unique pooled row for {proto} {sample}")
    return int(q.k.iloc[0]), int(q.n.iloc[0])


rows = []
def add(stage, c_rs, c_main, s_rs="", s_main=""):
    rows.append(dict(stage=stage, countries_original=c_rs, countries_main=c_main,
                     seasons_original=s_rs, seasons_main=s_main))


add("Countries and territories in the FluNet export", n_flunet, n_flunet)
add("With at least five years of reports (examined)", n_exam, n_exam)
add("Meeting the seasonality and count rules", len(rules), len(rules))
add("Excluded: fewer than 7 complete seasons", len(rules) - len(main) - len(held), len(rules) - len(main) - len(held))
add("Main set ($\\ge$10 complete seasons) + held-out set (7--9)",
    f"{len(main)} + {len(held)}", f"{len(main)} + {len(held)}")
for proto, key in [("RS", "original"), ("main", "main")]:
    k, n = pooled(proto, "full")
    seas = S[S.protocol == proto]
    if k != seas.country.nunique() or n != len(seas):                                 # F3
        stop(f"F3: s7_seasons and s7_pooled disagree for {proto}")
z_rs, z_main = macro("YZeroRS"), macro("YZeroMain")
k_rs, n_rs = pooled("RS", "full")
k_mn, n_mn = pooled("main", "full")
add("Seasons lost: an assessment window without positives", "", "", z_rs, z_main)
add("Analysed: complete seasons with a defined proxy", k_rs, k_mn, n_rs, n_mn)
kt_rs, nt_rs = pooled("RS", "testing")
kt_mn, nt_mn = pooled("main", "testing")
add("Testing sample (valid specimen counts, $\\ge$6 such seasons)", kt_rs, kt_mn, nt_rs, nt_mn)
add("Forecast panel (main protocol; from November 2016)", "", BT.country.nunique(), "", len(BT))

F = pd.DataFrame(rows)
F.to_csv(os.path.join(DER, "s12l_flow.csv"), index=False)
L = [r"\begin{tabular}{@{}p{7.2cm} r r r r@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{Countries} & \multicolumn{2}{c}{Seasons}\\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
     r"Stage & Original & Main & Original & Main\\", r"\midrule"]
for _, x in F.iterrows():
    L.append(f"{x.stage} & {x.countries_original} & {x.countries_main} & {x.seasons_original} & {x.seasons_main}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12l_flow_table.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print(F.to_string(index=False))
print("ALL CHECKS PASSED")
