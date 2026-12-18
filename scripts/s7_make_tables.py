"""
s7_make_tables.py  --  Stage 9 tables and number macros for the manuscript and supplement
=======================================================================================
Reads the outputs of s7_robustness.py and s7_sim_decline.py and writes
  papers/tables/s7_main_table.tex      Table 2 of the manuscript (three protocols, all countries)
  papers/tables/s7_groups_table.tex    ESM: every pooled value by protocol and country group
  papers/tables/s7_forward_table.tex   ESM: forward-in-time test, both scalings
  papers/tables/s7_decline_table.tex   ESM: ranking on falling counts
  papers/tables/s7_numbers.tex         \\newcommand macros for every number quoted in the text
Macro names: Z + protocol (Main, RS, Dyn) + group (All, Mn, Ho) + analysis
  (Raw = full sample, raw; Yr = full sample given year; TRaw = specimen subset, raw;
   B = given pre-season tests; BY = given B and year; BT = given B and outcome tests)
  + predictor (Lam, I, G) [+ Lo/Hi for the 95 % interval, K for countries, Ps for the
  circular-shift p].  ZL... = log size given B.  ZF + protocol + (Raw, Yr, B) + predictor
  [+ Un for unscaled] = forward-in-time.  ZC + protocol + group + (Diff, Lo, Hi) =
  bootstrap difference r(<lambda>) - r(<I>).  ZSD + level + c + predictor = decline simulation.
Checks: M1 every macro value is finite; M2 every macro name is unique and letters only;
M3 the table values equal the CSV values they come from (spot-checked).
Run from the project root:  python scripts/s7_make_tables.py
"""
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER, TAB = os.path.join(ROOT, "data", "derived"), os.path.join(ROOT, "papers", "tables")
P = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
C = pd.read_csv(os.path.join(DER, "s7_compare.csv"))
F = pd.read_csv(os.path.join(DER, "s7_forward.csv"))
V = pd.read_csv(os.path.join(DER, "s7_verdicts.csv"))
SD = pd.read_csv(os.path.join(DER, "s7_sim_decline.csv"))
PROTO = {"main": "Main", "RS": "RS", "dyn": "Dyn"}
GRP = {"all": "All", "main": "Mn", "holdout": "Ho"}
ADJ = {("full", "none"): "Raw", ("full", "year"): "Yr", ("testing", "none"): "TRaw",
       ("testing", "B"): "B", ("testing", "B_year"): "BY", ("testing", "B_T"): "BT",
       ("full", "prev"): "Pv", ("testing", "prev"): "TPv", ("testing", "B_prev"): "BPv"}
PRD = {"lam_mean": "Lam", "mean_I": "I", "G_hat": "G", "log_prev": "Prev"}
LBL = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$", "G_hat": r"$\hat G$",
       "log_prev": "Previous size"}


def f2(x):
    s = f"{x:.2f}"
    s = "0.00" if s == "-0.00" else s
    return s.replace("-", r"\ensuremath{-}")


def fp(p):
    return r"$<$0.001" if p < 0.001 else (f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def cell(r, lo, hi):
    return f"{f2(r)} [{f2(lo)}, {f2(hi)}]"


def row(proto, grp, sample, adj, pred, outcome="size"):
    q = P[(P.protocol == proto) & (P.group == grp) & (P["sample"] == sample) & (P.adjust == adj)
          & (P.outcome == outcome) & (P.predictor == pred)]
    return q.iloc[0] if len(q) else None


def frow(proto, adj, pred, scaling="standardised", grp="all"):
    q = F[(F.protocol == proto) & (F.group == grp) & (F.adjust == adj) & (F.predictor == pred) & (F.scaling == scaling)]
    return q.iloc[0] if len(q) else None


mac = {}
for (sample, adj), A in ADJ.items():
    for proto, Pn in PROTO.items():
        for grp, Gn in GRP.items():
            for pred, Pr in PRD.items():
                x = row(proto, grp, sample, adj, pred)
                if x is None:
                    continue
                base = f"Z{Pn}{Gn}{A}{Pr}"
                mac[base], mac[base + "Lo"], mac[base + "Hi"] = f2(x.r), f2(x.lo), f2(x.hi)
                mac[base + "K"] = str(int(x.k))
                mac[base + "Ps"] = fp(x.p_shift)
for proto, Pn in PROTO.items():
    for pred, Pr in list(PRD.items())[:3]:
        x = row(proto, "all", "testing", "B", pred, "log size")
        mac[f"ZL{Pn}{Pr}"], mac[f"ZL{Pn}{Pr}Lo"], mac[f"ZL{Pn}{Pr}Hi"] = f2(x.r), f2(x.lo), f2(x.hi)
        for adj, A in (("none", "Raw"), ("year", "Yr"), ("B", "B")):
            for sc, suf in (("standardised", ""), ("unscaled", "Un")):
                x = frow(proto, adj, pred, sc)
                if x is None:
                    continue
                b = f"ZF{Pn}{A}{Pr}{suf}"
                mac[b], mac[b + "Lo"], mac[b + "Hi"] = f2(x.r), f2(x.lo), f2(x.hi)
                mac[b + "K"], mac[b + "N"], mac[b + "P"] = str(int(x.k)), str(int(x.n)), fp(x.p_shuffle)
    for grp, Gn in GRP.items():
        for adj, An in (("none", ""), ("year", "Yr"), ("prev", "Pv"), ("B", "B")):
            q = C[(C.protocol == proto) & (C.group == grp) & (C.adjust == adj)]
            if len(q) == 0:
                continue
            x = q.iloc[0]
            b = f"ZC{Pn}{Gn}{An}"
            mac[b + "Diff"], mac[b + "Lo"], mac[b + "Hi"], mac[b + "K"] = f2(x["diff"]), f2(x.lo), f2(x.hi), str(int(x.k))
LEV = {5: "Five", 30: "Thirty", 250: "TwoFifty"}
CC = {0.0: "Zero", 0.5: "Half", 1.0: "One"}
for _, x in SD.iterrows():
    b = f"ZSD{LEV[int(x.level)]}{CC[float(x.c)]}"
    mac[b + "Lam"], mac[b + "I"], mac[b + "G"] = f2(x.rs_lam), f2(x.rs_meanI), f2(x.rs_G)
    mac[b + "Med"] = f"{x.median_count:.0f}"
mac["ZSDLamMin"], mac["ZSDLamMax"] = f2(SD.rs_lam.min()), f2(SD.rs_lam.max())
mac["ZSDIMin"], mac["ZSDIMax"] = f2(SD.rs_meanI.min()), f2(SD.rs_meanI.max())
mac["ZSDGMin"], mac["ZSDGMax"] = f2(SD.rs_G.min()), f2(SD.rs_G.max())
# power of the held-out test under the OBSERVED heterogeneity (referee point M9): the
# standard error is read off the held-out DerSimonian-Laird interval, which includes tau^2
from scipy.stats import norm
H5 = pd.read_csv(os.path.join(DER, "s5_holdout_pooled.csv"))
hg = H5[(H5.predictor == "G_hat") & (H5.correlation == "partial_given_year")].iloc[0]
se_tau = (np.arctanh(hg.hi95) - np.arctanh(hg.lo95)) / (2 * 1.96)
T4 = pd.read_csv(os.path.join(DER, "s4b_trend_partial.csv"))
r_star = T4[(T4.analysis == "main") & (T4.disease == "influenza") & (T4.predictor == "G_hat")].pooled_partial.iloc[0]
mac["ZHOseTau"] = f"{se_tau:.3f}"
mac["ZHOpowFullTau"] = f"{norm.cdf(np.arctanh(r_star) / se_tau - 1.96):.2f}"
mac["ZHOpowHalfTau"] = f"{norm.cdf(np.arctanh(r_star / 2) / se_tau - 1.96):.2f}"
mac["ZNperm"], mac["ZNboot"] = "2\\,000", "2\\,000"
mac["ZSeasonsTotal"] = str(int(pd.read_csv(os.path.join(DER, "s7_seasons.csv")).shape[0]))
for _, v in V.iterrows():
    Pn = PROTO[v.protocol]
    mac[f"ZVOne{Pn}"], mac[f"ZVTwo{Pn}"], mac[f"ZVThree{Pn}"] = v.R1, v.R2, v.R3

# M1, M2
for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k):
        sys.exit(f"STOP M2: macro name {k} is not letters only")
    if "nan" in str(v).lower():
        sys.exit(f"STOP M1: macro {k} is not finite")
with open(os.path.join(TAB, "s7_numbers.tex"), "w") as h:
    h.write("% written by scripts/s7_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------------------------------------------------------- Table 2 (manuscript)
MAINP = ["RS", "main"]                      # original protocol first; dynamic onset and the other
L = [r"\begin{tabular}{@{}l l l l@{}}", r"\toprule",   # adjustments are in ESM table s-groups
     r"Analysis & Predictor & Original influenza protocol & Main protocol\\", r"\midrule"]
blocks = [("Raw", "full", "none"), ("Given year", "full", "year"),
          ("Given pre-season tests ($B$)", "testing", "B"), ("Given $B$ and year", "testing", "B_year")]
for title, sample, adj in blocks:
    for i, pred in enumerate(["lam_mean", "mean_I"]):
        cells = []
        for proto in MAINP:
            x = row(proto, "all", sample, adj, pred)
            cells.append(cell(x.r, x.lo, x.hi) + f" ({int(x.k)})" if x is not None else "--")
        L.append(f"{title if i == 0 else ''} & {LBL[pred]} & " + " & ".join(cells) + r"\\")
    if adj in ("none", "year", "B"):
        cells = []
        for proto in MAINP:
            q = C[(C.protocol == proto) & (C.group == "all") & (C.adjust == adj)]
            cells.append(cell(q.iloc[0]["diff"], q.iloc[0].lo, q.iloc[0].hi) if len(q) else "--")
        L.append(r" & Difference & " + " & ".join(cells) + r"\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(os.path.join(TAB, "s7_main_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- ESM: by group
L = [r"\begin{longtable}{@{}l l l l l l l@{}}",
     r"\caption{Every pooled correlation of the post hoc analyses with next-season size, by protocol, country group and adjustment (DerSimonian--Laird $r$ [95\,\% interval]; $k$ countries; $p_{\rm shift}$: circular-shift permutation $p$). All seasons: every season; specimen sample: seasons with valid specimen counts (the testing sample); $B$: log specimens tested in the assessment period; $T$: in the outcome period; previous size: log size of the previous season (consecutive seasons only). File \texttt{data/derived/s7\_pooled.csv}.}\label{tab:s-groups}\\",
     r"\toprule", r"Protocol & Group & Analysis & Predictor & $k$ & $r$ [95\,\% interval] & $p_{\rm shift}$\\",
     r"\midrule", r"\endfirsthead", r"\toprule",
     r"Protocol & Group & Analysis & Predictor & $k$ & $r$ [95\,\% interval] & $p_{\rm shift}$\\",
     r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
GN = {"main": "Main 15", "holdout": "Held-out 15", "all": "All 30"}
# readable labels for the table (fourth review: no internal codes); ADJ keeps the macro codes
ADJ_SHOW = {("full", "none"): "Raw, all seasons", ("full", "year"): "Given year", ("testing", "none"): "Raw, specimen sample",
            ("testing", "B"): "Given $B$", ("testing", "B_year"): "Given $B$, year", ("testing", "B_T"): "Given $B$, $T$",
            ("full", "prev"): "Given previous size", ("testing", "prev"): "Given previous size, specimen sample",
            ("testing", "B_prev"): "Given $B$, previous size"}
PN = {"main": "Main", "RS": "Original", "dyn": "Dynamic"}
for proto in PROTO:
    for grp in ["main", "holdout", "all"]:
        for (sample, adj), A in ADJ.items():
            for pred in PRD:
                x = row(proto, grp, sample, adj, pred)
                if x is None:
                    continue
                L.append(f"{PN[proto]} & {GN[grp]} & {ADJ_SHOW[(sample, adj)]} & {LBL[pred]} & {int(x.k)} & {cell(x.r, x.lo, x.hi)} & {fp(x.p_shift)}\\\\")
        L.append(r"\addlinespace")
L.append(r"\end{longtable}")
open(os.path.join(TAB, "s7_groups_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- ESM: forward in time
L = [r"\begin{tabular}{@{}l l l l l l@{}}", r"\toprule",
     r"Protocol & Adjustment & Predictor & Countries / seasons & Standardised: $r$ [95\,\%], $p$ & Unscaled: $r$ [95\,\%], $p$\\",
     r"\midrule"]
for proto in PROTO:
    for adj, nm in (("none", "none"), ("year", "year"), ("B", "pre-season tests")):
        for pred in ["lam_mean", "mean_I", "G_hat"]:
            a, b = frow(proto, adj, pred), frow(proto, adj, pred, "unscaled")
            if a is None:
                continue
            L.append(f"{PN[proto]} & {nm} & {LBL[pred]} & {int(a.k)} / {int(a.n)} & {cell(a.r, a.lo, a.hi)}, {fp(a.p_shuffle)} & "
                     f"{cell(b.r, b.lo, b.hi)}, {fp(b.p_shuffle)}\\\\")
    L.append(r"\addlinespace")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(os.path.join(TAB, "s7_forward_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- ESM: decline simulation
L = [r"\begin{tabular}{@{}r r r r r r@{}}", r"\toprule",
     r"Import level & $c$ & Median count & $\langle\hat\lambda\rangle$ & $\langle I\rangle$ & $\hat G$\\", r"\midrule"]
for _, x in SD.iterrows():
    L.append(f"{int(x.level)} & {x.c:g} & {x.median_count:.0f} & {f2(x.rs_lam)} & {f2(x.rs_meanI)} & {f2(x.rs_G)}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s7_decline_table.tex"), "w").write("\n".join(L) + "\n")

# M3 spot checks
x = row("RS", "all", "testing", "B", "lam_mean")
if mac["ZRSAllBLam"] != f2(x.r) or cell(x.r, x.lo, x.hi) not in open(os.path.join(TAB, "s7_main_table.tex")).read():
    sys.exit("STOP M3: Table 2 or macro differs from s7_pooled.csv")
print(f"{len(mac)} macros written")
print("ALL CHECKS PASSED")
