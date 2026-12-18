"""
s12g_make_tables.py  --  numbers for the Stage 12g revision (protocol variants and mixed diagnostics)
=====================================================================================================
Reads
  data/derived/s12f_protocol_sensitivity.csv  (s12f_protocol_sensitivity.py)
  data/derived/s7_pooled.csv, data/derived/s7_forward.csv  (s7_robustness.py)
Writes
  papers/tables/s12g_numbers.tex        LaTeX macros (prefixes Pv, Mx)
  papers/tables/s12g_protocol_table.tex supplement table: the proxy and mean incidence under every
                                        reading of the published protocol
Macros
  Pv...  dynamic-onset and lead variants: ranges of the raw proxy, mean incidence, given B
  Mx...  mixed post hoc diagnostics already in the supplement, for the main-text sentence:
         proxy given B and previous size; growth term given B (main protocol); forward-in-time
         growth term given B, standardised and unscaled (main protocol)
Checks (stop with a clear error)
  G1 every macro is finite and has a letters-only name;
  G2 all six protocol variants are present with raw, year, B and B_year rows and the difference;
  G3 the lead-1 original-protocol row equals the paper's raw value in s7_pooled.csv.
Run from the project root:  python scripts/s12g_make_tables.py
"""
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables")


def stop(msg):
    sys.exit("STOP " + msg)


def f2(x):
    s = f"{x:.2f}"
    return s.replace("-", r"\ensuremath{-}") if s.startswith("-") else s


R = pd.read_csv(os.path.join(DER, "s12f_protocol_sensitivity.csv"))
P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
F7 = pd.read_csv(os.path.join(DER, "s7_forward.csv"))
VAR = ["dyn5", "dyn10", "dyn10c", "dyn10_l5", "RS_lead1", "RS_lead5"]
for v in VAR:
    g = R[R.variant == v]
    need = {("none", "lam_mean"), ("year", "lam_mean"), ("B", "lam_mean"), ("B_year", "lam_mean"),
            ("none", "mean_I"), ("none", "difference")}
    if not need <= set(zip(g.adjust, g.predictor)):
        stop(f"G2: variant {v} incomplete")


# Two variants reproduce analyses already reported in the main text: RS_lead1 is the original
# protocol and dyn5 is the 5-week dynamic onset ('dyn' in s7). Their difference intervals come from a
# bootstrap, and s12f reran that bootstrap with a different seed, so the endpoints differed in the second
# decimal from Tables 1 and 3. To keep one value per quantity, we copy the stored s7 intervals here.
# Check G5 stops if the point estimates do not agree, which would mean the variants are not the same.
C7 = pd.read_csv(os.path.join(DER, "s7_compare.csv"))
for v, proto in [("RS_lead1", "RS"), ("dyn5", "dyn")]:
    c = C7[(C7.protocol == proto) & (C7.group == "all") & (C7.adjust == "none")]
    if len(c) != 1:
        stop(f"G5: no unique stored comparison for {proto}")
    c = c.iloc[0]
    m = (R.variant == v) & (R.adjust == "none") & (R.predictor == "difference")
    if abs(float(R.loc[m, "r"].iloc[0]) - c["diff"]) > 1e-6:
        stop(f"G5: {v} difference {float(R.loc[m, 'r'].iloc[0]):.6f} differs from stored {c['diff']:.6f}")
    R.loc[m, ["lo", "hi"]] = [c["lo"], c["hi"]]


def get(v, adj, pred, col="r"):
    return float(R[(R.variant == v) & (R.adjust == adj) & (R.predictor == pred)][col].iloc[0])


ref = P7[(P7.protocol == "RS") & (P7.group == "all") & (P7["sample"] == "full") & (P7.adjust == "none")
         & (P7.outcome == "size") & (P7.predictor == "lam_mean")].r.iloc[0]
if abs(ref - get("RS_lead1", "none", "lam_mean")) > 1e-9:
    stop("G3: lead-1 original protocol differs from s7_pooled.csv")

mac = {}
DYN = ["dyn10", "dyn10c", "dyn10_l5"]
raw = [get(v, "none", "lam_mean") for v in DYN]
mac["PvDynRawMin"], mac["PvDynRawMax"] = f2(min(raw)), f2(max(raw))
ks = [int(get(v, "none", "lam_mean", "k")) for v in DYN]
mac["PvDynKMin"], mac["PvDynKMax"] = str(min(ks)), str(max(ks))
mi = [get(v, "none", "mean_I") for v in DYN + ["dyn5"]]
mac["PvDynIMin"], mac["PvDynIMax"] = f2(min(mi)), f2(max(mi))
# mean incidence over all six versions (the four dynamic ones plus the fixed-onset leads 1 and 5),
# so the text can give the range for the dynamic versions and for all six separately
mi6 = mi + [get(v, "none", "mean_I") for v in ["RS_lead1", "RS_lead5"]]
mac["PvAllIMin"], mac["PvAllIMax"] = f2(min(mi6)), f2(max(mi6))
bb = [get(v, "B", "lam_mean") for v in DYN + ["dyn5"]]
mac["PvDynBMin"], mac["PvDynBMax"] = f2(min(bb)), f2(max(bb))
mac["PvDynTenRaw"] = f2(get("dyn10", "none", "lam_mean"))
mac["PvDynTenRawLo"], mac["PvDynTenRawHi"] = f2(get("dyn10", "none", "lam_mean", "lo")), f2(get("dyn10", "none", "lam_mean", "hi"))
mac["PvDynFiveRaw"] = f2(get("dyn5", "none", "lam_mean"))
mac["PvLeadFiveRaw"] = f2(get("RS_lead5", "none", "lam_mean"))
mac["PvLeadFiveRawLo"], mac["PvLeadFiveRawHi"] = f2(get("RS_lead5", "none", "lam_mean", "lo")), f2(get("RS_lead5", "none", "lam_mean", "hi"))
mac["PvLeadFiveI"] = f2(get("RS_lead5", "none", "mean_I"))
mac["PvLeadFiveDiff"] = f2(get("RS_lead5", "none", "difference"))
mac["PvLeadFiveDiffLo"], mac["PvLeadFiveDiffHi"] = f2(get("RS_lead5", "none", "difference", "lo")), f2(get("RS_lead5", "none", "difference", "hi"))
mac["PvLeadFiveB"] = f2(get("RS_lead5", "B", "lam_mean"))
mac["PvLeadFiveBLo"], mac["PvLeadFiveBHi"] = f2(get("RS_lead5", "B", "lam_mean", "lo")), f2(get("RS_lead5", "B", "lam_mean", "hi"))
diffs = [get(v, "none", "difference", "hi") for v in VAR]
mac["PvNDiffBelow"] = str(int(sum(d < 0 for d in diffs)))       # variants where mean incidence is significantly better


def p7(proto, adj, pred):
    q = P7[(P7.protocol == proto) & (P7.group == "all") & (P7["sample"] == "testing") & (P7.adjust == adj)
           & (P7.outcome == "size") & (P7.predictor == pred)]
    return q.iloc[0]


for proto, P in [("RS", "RS"), ("main", "Main")]:
    r = p7(proto, "B_prev", "lam_mean")
    mac[f"MxPrev{P}"], mac[f"MxPrev{P}Lo"], mac[f"MxPrev{P}Hi"] = f2(r.r), f2(r.lo), f2(r.hi)
for adj, A in [("B", "B"), ("B_year", "BY")]:
    r = p7("main", adj, "G_hat")
    mac[f"MxGMain{A}"], mac[f"MxGMain{A}Lo"], mac[f"MxGMain{A}Hi"] = f2(r.r), f2(r.lo), f2(r.hi)
for sc, S in [("standardised", "Std"), ("unscaled", "Uns")]:
    r = F7[(F7.protocol == "main") & (F7.group == "all") & (F7.predictor == "G_hat") & (F7.adjust == "B")
           & (F7.scaling == sc)].iloc[0]
    mac[f"MxFwdG{S}"], mac[f"MxFwdG{S}Lo"], mac[f"MxFwdG{S}Hi"] = f2(r.r), f2(r.lo), f2(r.hi)

# supplement table
LAB = {"RS_lead1": "Original windows, our onset, last window 1 week before onset (our reading)",
       "RS_lead5": "Original windows, our onset, last window 5 weeks before onset",
       "dyn5": "Dynamic onset, 5-week trailing average, lead 1",
       "dyn10": "Dynamic onset, published 10-week average (trailing), lead 1",
       "dyn10c": "Dynamic onset, published 10-week average (centred), lead 1",
       "dyn10_l5": "Dynamic onset, 10-week trailing average, lead 5"}


def cell(v, adj, pred):
    g = R[(R.variant == v) & (R.adjust == adj) & (R.predictor == pred)]
    if len(g) == 0:
        return "--"
    r = g.iloc[0]
    k = "" if pred == "difference" else f" ({int(r.k)})"
    return f"{f2(r.r)} [{f2(r.lo)}, {f2(r.hi)}]{k}"


rows = [r"\begin{tabular}{@{}p{5.6cm} l l l l@{}}", r"\toprule",
        r"Variant & $\langle\hat\lambda\rangle$ raw & $\langle I\rangle$ raw & Difference & $\langle\hat\lambda\rangle$ given $B$\\",
        r"\midrule"]
for v in ["RS_lead1", "RS_lead5", "dyn5", "dyn10", "dyn10c", "dyn10_l5"]:
    rows.append(f"{LAB[v]} & {cell(v, 'none', 'lam_mean')} & {cell(v, 'none', 'mean_I')} & "
                f"{cell(v, 'none', 'difference')} & {cell(v, 'B', 'lam_mean')}" + r"\\")
rows += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12g_protocol_table.tex"), "w").write("\n".join(rows) + "\n")

for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k) or "nan" in str(v).lower():
        stop(f"G1: macro {k} = {v}")
with open(os.path.join(TAB, "s12g_numbers.tex"), "w") as h:
    h.write("% written by scripts/s12g_make_tables.py -- do not edit\n")
    for k, v in sorted(mac.items()):
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros written")
print("ALL CHECKS PASSED")
