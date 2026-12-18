"""
s12c_make_tables.py  --  numbers and tables for the Stage 12c revision
=====================================================================
Reads
  data/derived/s12c_overdispersion_summary.csv    (s12c_overdispersion.py)
  data/derived/s12c_overdispersion_countries.csv  (s12c_overdispersion.py)
  data/derived/s12_heterogeneity.csv              (s12_checks.py, Part H)
  papers/tables/s12_main_table.tex                (s12_make_tables.py)
Writes
  papers/tables/s12c_numbers.tex      LaTeX macros (prefix Od, HtI)
  papers/tables/s12c_od_table.tex     supplement table: overdispersion, data against simulation
  papers/tables/s12c_main_table.tex   Table 1 of the manuscript with one heterogeneity row (I^2 of the
                                      proxy) added to each analysis block
Checks (stop with a clear error)
  T1 every macro is finite and has a letters-only name;
  T2 the I^2 values put into Table 1 equal those in s12_heterogeneity.csv to the shown precision,
     and Table 1 has exactly four analysis blocks;
  T3 the data's median lies between the Poisson-report and size-5 simulations under both protocols
     (the result that the text states; if a rerun changes it, the text must change too).
Run from the project root:  python scripts/s12c_make_tables.py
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


mac = {}
S = pd.read_csv(os.path.join(DER, "s12c_overdispersion_summary.csv"))
C = pd.read_csv(os.path.join(DER, "s12c_overdispersion_countries.csv"))
PN = {"RS": "RS", "main": "Main"}
for proto, P in PN.items():
    g = S[S.protocol == proto].set_index("source")
    dm, po, nb = g.loc["data", "median"], g.loc["sim_poisson"], g.loc["sim_nb5"]
    if not (po.hi < dm < nb.lo):
        stop(f"T3: {proto}: data median {dm:.3f} is not between the Poisson ({po.hi:.3f}) and size-5 ({nb.lo:.3f}) ranges")
    mac[f"Od{P}Data"] = f2(dm)
    mac[f"Od{P}Pois"] = f2(po["median"])
    mac[f"Od{P}NbFive"] = f2(nb["median"])
    mac[f"Od{P}Theta"] = f"{g.loc['theta_equivalent', 'median']:.0f}"
    mac[f"Od{P}K"] = str(int((C.protocol == proto).sum()))
    q = C[C.protocol == proto].phi
    mac[f"Od{P}QLo"], mac[f"Od{P}QHi"] = f2(q.quantile(0.25)), f2(q.quantile(0.75))
mac["OdReps"] = str(int(S.reps.dropna().iloc[0]))

# supplement table
lab = {"sim_poisson": "Poisson reports", "sim_nb40": "Negative binomial, size 40",
       "sim_nb20": "Negative binomial, size 20", "sim_nb10": "Negative binomial, size 10",
       "sim_nb5": "Negative binomial, size 5"}
L = [r"\begin{tabular}{@{}l l l@{}}", r"\toprule",
     r"Source & Original influenza protocol & Main protocol\\", r"\midrule"]
gR, gM = (S[S.protocol == p].set_index("source") for p in ["RS", "main"])
L.append(f"FluNet data (median over countries) & {f2(gR.loc['data', 'median'])} ({mac['OdRSK']}) & "
         f"{f2(gM.loc['data', 'median'])} ({mac['OdMainK']})" + r"\\")
L.append(r"\addlinespace")
for src in ["sim_poisson", "sim_nb40", "sim_nb20", "sim_nb10", "sim_nb5"]:
    a, b = gR.loc[src], gM.loc[src]
    L.append(f"Coupled model, {lab[src]} & {f2(a['median'])} [{f2(a.lo)}, {f2(a.hi)}] & "
             f"{f2(b['median'])} [{f2(b.lo)}, {f2(b.hi)}]" + r"\\")
L.append(r"\addlinespace")
L.append(f"Size matching the data & {mac['OdRSTheta']} & {mac['OdMainTheta']}" + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s12c_od_table.tex"), "w").write("\n".join(L) + "\n")

# Table 1 with I^2 of the proxy in each block
H = pd.read_csv(os.path.join(DER, "s12_heterogeneity.csv"))
H = H[H.predictor == "lam_mean"].set_index(["protocol", "adjust"])
T1 = open(os.path.join(TAB, "s12_main_table.tex")).read()
blocks = T1.split(r"\addlinespace")
if len(blocks) != 4:
    stop(f"T2: Table 1 has {len(blocks)} blocks, expected 4")
out = []
for blk, adj in zip(blocks, ["none", "year", "B", "B_year"]):
    iR, iM = 100 * H.loc[("RS", adj), "I2"], 100 * H.loc[("main", adj), "I2"]
    row = f" & $I^2$ of $\\langle\\hat\\lambda\\rangle$ & {iR:.0f}\\,\\% & {iM:.0f}\\,\\%\\\\\n"
    if adj == "B_year":
        if blk.count(r"\bottomrule") != 1:
            stop("T2: unexpected end of Table 1")
        blk = blk.replace(r"\bottomrule", row + r"\bottomrule")
    else:
        blk = blk.rstrip("\n") + "\n" + row
    out.append(blk)
new = r"\addlinespace".join(out)
open(os.path.join(TAB, "s12c_main_table.tex"), "w").write(new)
shown = re.findall(r"\$I\^2\$ of .*? & (\d+)\\,\\% & (\d+)\\,\\%", new)
exp = [(f"{100 * H.loc[('RS', a), 'I2']:.0f}", f"{100 * H.loc[('main', a), 'I2']:.0f}") for a in ["none", "year", "B", "B_year"]]
if shown != exp:
    stop(f"T2: I^2 rows {shown} differ from s12_heterogeneity.csv {exp}")

for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k) or "nan" in str(v).lower() or "inf" in str(v).lower():
        stop(f"T1: macro {k} = {v}")
with open(os.path.join(TAB, "s12c_numbers.tex"), "w") as h:
    h.write("% written by scripts/s12c_make_tables.py -- do not edit\n")
    for k, v in sorted(mac.items()):
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros written; Table 1 I^2 rows: {shown}")
print("ALL CHECKS PASSED")
