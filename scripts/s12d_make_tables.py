"""
s12d_make_tables.py  --  numbers and tables for the Stage 12d revision
=====================================================================
Reads
  data/derived/s12d_matched_theta.csv    (s12d_matched_theta.py)
  data/derived/s12d_year_dependence.csv  (s12d_year_dependence.py)
  data/derived/s12d_year_anova.csv       (s12d_year_dependence.py)
Writes
  papers/tables/s12d_numbers.tex       LaTeX macros (prefixes Th, Yd)
  papers/tables/s12d_theta_table.tex   supplement table: matched model at the measured overdispersion and over a range
  papers/tables/s12d_yeardep_table.tex supplement table: pooled results with country and two-way clustered intervals
Checks (stop with a clear error)
  M1 every macro is finite and has a letters-only name;
  M2 the theta file holds, for both protocols, the measured size with all three scenarios and the
     sizes 10, 20, 40 for the coupled model, each with the four adjustments;
  M3 the data values in both files agree with each other (same pooled data).
Run from the project root:  python scripts/s12d_make_tables.py
"""
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables")
PN = {"RS": "RS", "main": "Main"}


def stop(msg):
    sys.exit("STOP " + msg)


def f2(x):
    s = f"{x:.2f}"
    return s.replace("-", r"\ensuremath{-}") if s.startswith("-") else s


def f3(x):
    return f"{x:.3f}"


def fq(x):
    """Normal-approximation p: values that round to zero are shown as below 0.001."""
    return r"$<$0.001" if x < 0.0005 else f"{x:.3f}"


def fp(x, n=200):
    """Monte Carlo one-sided p: zero exceedances of n replicates is reported as below 1/n, not as 0."""
    return r"$<$0.005" if x == 0 else f"{x:.3f}"


mac = {}
T = pd.read_csv(os.path.join(DER, "s12d_matched_theta.csv"))
Y = pd.read_csv(os.path.join(DER, "s12d_year_dependence.csv"))
A = pd.read_csv(os.path.join(DER, "s12d_year_anova.csv"))

# M2
for proto in PN:
    g = T[T.protocol == proto]
    meas = g[g.measured].theta.unique()
    if len(meas) != 1 or set(g[g.theta == meas[0]].scenario) != {"coupled", "uncoupled", "artefact"}:
        stop(f"M2: {proto}: measured size missing or incomplete")
    if not {10, 20, 40} <= set(g[g.scenario == "coupled"].theta):
        stop(f"M2: {proto}: range 10, 20, 40 incomplete")
    if (g.groupby(["theta", "scenario"]).adjust.nunique() < 4).any():
        stop(f"M2: {proto}: an adjustment is missing")

L = T[T.predictor == "lam_mean"]
cplB = []
for proto, P in PN.items():
    g = L[L.protocol == proto]
    th = int(g[g.measured].theta.iloc[0])
    mac[f"Th{P}Meas"] = str(th)
    for adj, A_ in [("B", "B"), ("B_year", "BY")]:
        r = g[(g.measured) & (g.scenario == "coupled") & (g.adjust == adj)].iloc[0]
        mac[f"ThCpl{P}{A_}"] = f2(r.sim_mean)
        mac[f"ThCpl{P}{A_}P"] = fp(r.p_low)
        if adj == "B":
            cplB.append(r.sim_mean)
        a = g[(g.measured) & (g.scenario == "artefact") & (g.adjust == adj)].iloc[0]
        mac[f"ThArt{P}{A_}"] = f2(a.sim_mean)
        u = g[(g.measured) & (g.scenario == "uncoupled") & (g.adjust == adj)].iloc[0]
        mac[f"ThUnc{P}{A_}P"] = fp(u.p_low)
    rng_ = g[(g.scenario == "coupled") & g.adjust.isin(["B", "B_year"])]
    mac[f"ThRange{P}PMax"] = f3(rng_.p_low.max())
    mac[f"ThRange{P}MeanMin"] = f2(rng_[rng_.adjust == "B"].sim_mean.min())
    mac[f"ThRange{P}MeanMax"] = f2(rng_[rng_.adjust == "B"].sim_mean.max())
mac["ThCplBMin"], mac["ThCplBMax"] = f2(min(cplB)), f2(max(cplB))

# M3
for proto in PN:
    for adj in ["none", "B", "B_year"]:
        a = L[(L.protocol == proto) & (L.adjust == adj)].data.iloc[0]
        b = Y[(Y.protocol == proto) & (Y.predictor == "lam_mean") & (Y.adjust == adj)].r.iloc[0]
        if abs(a - b) > 1e-9:
            stop(f"M3: {proto} {adj}: data values differ ({a} vs {b})")

for proto, P in PN.items():
    for adj, A_ in [("B", "B"), ("B_year", "BY"), ("none", "Raw")]:
        r = Y[(Y.protocol == proto) & (Y.predictor == "lam_mean") & (Y.adjust == adj)].iloc[0]
        mac[f"Yd{P}{A_}Lo"], mac[f"Yd{P}{A_}Hi"] = f2(r.twoway_lo), f2(r.twoway_hi)
        mac[f"YdP{P}{A_}"] = f3(r.p_sim_dependent)
        mac[f"YdVr{P}{A_}"] = f"{r.var_ratio:.1f}"
    for var, V in [("size", "Size"), ("lam_mean", "Lam"), ("mean_I", "I")]:
        r = A[(A.protocol == proto) & (A.variable == var)].iloc[0]
        mac[f"YdShare{P}{V}"] = f"{100 * r.year_adj_r2:.0f}"
        mac[f"YdShareP{P}{V}"] = f3(r.perm_p)
vr = Y[Y.predictor == "lam_mean"].var_ratio
mac["YdVrLamMin"], mac["YdVrLamMax"] = f"{vr.min():.1f}", f"{vr.max():.1f}"
vi = Y[Y.predictor == "mean_I"].var_ratio
mac["YdVrIMin"], mac["YdVrIMax"] = f"{vi.min():.1f}", f"{vi.max():.1f}"
mac["YdYears"] = str(int(A.years.max()))

# theta table
ADJN = {"none": "none", "year": "year", "B": "$B$", "B_year": "$B$ and year"}
rows = [r"\begin{tabular}{@{}l l l l l l@{}}", r"\toprule",
        r"Protocol & Size $\theta$ & Scenario & Adjustment & Data & Model mean [2.5th, 97.5th]; one-sided $p$\\", r"\midrule"]
for proto in PN:
    g = L[L.protocol == proto].copy()
    g["o"] = g.scenario.map({"coupled": 0, "uncoupled": 1, "artefact": 2})
    first = True
    for (th, o), h in g.sort_values(["theta", "o"]).groupby(["theta", "o"], sort=True):
        for adj in ["none", "year", "B", "B_year"]:
            r = h[h.adjust == adj].iloc[0]
            lab = f"{int(th)}" + (" (measured)" if r.measured else "")
            pname = {"RS": "Original", "main": "Main"}[proto] if first else ""
            rows.append(f"{pname} & {lab} & {r.scenario.capitalize()} & {ADJN[adj]} & {f2(r.data)} & "
                        f"{f2(r.sim_mean)} [{f2(r.sim_lo)}, {f2(r.sim_hi)}]; {fp(r.p_low)}" + r"\\")
            first = False
    rows.append(r"\addlinespace")
rows[-1] = r"\bottomrule"
rows.append(r"\end{tabular}")
open(os.path.join(TAB, "s12d_theta_table.tex"), "w").write("\n".join(rows) + "\n")

# year dependence table
PREDN = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$"}
rows = [r"\begin{tabular}{@{}l l l l l l l l@{}}", r"\toprule",
        r"Protocol & Predictor & Adjustment & $r$ & Country-clustered 95\,\% & Two-way 95\,\% & Variance ratio & $p$ vs coupled: indep.\ / two-way\\",
        r"\midrule"]
for proto in PN:
    for pred in ["lam_mean", "mean_I"]:
        for adj in ["none", "B", "B_year"]:
            r = Y[(Y.protocol == proto) & (Y.predictor == pred) & (Y.adjust == adj)].iloc[0]
            rows.append(f"{ {'RS': 'Original', 'main': 'Main'}[proto]} & {PREDN[pred]} & {ADJN[adj]} & {f2(r.r)} & "
                        f"[{f2(r.country_lo)}, {f2(r.country_hi)}] & [{f2(r.twoway_lo)}, {f2(r.twoway_hi)}] & "
                        f"{r.var_ratio:.1f} & {fq(r.p_sim_normal)} / {fq(r.p_sim_dependent)}" + r"\\")
    rows.append(r"\addlinespace")
rows[-1] = r"\bottomrule"
rows.append(r"\end{tabular}")
open(os.path.join(TAB, "s12d_yeardep_table.tex"), "w").write("\n".join(rows) + "\n")

for k, v in mac.items():
    if not re.fullmatch(r"[A-Za-z]+", k) or "nan" in str(v).lower() or "inf" in str(v).lower():
        stop(f"M1: macro {k} = {v}")
with open(os.path.join(TAB, "s12d_numbers.tex"), "w") as h:
    h.write("% written by scripts/s12d_make_tables.py -- do not edit\n")
    for k, v in sorted(mac.items()):
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros written")
print("ALL CHECKS PASSED")
