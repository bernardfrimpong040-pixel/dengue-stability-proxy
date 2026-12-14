"""
s4_make_tables.py  --  LaTeX tables and number macros for the Stage 3b report
============================================================================
Reads data/derived/s4_site_results.csv, s4_pooled.csv (s4_main_analysis.py) and
s4b_trend_partial.csv (s4b_trend_diagnostic.py, exploratory).
Writes papers/tables/s4_pooled_table.tex, s4_sites_table.tex, s4_trend_table.tex,
s4_numbers.tex.
Checks: E1 inputs present; E2 the 'generalises' flags equal the fixed reading
recomputed here; E3 every site in the influenza main analysis has n >= 10.
Run from the project root:  python scripts/s4_make_tables.py
"""
import os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables"); os.makedirs(TAB, exist_ok=True)


def tex_minus(s):
    """Typeset negative numbers with a true minus sign (\\ensuremath{-}, valid in text
    and in maths) instead of a hyphen; dates such as 1995-01-02 are left alone."""
    return re.sub(r"(?<![\w$.])-(?=\d)", r"\\ensuremath{-}", s)
fs = ["s4_site_results.csv", "s4_pooled.csv", "s4b_trend_partial.csv"]
for f in fs:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP E1: missing {f}")
S, P, T = (pd.read_csv(os.path.join(DER, f)) for f in fs)
Pp = P[P.correlation == "pearson"].copy()
if not ((Pp.pooled >= 0.30) & (Pp.lo95 > 0)).equals(Pp.generalises.astype(bool)):
    sys.exit("STOP E2: generalises flags disagree with the reading")
if (S[(S.analysis == "main") & (S.disease == "influenza")].n < 10).any():
    sys.exit("STOP E3: an influenza site in the main analysis has fewer than 10 seasons")

NM = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$", "G_hat": r"$\hat G$"}
AN = {"main": "Main", "main_without_low_count": "Main, no Germany/Niger",
      "RS_flu_windows": "Original influenza protocol", "positivity": "Test positivity"}
L = [r"\begin{tabular}{@{}l l l r r r c@{}}", r"\toprule",
     r"Analysis & Disease & Predictor & Pooled $r$ & 95\,\% interval & Perm.\ $p$ & Generalises\\", r"\midrule"]
for _, r in Pp.iterrows():
    L.append(f"{AN[r.analysis]} & {r.disease} & {NM[r.predictor]} & {r.pooled:.2f} & [{r.lo95:.2f}, {r.hi95:.2f}] & " +
             (f"{r.pperm_pooled:.3f}" if r.pperm_pooled >= 0.001 else "$<$0.001") + f" & {'yes' if r.generalises else 'no'}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s4_pooled_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))

m = S[S.analysis == "main"].sort_values(["disease", "site"])
L = [r"\begin{longtable}{@{}l l r r r r r@{}}",
     r"\caption{Per-site Pearson correlations with next-season size, main analysis (file \texttt{data/derived/s4\_site\_results.csv}, which also holds the Spearman values, the permutation $p$-values and the other analyses).}\label{tab:s4sites}\\",
     r"\toprule Site & Disease & Seasons & $\langle\hat\lambda\rangle$ & $\langle I\rangle$ & $\hat G$ & Perm.\ $p$ ($\langle\hat\lambda\rangle$)\\ \midrule\endfirsthead",
     r"\toprule Site & Disease & Seasons & $\langle\hat\lambda\rangle$ & $\langle I\rangle$ & $\hat G$ & Perm.\ $p$\\ \midrule\endhead",
     r"\bottomrule\endlastfoot"]
for _, r in m.iterrows():
    L.append(f"{r.site.title().replace('(Noaa)', '(NOAA)') if r.disease=='dengue' else r.site} & {r.disease} & {int(r.n)} & {r.r_lam_mean:.2f} & {r.r_mean_I:.2f} & {r.r_G_hat:.2f} & " + (f"{r.pperm_lam_mean:.3f}" if r.pperm_lam_mean >= 0.001 else "$<$0.001") + "\\\\")
L.append(r"\end{longtable}")
open(os.path.join(TAB, "s4_sites_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))

L = [r"\begin{tabular}{@{}l l l r r@{}}", r"\toprule",
     r"Analysis & Disease & Predictor & Pooled partial $r$ & 95\,\% interval\\", r"\midrule"]
for _, r in T.sort_values(["disease", "analysis"]).iterrows():
    L.append(f"{AN[r.analysis]} & {r.disease} & {NM[r.predictor]} & {r.pooled_partial:.2f} & [{r.lo95:.2f}, {r.hi95:.2f}]\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s4_trend_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))


def g(df, an, dis, p, col="pooled"):
    return df[(df.analysis == an) & (df.disease == dis) & (df.predictor == p)][col].iloc[0]


mac = {}
for p, k in [("lam_mean", "Lam"), ("mean_I", "I"), ("G_hat", "G")]:
    mac[f"FluMain{k}"] = f"{g(Pp,'main','influenza',p):.2f}"
    mac[f"FluMain{k}Lo"] = f"{g(Pp,'main','influenza',p,'lo95'):.2f}"
    mac[f"FluMain{k}Hi"] = f"{g(Pp,'main','influenza',p,'hi95'):.2f}"
    mac[f"FluRS{k}"] = f"{g(Pp,'RS_flu_windows','influenza',p):.2f}"
    mac[f"FluPos{k}"] = f"{g(Pp,'positivity','influenza',p):.2f}"
    mac[f"Den{k}"] = f"{g(Pp,'main','dengue',p):.2f}"
    mac[f"TrFlu{k}"] = f"{g(T,'main','influenza',p,'pooled_partial'):.2f}"
    mac[f"TrFlu{k}Lo"] = f"{g(T,'main','influenza',p,'lo95'):.2f}"
    mac[f"TrFlu{k}Hi"] = f"{g(T,'main','influenza',p,'hi95'):.2f}"
    mac[f"TrRS{k}"] = f"{g(T,'RS_flu_windows','influenza',p,'pooled_partial'):.2f}"
    mac[f"TrDen{k}"] = f"{g(T,'main','dengue',p,'pooled_partial'):.2f}"
mac["FluMainITau"] = f"{g(Pp,'main','influenza','mean_I','tau2'):.2f}"
mac["NPosSites"] = int(g(Pp, 'positivity', 'influenza', 'lam_mean', 'sites'))
with open(os.path.join(TAB, "s4_numbers.tex"), "w") as h:
    h.write("% written by scripts/s4_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        h.write(tex_minus(f"\\newcommand{{\\{k}}}{{{v}}}\n"))
print(mac); print("ALL CHECKS PASSED")
