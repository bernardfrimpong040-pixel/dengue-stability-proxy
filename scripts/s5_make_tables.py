"""
s5_make_tables.py  --  LaTeX tables and number macros for the Stage 4 (hold-out) report
======================================================================================
Reads data/derived/s5_holdout_sites.csv, s5_holdout_pooled.csv, s5_holdout_loo.csv,
s5_holdout_power.csv, s5_all30_pooled.csv (all written by s5_holdout_test.py) and
s4_pooled.csv / s4b_trend_partial.csv (main set, for the side-by-side table).
Writes papers/tables/s5_compare_table.tex, s5_sites_table.tex, s5_numbers.tex.
Checks: G1 inputs present; G2 the verdict in the file equals the pre-registered rule
recomputed here; G3 every hold-out country has 7-9 seasons and n_eff = seasons - 1.
Run from the project root:  python scripts/s5_make_tables.py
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
fs = ["s5_holdout_sites.csv", "s5_holdout_pooled.csv", "s5_holdout_loo.csv",
      "s5_holdout_power.csv", "s5_all30_pooled.csv", "s4_pooled.csv", "s4b_trend_partial.csv"]
for f in fs:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP G1: missing {f} (run s5_holdout_test.py first)")
S, P, L, W, C, P4, T4 = (pd.read_csv(os.path.join(DER, f)) for f in fs)

v = P[(P.predictor == "G_hat") & (P.correlation == "partial_given_year")].iloc[0]
rule = "CONFIRMED" if (v.pooled > 0 and v.lo95 > 0) else "NOT CONFIRMED"
if v.verdict != rule:
    sys.exit("STOP G2: verdict in file disagrees with the pre-registered rule")
if not (S.n.between(7, 9).all() and (S.n_eff == S.n - 1).all()):
    sys.exit("STOP G3: unexpected season counts in the hold-out set")

NM = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$", "G_hat": r"$\hat G$"}


def ci(r, lo, hi):
    return f"{r:.2f} [{lo:.2f}, {hi:.2f}]"


# side-by-side: main set (s4, s4b) | hold-out | all 30
L1 = [r"\begin{tabular}{@{}l l l l l@{}}", r"\toprule",
      r"Correlation & Predictor & Main 15 & Hold-out 15 & All 30\\", r"\midrule"]
for kind, lab in [("raw_pearson", "Raw Pearson"), ("partial_given_year", "Partial, given year")]:
    for p in ["lam_mean", "mean_I", "G_hat"]:
        if kind == "raw_pearson":
            m = P4[(P4.analysis == "main") & (P4.disease == "influenza") & (P4.predictor == p)
                   & (P4.correlation == "pearson")].iloc[0]
            mm = ci(m.pooled, m.lo95, m.hi95)
        else:
            m = T4[(T4.analysis == "main") & (T4.disease == "influenza") & (T4.predictor == p)].iloc[0]
            mm = ci(m.pooled_partial, m.lo95, m.hi95)
        h = P[(P.predictor == p) & (P.correlation == kind)].iloc[0]
        a = C[(C.predictor == p) & (C.correlation == kind)].iloc[0]
        L1.append(f"{lab} & {NM[p]} & {mm} & {ci(h.pooled, h.lo95, h.hi95)} & {ci(a.pooled, a.lo95, a.hi95)}\\\\")
    if kind == "raw_pearson":
        L1.append(r"\midrule")
L1 += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s5_compare_table.tex"), "w").write(tex_minus(("\n".join(L1) + "\n").replace("-0.00", "0.00")))

# (a rounded -0.00 is printed as 0.00)
# per-country hold-out table
L2 = [r"\begin{tabular}{@{}l c r r r r r r@{}}", r"\toprule",
      r" & & & \multicolumn{2}{c}{$\hat G$} & \multicolumn{2}{c}{$\langle\hat\lambda\rangle$} & $\langle I\rangle$\\",
      r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
      r"Country & Hem. & Seasons & partial & raw & partial & raw & partial\\", r"\midrule"]
for _, r in S.iterrows():
    nm = r.country.replace("United Kingdom, ", "UK, ").replace("Democratic Republic of the Congo", "DR Congo") \
                  .replace("Lao People's Democratic Republic", "Laos")
    L2.append(f"{nm} & {r.hemisphere} & {int(r.n)} & {r.pr_G_hat:.2f} & {r.r_G_hat:.2f} & "
              f"{r.pr_lam_mean:.2f} & {r.r_lam_mean:.2f} & {r.pr_mean_I:.2f}\\\\")
L2 += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s5_sites_table.tex"), "w").write(tex_minus("\n".join(L2) + "\n"))

g = L[L.predictor == "G_hat"]
mac = {"HOverdict": v.verdict, "HOG": f"{v.pooled:.2f}", "HOGLo": f"{v.lo95:.2f}", "HOGHi": f"{v.hi95:.2f}",
       "HOGTau": f"{v.tau2:.2f}", "HOGpos": int((S.pr_G_hat > 0).sum()),
       "HOlooMin": f"{g.pooled_partial.min():.2f}", "HOlooMax": f"{g.pooled_partial.max():.2f}",
       "HOlooSig": int((g.lo95 > 0).sum()),
       "HOpowFull": f"{W.power.iloc[0]:.2f}", "HOpowHalf": f"{W.power.iloc[1]:.2f}",
       "HOse": f"{W.se_z.iloc[0]:.3f}", "HOsumN": int(W.sum_neff_minus3.iloc[0]),
       "HOseasons": int(S.n.sum())}
for p, k in [("lam_mean", "Lam"), ("mean_I", "I"), ("G_hat", "G")]:
    for kind, tag in [("raw_pearson", "Raw"), ("partial_given_year", "Par")]:
        h = P[(P.predictor == p) & (P.correlation == kind)].iloc[0]
        a = C[(C.predictor == p) & (C.correlation == kind)].iloc[0]
        mac[f"HO{tag}{k}"], mac[f"HO{tag}{k}Lo"], mac[f"HO{tag}{k}Hi"] = (f"{h.pooled:.2f}", f"{h.lo95:.2f}", f"{h.hi95:.2f}")
        mac[f"All{tag}{k}"], mac[f"All{tag}{k}Lo"], mac[f"All{tag}{k}Hi"] = (f"{a.pooled:.2f}", f"{a.lo95:.2f}", f"{a.hi95:.2f}")
mac["AllParLamTau"] = f"{C[(C.predictor=='lam_mean')&(C.correlation=='partial_given_year')].tau2.iloc[0]:.2f}"
with open(os.path.join(TAB, "s5_numbers.tex"), "w") as h:
    h.write("% written by scripts/s5_make_tables.py -- do not edit by hand\n")
    for k, val in mac.items():
        h.write(tex_minus(f"\\newcommand{{\\{k}}}{{{val}}}\n".replace("{-0.00}", "{0.00}")))
print(mac); print("ALL CHECKS PASSED")
