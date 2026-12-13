"""
s2b_make_tables.py  --  LaTeX tables and number macros for the pilot report (Stage 2b)
====================================================================================
Reads only files written by the pilot scripts:
  data/derived/s2b_sanjuan_summary.csv, s2b_sanjuan_seasons.csv     (P2)
  data/derived/s2b_multisite_series.csv, s2b_multisite_pooled.csv  (P3, first look)
  data/derived/s2b_sim_summary.csv                                  (P4)
Writes papers/tables/s2b_*.tex.
Checks: B1 inputs present; B2 the P2 verdict in the file agrees with the pass mark
applied again here (independent route); B3 the usable count recomputed from the
three rules agrees with the 'usable' column; B4 P4 verdict recomputed agrees.
Run from the project root:  python scripts/s2b_make_tables.py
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
need = ["s2b_sanjuan_summary.csv", "s2b_sanjuan_seasons.csv", "s2b_multisite_series.csv",
        "s2b_multisite_pooled.csv", "s2b_sim_summary.csv"]
for f in need:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP B1: missing {f}; run the s2b pilot scripts first")
p2 = pd.read_csv(os.path.join(DER, need[0])); p2s = pd.read_csv(os.path.join(DER, need[1]))
ms = pd.read_csv(os.path.join(DER, need[2])); pool = pd.read_csv(os.path.join(DER, need[3]))
sim = pd.read_csv(os.path.join(DER, need[4]))
NAMES = {"lam_mean": r"$\langle\hat\lambda\rangle$ (published proxy)", "m_c": r"$\hat m_c$ (corrected)",
         "mean_I": r"$\langle I\rangle$ (mean incidence)", "r1": r"$\hat r_1$ (autocorrelation part)",
         "kappa": r"$\hat\kappa$ (squared CV part)"}

# B2
rho = float(p2.loc[p2.predictor == "lam_mean", "pearson"].iloc[0])
v2 = "PASS" if rho >= 0.60 else ("AMBER" if rho >= 0.40 else "FAIL")
if v2 != p2["P2_verdict"].iloc[0]:
    sys.exit("STOP B2: P2 verdict disagrees with the pass mark")
L = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
     r"Predictor & Pearson $r$ & $p$ & Spearman $r_s$ & $p$\\", r"\midrule"]
for _, r in p2.iterrows():
    L.append(f"{NAMES[r.predictor]} & {r.pearson:.2f} & {r.p_pearson:.3f} & {r.spearman:.2f} & {r.p_spearman:.3f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s2b_sanjuan_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))

# B3
rec = (ms.complete_seasons >= 10) & (ms.seasonality_r2 >= 0.20) & (ms.median_count_in_blocks >= 1)
if not (rec == ms.usable).all():
    sys.exit("STOP B3: usable flags disagree with the three rules")
n_use = int(ms.usable.sum())
fail_seas = int((ms.complete_seasons < 10).sum()); fail_r2 = int((ms.seasonality_r2 < 0.20).sum())
fail_med = int((ms.median_count_in_blocks < 1).sum())
only_r2 = int(((ms.seasonality_r2 < 0.20) & (ms.complete_seasons >= 10) & (ms.median_count_in_blocks >= 1)).sum())
L = [r"\begin{tabular}{@{}l r r r r r@{}}", r"\toprule",
     r"Usable series & Seasons & Seasonality $R^2$ & Median count & $r(\langle\hat\lambda\rangle,\text{size})$ & $r(\hat m_c,\text{size})$\\", r"\midrule"]
for _, r in ms[ms.usable].iterrows():
    L.append(f"{r.series.title().replace('(Noaa)', '(NOAA)')} & {int(r.complete_seasons)} & {r.seasonality_r2:.2f} & {r.median_count_in_blocks:g} & "
             f"{r.r_lam_mean:.2f} & {r.r_m_c:.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s2b_usable_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))
L = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
     r"Predictor (Pearson) & Pooled $r$ & 95\,\% interval & Sites\\", r"\midrule"]
for _, r in pool[pool.correlation == "pearson"].iterrows():
    L.append(f"{NAMES[r.predictor]} & {r.pooled:.2f} & [{r.lo95:.2f}, {r.hi95:.2f}] & {int(r.sites)}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s2b_pooled_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))

# B4
real = sim[sim.level.isin([30, 250])]
best = real.diff_lam_minus_mc.abs().max()
v4 = "PASS" if best >= 0.10 else ("FAIL" if best < 0.05 else "BORDERLINE")
if v4 != sim.P4_verdict.iloc[0]:
    sys.exit("STOP B4: P4 verdict disagrees with the pass mark")
L = [r"\begin{tabular}{@{}r r r r r r r@{}}", r"\toprule",
     r"Level & Import CV $c$ & Median count & $\langle\hat\lambda\rangle$ & $\hat m_c$ & $\langle I\rangle$ & $\langle\hat\lambda\rangle-\hat m_c$\\", r"\midrule"]
for _, r in sim.iterrows():
    tag = "" if r.level in (30, 250) else r"$^\ast$"
    L.append(f"{int(r.level)}{tag} & {r.c:.1f} & {r.median_count:g} & {r.rs_lam:.2f} & {r.rs_mc:.2f} & {r.rs_meanI:.2f} & {r.diff_lam_minus_mc:.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s2b_sim_table.tex"), "w").write(tex_minus("\n".join(L) + "\n"))

pl = pool[(pool.correlation == "pearson") & (pool.predictor == "lam_mean")].iloc[0]
mac = {"PtwoRho": f"{rho:.2f}", "PtwoN": len(p2s), "PtwoVerdict": v2,
       "PtwoRhoKappa": f"{float(p2.loc[p2.predictor=='kappa','pearson'].iloc[0]):.2f}",
       "PtwoRsKappa": f"{float(p2.loc[p2.predictor=='kappa','spearman'].iloc[0]):.2f}",
       "PtwoRhoMc": f"{float(p2.loc[p2.predictor=='m_c','pearson'].iloc[0]):.2f}",
       "PtwoRhoRone": f"{float(p2.loc[p2.predictor=='r1','pearson'].iloc[0]):.2f}",
       "PtwoRhoI": f"{float(p2.loc[p2.predictor=='mean_I','pearson'].iloc[0]):.2f}",
       "NSeries": len(ms), "NUsable": n_use, "NFailSeasons": fail_seas, "NFailRtwo": fail_r2,
       "NFailMed": fail_med, "NOnlyRtwo": only_r2,
       "SJonset": int(ms.loc[ms.series == "SAN JUAN (NOAA)", "onset_week"].iloc[0]),
       "PoolLam": f"{pl.pooled:.2f}", "PoolLamLo": f"{pl.lo95:.2f}", "PoolLamHi": f"{pl.hi95:.2f}",
       "PfourBest": f"{best:.2f}", "PfourVerdict": v4,
       "SimLamHi": f"{float(sim[(sim.level==250)&(sim.c==0.5)].rs_lam.iloc[0]):.2f}",
       "SimMcHi": f"{float(sim[(sim.level==250)&(sim.c==0.5)].rs_mc.iloc[0]):.2f}",
       "SimIHi": f"{float(sim[(sim.level==250)&(sim.c==0.5)].rs_meanI.iloc[0]):.2f}",
       "SimIHiConst": f"{float(sim[(sim.level==250)&(sim.c==0.0)].rs_meanI.iloc[0]):.2f}",
       "MedianRtwoAll": f"{ms.seasonality_r2.median():.2f}"}
with open(os.path.join(TAB, "s2b_numbers.tex"), "w") as g:
    g.write("% written by scripts/s2b_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        g.write(tex_minus(f"\\newcommand{{\\{k}}}{{{v}}}\n"))
print(mac); print("ALL CHECKS PASSED")
