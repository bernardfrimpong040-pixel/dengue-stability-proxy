"""
s3_make_tables.py  --  LaTeX tables and number macros for the Stage 3a report
============================================================================
Reads: data/derived/s3_flu_usability.csv, s3_theory_grid.csv, s3_theory_ranking.csv,
       s3_theory_verdict.csv  (written by s3_flu_usability.py and s3_theory_rising.py)
Writes: papers/tables/s3_flu_table.tex, s3_grid_table.tex, s3_rank_table.tex, s3_numbers.tex
Checks: C1 inputs present; C2 usable flags agree with the three rules (independent
recount); C3 P5 verdicts recomputed from the tables agree with the verdict file.
Run from the project root:  python scripts/s3_make_tables.py
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables"); os.makedirs(TAB, exist_ok=True)
fs = ["s3_flu_usability.csv", "s3_theory_grid.csv", "s3_theory_ranking.csv", "s3_theory_verdict.csv"]
for f in fs:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP C1: missing {f}")
fu, A, B, V = (pd.read_csv(os.path.join(DER, f)) for f in fs)

rule = (fu.complete_seasons >= 10) & (fu.seasonality_r2 >= 0.20) & (fu.median_count_in_blocks >= 1)
if not (rule == fu.usable).all():
    sys.exit("STOP C2: usable flags disagree with the rules")
errA = A.assign(e=(A.sim_mean_lam - A.theory_lam).abs()).e.max()
okB = ((np.sign(B.pred_advantage) == np.sign(B.obs_advantage)) &
       ((B.pred_advantage - B.obs_advantage).abs() <= 0.10)).all()
v = V.iloc[0]
if (("PASS" if errA <= 0.02 else "FAIL") != v.P5A) or (("PASS" if okB else "FAIL") != v.P5B):
    sys.exit("STOP C3: P5 verdicts disagree with their tables")

L = [r"\begin{tabular}{@{}l l r r r@{}}", r"\toprule",
     r"Country & Hemisphere & Seasons & Seasonality $R^2$ & Median positives\\", r"\midrule"]
for _, r in fu[fu.usable].iterrows():
    L.append(f"{r.country} & {r.hemisphere} & {int(r.complete_seasons)} & {r.seasonality_r2:.2f} & {r.median_count_in_blocks:g}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s3_flu_table.tex"), "w").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{@{}r r r r r r@{}}", r"\toprule",
     r"Level & $s$ & simulated $\langle\hat\lambda\rangle$ & Theorem 2 & $|\text{difference}|$ & high-count limit $1+\bar G$\\", r"\midrule"]
for _, r in A.iterrows():
    L.append(f"{int(r.level)} & {r.s:.2f} & {r.sim_mean_lam:.4f} & {r.theory_lam:.4f} & {abs(r.sim_mean_lam-r.theory_lam):.4f} & {r.high_count_limit:.4f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s3_grid_table.tex"), "w").write("\n".join(L) + "\n")

L = [r"\begin{tabular}{@{}r r r r r r r@{}}", r"\toprule",
     r"Level & $c$ & \multicolumn{2}{c}{$\rho_s(\langle\hat\lambda\rangle,s)$} & \multicolumn{2}{c}{$\rho_s(\langle I\rangle,s)$} & Advantage\\",
     r" & & theory & simulated & theory & simulated & theory / simulated\\", r"\midrule"]
for _, r in B.iterrows():
    L.append(f"{int(r.level)} & {r.c:.1f} & {r.pred_rs_lam:.2f} & {r.obs_rs_lam:.2f} & {r.pred_rs_meanI:.2f} & {r.obs_rs_meanI:.2f} & {r.pred_advantage:.2f} / {r.obs_advantage:.2f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s3_rank_table.tex"), "w").write("\n".join(L) + "\n")

mac = {"NFluExamined": len(fu), "NFluUsable": int(fu.usable.sum()),
       "NFluFailSeas": int((fu.complete_seasons < 10).sum()),
       "NFluFailRtwo": int((fu.seasonality_r2 < 0.20).sum()),
       "NFluFailMed": int((fu.median_count_in_blocks < 1).sum()),
       "PfiveAerr": f"{errA:.4f}", "PfiveBdiff": f"{(B.pred_advantage - B.obs_advantage).abs().max():.2f}",
       "KtwoMax": f"{v.K2_max:.4f}", "PfiveVerdict": v.P5}
with open(os.path.join(TAB, "s3_numbers.tex"), "w") as g:
    g.write("% written by scripts/s3_make_tables.py -- do not edit by hand\n")
    for k, val in mac.items():
        g.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")
print(mac); print("ALL CHECKS PASSED")
