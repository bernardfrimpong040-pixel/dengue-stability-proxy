"""
s2_make_tables.py  --  LaTeX table and number macros for the Stage 2a report
============================================================================
Reads only data/derived/s2_theorem_check.csv (written by
s2_check_estimator_theory.py) and writes
  papers/tables/s2_theorem_table.tex   (grid points with rho = 1, b = 0)
  papers/tables/s2_numbers.tex         (\\newcommand macros used in the text)
Checks: S1 input present; S2 the table has the 48 grid points expected;
        S3 the closed form (3.17) for rho = 1, b = 0 agrees with column
           lambda_inf (an independent route to the same number) to 1e-12.
Run from the project root:  python scripts/s2_make_tables.py
"""
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
f = os.path.join(ROOT, "data", "derived", "s2_theorem_check.csv")
TAB = os.path.join(ROOT, "papers", "tables"); os.makedirs(TAB, exist_ok=True)
if not os.path.isfile(f):
    sys.exit("STOP S1: run scripts/s2_check_estimator_theory.py first")
t = pd.read_csv(f)
if len(t) != 48:
    sys.exit(f"STOP S2: expected 48 grid points, found {len(t)}")
sub = t[(t.rho == 1.0) & (t.b == 0.0)].copy()
# S3: closed form lambda = (m + iota(1+m)) / (2 - m^2 + iota(1+m)) for rho=1, b=0
cf = (sub.m + sub.iota * (1 + sub.m)) / (2 - sub.m ** 2 + sub.iota * (1 + sub.m))
if (cf - sub.lambda_inf).abs().max() > 1e-12:
    sys.exit("STOP S3: closed form (3.17) disagrees with the general formula (3.13)")
lines = [r"\begin{tabular}{@{}r r r r r r@{}}", r"\toprule",
         r"$m$ & $\iota$ & $\mu=\iota/(1-m)$ & $\lambda_\infty$ (theory) & $\hat\lambda$ (simulated) & $\hat m_c$ (simulated)\\",
         r"\midrule"]
for _, r in sub.iterrows():
    lines.append(f"{r.m:.2f} & {r.iota:g} & {r.mu:.1f} & {r.lambda_inf:.3f} & {r.lambda_hat_sim:.3f} & {r.m_hat_c:.3f}\\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s2_theorem_table.tex"), "w").write("\n".join(lines) + "\n")
mac = {
    "TOneErr": f"{(t.lambda_hat_sim - t.lambda_inf).abs().max():.4f}",
    "TTwoErr": f"{(t.m_hat_c - t.m).abs().max():.4f}",
    "LamMin": f"{t.lambda_inf.min():.3f}", "LamMax": f"{t.lambda_inf.max():.3f}",
    "NGrid": len(t),
}
with open(os.path.join(TAB, "s2_numbers.tex"), "w") as g:
    g.write("% written by scripts/s2_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        g.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(mac); print("ALL CHECKS PASSED")
