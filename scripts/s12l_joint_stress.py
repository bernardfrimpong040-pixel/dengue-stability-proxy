"""
s12l_joint_stress.py  --  overdispersion and shared-year dependence together (joint stress test)

Why this script exists
  The paper tested two weaknesses of the matched-simulation comparison one at a time:
    (a) overdispersed reports: the coupled matched model re-run with negative-binomial reports of the
        size measured in the data (s12d_matched_theta.csv; about 10 original, 26 main protocol);
    (b) countries sharing influenza years: the data's pooled Fisher z given extra variance from
        two-way (country x calendar year) clustering, added to the spread of the coupled model
        (s12d_year_dependence.csv).
  Referees asked what happens when both act at once.  No new simulation is needed: (b) is a variance
  added on Fisher's scale, and it can be added to the spread of the overdispersed model from (a).

Method (the formula already used for (b), applied to the model of (a))
  For protocol P and adjustment A (B, or B and year), with the coupled model at the measured size:
      z_data = artanh(r_data)
      z_sim  = artanh(model mean),  sd_sim = (artanh(97.5th pct) - artanh(2.5th pct)) / 3.92
      extra  = V_twoway - V_country    (from the delete-one-group jackknives of s12d_year_dependence)
      p_joint = Phi( (z_data - z_sim) / sqrt(sd_sim^2 + extra) )          (one-sided, lower tail)
  We also print the same normal approximation without the extra variance (p_normal), so that the
  effect of each ingredient can be read off, next to the Monte Carlo share stored by s12d (p_mc).

Checks (stop with a clear error)
  J1 applied to the Poisson coupled model of s11 the formula reproduces s12d's stored
     dependence-widened p to 1e-9 (so the method is the paper's, not a new one);
  J2 the data's pooled r is the same number in both input files;
  J3 each needed row exists exactly once.
Output: data/derived/s12l_joint_stress.csv
Run from the project root:  python scripts/s12l_joint_stress.py
"""
import os
import sys
from math import erf, sqrt

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")


def stop(msg):
    sys.exit("STOP " + msg)


def one(df, what, **kw):
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    if len(q) != 1:                                                     # J3
        stop(f"J3: expected one row of {what} for {kw}, found {len(q)}")
    return q.iloc[0]


def p_normal(z0, mean, lo, hi, extra=0.0):
    zs, sd = np.arctanh(mean), (np.arctanh(hi) - np.arctanh(lo)) / 3.92
    return 0.5 * (1 + erf((z0 - zs) / np.sqrt(sd ** 2 + extra) / sqrt(2)))


TH = pd.read_csv(os.path.join(DER, "s12d_matched_theta.csv"))
YD = pd.read_csv(os.path.join(DER, "s12d_year_dependence.csv"))
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))

rows = []
for proto in ["RS", "main"]:
    for adj in ["B", "B_year"]:
        y = one(YD, "year dependence", protocol=proto, predictor="lam_mean", adjust=adj)
        z0 = np.arctanh(y.r)
        extra = max(0.0, y.se_twoway ** 2 - y.se_country ** 2)
        # J1: the paper's own (b) result, recomputed from the Poisson coupled model
        ms = one(MS, "s11 coupled", protocol=proto, scenario="coupled", predictor="lam_mean", adjust=adj)
        if abs(p_normal(z0, ms.sim_mean, ms.sim_lo, ms.sim_hi, extra) - y.p_sim_dependent) > 1e-9:
            stop(f"J1: formula does not reproduce s12d for {proto} {adj}")
        th = one(TH, "measured-size coupled", protocol=proto, measured=True, scenario="coupled",
                 predictor="lam_mean", adjust=adj)
        if abs(th.data - y.r) > 1e-9:                                   # J2
            stop(f"J2: data r differs between inputs for {proto} {adj}")
        rows.append(dict(protocol=proto, adjust=adj, theta=int(th.theta), r_data=y.r,
                         model_mean=th.sim_mean, model_lo=th.sim_lo, model_hi=th.sim_hi,
                         p_mc_overdispersed=float(th.p_low),
                         p_normal_overdispersed=p_normal(z0, th.sim_mean, th.sim_lo, th.sim_hi),
                         p_poisson_shared_years=float(y.p_sim_dependent),
                         p_joint=p_normal(z0, th.sim_mean, th.sim_lo, th.sim_hi, extra),
                         z_data=z0, z_model=np.arctanh(th.sim_mean),
                         sd_model=(np.arctanh(th.sim_hi) - np.arctanh(th.sim_lo)) / 3.92, extra_var=extra,
                         var_ratio=float(y.var_ratio)))

R = pd.DataFrame(rows)
R.to_csv(os.path.join(DER, "s12l_joint_stress.csv"), index=False)

# ---- macros and the supplementary table (every number in the text comes from here) ----------
TAB = os.path.join(ROOT, "papers", "tables")


def f2(x):
    return f"{x:.2f}".replace("-", r"\ensuremath{-}")


def f5(x):
    return f"{x:.5f}".replace("-", r"\ensuremath{-}")


def f3(x):
    return f"{x:.3f}"


mac = {}
for _, x in R.iterrows():
    k = ("RS" if x.protocol == "RS" else "Main") + ("B" if x.adjust == "B" else "BY")
    mac[f"Js{k}P"] = f3(x.p_joint)
mac["JsNBelow"] = str(int((R.p_joint <= 0.05).sum()))
mac["JsPMin"], mac["JsPMax"] = f3(R.p_joint.min()), f3(R.p_joint.max())
with open(os.path.join(TAB, "s12l_numbers.tex"), "w", encoding="utf-8") as fh:
    for k in sorted(mac):
        fh.write(f"\\newcommand{{\\{k}}}{{{mac[k]}}}\n")
# two tables, so that neither has to be shrunk: (1) the p-values, (2) the inputs that reproduce them
L = [r"\begin{tabular}{@{}l l r l r r r@{}}", r"\toprule",
     r"Protocol & Adjustment & Data $r$ & Coupled model, & Overdisp. & Shared & Both\\",
     r" & & & mean [2.5th, 97.5th] & only & years only & \\", r"\midrule"]
I = [r"\begin{tabular}{@{}l l r r r r r@{}}", r"\toprule",
     r"Protocol & Adjustment & $z_{\rm data}$ & $z_{\rm sim}$ & $s_{\rm sim}$ & $V_{\rm extra}$ & $p$ (both)\\", r"\midrule"]
for _, x in R.iterrows():
    pr = f"{'Original' if x.protocol == 'RS' else 'Main'} ($\\theta={x.theta}$)"
    ad = "$B$" if x.adjust == "B" else "$B$, year"
    L.append(f"{pr} & {ad} & {f2(x.r_data)} & {f2(x.model_mean)} [{f2(x.model_lo)}, {f2(x.model_hi)}] & "
             f"{x.p_mc_overdispersed:.3f} & {x.p_poisson_shared_years:.3f} & {x.p_joint:.3f}\\\\")
    I.append(f"{pr} & {ad} & {f5(x.z_data)} & {f5(x.z_model)} & {f5(x.sd_model)} & {f5(x.extra_var)} & "
             f"{x.p_joint:.3f}\\\\")
for rows_, name in [(L, "s12l_joint_table.tex"), (I, "s12l_joint_inputs.tex")]:
    rows_ += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows_) + "\n")
print(f"{len(mac)} macros written")
pd.set_option("display.width", 160)
print(R.round(3).to_string(index=False))
print("ALL CHECKS PASSED")
