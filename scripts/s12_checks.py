"""
s12_checks.py  --  checks and corrections asked for by the fourth review (14 Dec 2026)
=======================================================================================
Why this script exists
  A fourth review (the "handling referee" report of 14 December 2026) found four places
  where the theory as written was wrong or loose, and one place where the stated power of
  the prospective test was anchored on the wrong number.  This script settles each point
  by symbolic algebra (SymPy) and by Monte Carlo, and writes every number that the revised
  text quotes to data/derived/s12_checks.csv.  It does NOT change the registered script
  s9_prospective.py: it imports its power() function and calls it with other effect sizes.

Part A  The model-free identity for the estimator (eq. 2.3 of the manuscript).
  A window of n week-pairs uses weeks 1..n+1.  With
      ybar   = (1/n) sum_{t=1}^{n} y_t,
      g0     = (1/n) sum_{t=1}^{n} (y_t - ybar)^2,
      g1     = (1/n) sum_{t=1}^{n} (y_t - ybar)(y_{t+1} - ybar),
      ghat   = (y_{n+1} - y_1) / (n ybar)     (the window's relative growth per week),
  the EXACT identity is
      (1/n) sum y_t y_{t+1} = g1 + ybar^2 (1 + ghat),     (1/n) sum y_t^2 = g0 + ybar^2,
  so  lambda_hat = (1 + ghat + r1 kappa) / (1 + kappa),  r1 = g1/g0, kappa = g0/ybar^2.
  The earlier text dropped ybar^2 ghat and called the error "of order 1/n"; it is not, because
  ghat is the window's growth.  A1 checks the identity symbolically, A2 numerically on random
  data, A3 on the reviewer's example (12 pairs falling 15 % a week: exact 0.85).

Part B  Proposition 4.  From mu_t = iota (1 + e_t)/(1 - m_t) and G_t = m_t - 1 + iota/mu_t
  (Corollary 2), exactly  G_t = -(1 - m_t) e_t / (1 + e_t).  B1 checks this symbolically;
  B2 evaluates the reviewer's ramp (m from 0.8 to 0.98 in 20 weeks, starting at e = 0).

Part C  Overdispersed (negative-binomial) reporting with size theta:
  Var(y|x) = nu + nu^2/theta, nu = rho x + b.  Then (stationary, b general)
      Var(y) = (rho^2 V + mu_y^2)(1 + 1/theta) - mu_y^2 + mu_y,  Cov(y_t, y_{t+1}) = rho^2 m V,
      lambda_inf = (rho^2 m V + mu_y^2) / ((rho^2 V + mu_y^2)(1 + 1/theta) + mu_y)
                 -> theta/(theta + 1) as iota -> infinity (not 1);
      m_c        = rho^2 m V / (rho^2 V (1 + 1/theta) + mu_y^2/theta) -> 0 as iota -> infinity;
  and per week (b = 0) lambda_t = (1 + G_t + m_t Q_t) / ((1 + Q_t)(1 + 1/theta) + 1/(rho mu_t))
                 -> m_t theta/(theta + 1) far above the import level with many reports.
  C1 checks the algebra and the limits symbolically; C2 simulates theta = 5, m = 0.7,
  iota = 10 for 400 000 weeks and compares lambda_hat and m_c with the formulas.

Part D  Direction of the reporting effect.  For b = 0, lambda_inf increases with rho (D1,
  symbolic sign of the derivative).  With b > 0 the reviewer suggested it can fall; D2
  evaluates the example m = 0.3, iota = 0.1, b = 5 on a grid of rho and records what happens.

Part E  Power of the prospective test re-anchored.  The registered protocol anchored the
  original-protocol effect on r = 0.45, the RAW correlation; the matched-model value after
  adjustment (s11_matched_summary.csv, coupled, given B and year) is 0.23 (0.21 given B
  alone).  E1 checks that calling s9_prospective.power() reproduces s9_power.csv exactly;
  E2 computes power at the adjusted model values and the smallest partial correlation
  detectable with 80 % power.

Part F  The reporting fraction of the matched simulation, rho_t = rho_c exp(L_c(year)):
  its largest value over all countries and years (the reviewer asked whether it can exceed 1).

Checks (stop with a clear error): every symbolic difference reduces to 0; numerical identity
  within 1e-12; Monte Carlo within 0.01; E1 exact reproduction; F computed from the same
  calibration as s11.
Part H  Heterogeneity (Q, I^2, tau^2) of the main pooled correlations (reviewer A).
Part I  The difference proxy minus mean incidence given B and year (the row missing from Table 1).
Part J  The constant of the second-moment drift inequality (supplement, section B).
Output: data/derived/s12_checks.csv (name, value), s12_power.csv, s12_heterogeneity.csv
Run from the project root:  python scripts/s12_checks.py
"""
import os
import sys
import numpy as np
import pandas as pd
import sympy as sp_

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
OUT = {}


def stop(msg):
    sys.exit("STOP " + msg)


def zero(expr, label):
    if sp_.simplify(sp_.expand(expr)) != 0:
        stop(f"{label}: symbolic difference does not reduce to zero: {sp_.simplify(expr)}")


# ------------------------------------------------------------------ Part A: exact identity
n = 6                                                        # symbolic check on a window of 6 pairs
y = sp_.symbols("y1:%d" % (n + 2))                           # weeks 1..n+1
ybar = sum(y[:n]) / n
g0 = sum((y[t] - ybar) ** 2 for t in range(n)) / n
g1 = sum((y[t] - ybar) * (y[t + 1] - ybar) for t in range(n)) / n
ghat = (y[n] - y[0]) / (n * ybar)
zero(sum(y[t] * y[t + 1] for t in range(n)) / n - (g1 + ybar ** 2 * (1 + ghat)), "A1 numerator")
zero(sum(y[t] ** 2 for t in range(n)) / n - (g0 + ybar ** 2), "A1 denominator")
print("A1 passed: exact identity holds symbolically (n = 6)")


def lam_hat(v):
    return np.sum(v[:-1] * v[1:]) / np.sum(v[:-1] ** 2)


def identity_parts(v):
    a, nn = v[:-1], len(v) - 1
    yb = a.mean()
    g0_ = np.mean((a - yb) ** 2)
    g1_ = np.mean((a - yb) * (v[1:] - yb))
    gh = (v[-1] - v[0]) / (nn * yb)
    return yb, g0_, g1_, gh


rng = np.random.default_rng(12)
for _ in range(1000):
    v = rng.poisson(rng.uniform(1, 200), rng.integers(5, 40)).astype(float) + 1
    yb, g0_, g1_, gh = identity_parts(v)
    exact = (1 + gh + (g1_ / g0_) * (g0_ / yb ** 2)) / (1 + g0_ / yb ** 2) if g0_ > 0 else 1 + gh
    if abs(exact - lam_hat(v)) > 1e-12:
        stop("A2: exact identity fails on random data")
print("A2 passed: exact identity on 1000 random windows")

v = 100 * 0.85 ** np.arange(13)                              # 12 pairs, falling 15 % a week
yb, g0_, g1_, gh = identity_parts(v)
OUT["A3_lam_exact"] = lam_hat(v)
OUT["A3_lam_old_approx"] = (g1_ + yb ** 2) / (g0_ + yb ** 2)
OUT["A3_ghat"] = gh
OUT["A3_lam_new_exact"] = (g1_ + yb ** 2 * (1 + gh)) / (g0_ + yb ** 2)
if abs(OUT["A3_lam_exact"] - 0.85) > 1e-12 or abs(OUT["A3_lam_new_exact"] - 0.85) > 1e-12:
    stop("A3: the decline example does not give 0.85")
print(f"A3 passed: 15 %/week decline, exact {OUT['A3_lam_exact']:.3f}, old approximation "
      f"{OUT['A3_lam_old_approx']:.3f}, ghat {gh:.3f}")

# ------------------------------------------------------------------ Part B: Proposition 4
m0, m1, e0, io = sp_.symbols("m0 m1 e0 iota", positive=True)
mu0 = io * (1 + e0) / (1 - m0)
G_exact = m0 - 1 + io / mu0                                  # Corollary 2
zero(G_exact - (-(1 - m0) * e0 / (1 + e0)), "B1 exact G")
mu1 = m0 * mu0 + io
e1 = mu1 / (io / (1 - m1)) - 1
zero((1 + e1) - (1 - m1) / (1 - m0) * (1 + m0 * e0), "B1 lag recursion")
print("B1 passed: G_t = -(1 - m_t) e_t / (1 + e_t) exactly")
m = 0.8 + 0.009 * np.arange(21)                              # ramp 0.80 -> 0.98 over 20 weeks
e = 0.0
for t in range(20):
    G_t = -(1 - m[t]) * e / (1 + e)
    e = (1 - m[t + 1]) / (1 - m[t]) * (1 + m[t] * e) - 1
# G at the last step t = 19 (from week 19 to week 20) and its small-lag approximation
mu = np.empty(21); mu[0] = 1 / (1 - m[0])                    # iota = 1, start at the plateau
for t in range(20):
    mu[t + 1] = m[t] * mu[t] + 1
OUT["B2_G_exact"] = mu[20] / mu[19] - 1
OUT["B2_G_approx"] = (m[20] - m[19]) / (1 - m[20])
e19 = mu[19] * (1 - m[19]) - 1
if abs(OUT["B2_G_exact"] - (-(1 - m[19]) * e19 / (1 + e19))) > 1e-12:
    stop("B2: exact G formula disagrees with the recursion")
print(f"B2 passed: ramp, exact G {OUT['B2_G_exact']:.3f}, small-lag approximation {OUT['B2_G_approx']:.3f}")

# ------------------------------------------------------------------ Part C: negative binomial
mm, it, rho, b, th = sp_.symbols("m iota rho b theta", positive=True)
mu = it / (1 - mm)
V = mu / (1 - mm ** 2)
muy = rho * mu + b
var_y = (muy + muy ** 2 / th + rho ** 2 * V / th) + rho ** 2 * V   # E[nu + nu^2/theta] + Var(nu)
zero(var_y - ((rho ** 2 * V + muy ** 2) * (1 + 1 / th) - muy ** 2 + muy), "C1 variance")
cov = rho ** 2 * mm * V
lam_nb = (cov + muy ** 2) / (var_y + muy ** 2)
zero(lam_nb - (rho ** 2 * mm * V + muy ** 2) / ((rho ** 2 * V + muy ** 2) * (1 + 1 / th) + muy), "C1 lambda")
if sp_.simplify(sp_.limit(lam_nb, it, sp_.oo) - th / (th + 1)) != 0:
    stop("C1: lambda_inf does not tend to theta/(theta+1)")
mc_nb = cov / (var_y - muy)
if sp_.simplify(sp_.limit(mc_nb, it, sp_.oo)) != 0:
    stop("C1: m_c does not tend to 0")
# per-week form (b = 0)
mt, Qt, Gt, mut = sp_.symbols("m_t Q_t G_t mu_t", positive=True)
Ey2 = rho ** 2 * (Qt * mut ** 2 + mut ** 2) * (1 + 1 / th) + rho * mut     # E y_t^2, b = 0
Eyy = rho ** 2 * mt * Qt * mut ** 2 + rho ** 2 * (1 + Gt) * mut ** 2
lam_t = Eyy / Ey2
zero(lam_t - (1 + Gt + mt * Qt) / ((1 + Qt) * (1 + 1 / th) + 1 / (rho * mut)), "C1 per-week")
lim = sp_.limit(lam_t.subs(Gt, mt - 1), mut, sp_.oo)          # far above the import level
if sp_.simplify(lim - mt * th / (th + 1)) != 0:
    stop(f"C1: per-week high-count limit is {lim}")
print("C1 passed: negative-binomial moments, limits theta/(theta+1), 0 and m theta/(theta+1)")

TH, M_, IO = 5.0, 0.7, 10.0
f_l = sp_.lambdify((mm, it, rho, b, th), lam_nb)
f_m = sp_.lambdify((mm, it, rho, b, th), mc_nb)
f_lp = sp_.lambdify((mm, it, rho, b), (cov + muy ** 2) / (rho ** 2 * V + muy + muy ** 2))   # Poisson
OUT["C2_lam_pred"], OUT["C2_mc_pred"] = float(f_l(M_, IO, 1, 0, TH)), float(f_m(M_, IO, 1, 0, TH))
OUT["C2_lam_poisson"] = float(f_lp(M_, IO, 1, 0))
rng = np.random.default_rng(2026)
W = 400_000
x = np.empty(W); x[0] = IO / (1 - M_)
for t in range(1, W):
    x[t] = rng.poisson(M_ * x[t - 1] + IO)
yy = rng.negative_binomial(TH, TH / (TH + x))                # mean x, Var x + x^2/theta
OUT["C2_lam_sim"] = lam_hat(yy.astype(float))
a = yy[:-1].astype(float); c = yy[1:].astype(float)
OUT["C2_mc_sim"] = float(np.mean((a - a.mean()) * (c - a.mean())) / (np.var(a) - a.mean()))
if abs(OUT["C2_lam_sim"] - OUT["C2_lam_pred"]) > 0.01 or abs(OUT["C2_mc_sim"] - OUT["C2_mc_pred"]) > 0.01:
    stop(f"C2: simulation {OUT['C2_lam_sim']:.3f}, {OUT['C2_mc_sim']:.3f} vs theory "
         f"{OUT['C2_lam_pred']:.3f}, {OUT['C2_mc_pred']:.3f}")
OUT["C2_limit"] = TH / (TH + 1)
print(f"C2 passed: theta 5, m 0.7, iota 10: lambda {OUT['C2_lam_sim']:.3f} (theory {OUT['C2_lam_pred']:.3f}; "
      f"Poisson {OUT['C2_lam_poisson']:.3f}); m_c {OUT['C2_mc_sim']:.3f} (theory {OUT['C2_mc_pred']:.3f})")

# ------------------------------------------------------------------ Part D: reporting fraction
lam_p = (cov + muy ** 2) / (rho ** 2 * V + muy + muy ** 2)    # Poisson reporting (Theorem 1)
d0 = sp_.simplify(sp_.diff(lam_p.subs(b, 0), rho))
# with b = 0, lambda = (m V + mu^2)/(V + mu/rho + mu^2): its derivative in rho is positive
chk = sp_.simplify(d0 - (mm * V + mu ** 2) * mu / rho ** 2 / (V + mu / rho + mu ** 2) ** 2)
if chk != 0:
    stop("D1: derivative in rho (b = 0) is not the stated positive expression")
print("D1 passed: for b = 0, lambda_inf increases with rho")
f_p = sp_.lambdify((mm, it, rho, b), lam_p)
grid = np.linspace(0.05, 1, 96)
vals = np.array([f_p(0.3, 0.1, r_, 5.0) for r_ in grid])
OUT["D2_lam_rho005"], OUT["D2_lam_rho1"] = float(vals[0]), float(vals[-1])
OUT["D2_monotone_decreasing_somewhere"] = float(np.any(np.diff(vals) < 0))
OUT["D2_lam_min"], OUT["D2_rho_at_min"] = float(vals.min()), float(grid[vals.argmin()])
OUT["D2_lam_max"], OUT["D2_rho_at_max"] = float(vals.max()), float(grid[vals.argmax()])
print(f"D2: m 0.3, iota 0.1, b 5: lambda_inf from {vals[0]:.4f} (rho 0.05) to {vals[-1]:.4f} (rho 1); "
      f"maximum {vals.max():.4f} at rho {grid[vals.argmax()]:.2f}; falls somewhere: {bool(OUT['D2_monotone_decreasing_somewhere'])}")

# ------------------------------------------------------------------ Part E: power re-anchored
import s9_prospective as s9                                  # imported, not changed
B = pd.read_csv(os.path.join(DER, "s9_backtest.csv"))
Sm = pd.read_csv(os.path.join(DER, "s9_backtest_summary.csv"))
mse0 = float(Sm.mean_se_M0.iloc[0])
old = pd.read_csv(os.path.join(DER, "s9_power.csv"))
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
r_rs_by = float(MS[(MS.protocol == "RS") & (MS.scenario == "coupled") & (MS.predictor == "lam_mean") & (MS.adjust == "B_year")].sim_mean.iloc[0])
r_rs_b = float(MS[(MS.protocol == "RS") & (MS.scenario == "coupled") & (MS.predictor == "lam_mean") & (MS.adjust == "B")].sim_mean.iloc[0])
r_main_by = float(MS[(MS.protocol == "main") & (MS.scenario == "coupled") & (MS.predictor == "lam_mean") & (MS.adjust == "B_year")].sim_mean.iloc[0])
r_main_b = float(MS[(MS.protocol == "main") & (MS.scenario == "coupled") & (MS.predictor == "lam_mean") & (MS.adjust == "B")].sim_mean.iloc[0])
R_MODEL = tuple(sorted({0.22, 0.45, round(r_rs_by, 2), round(r_rs_b, 2), round(r_main_b, 2)}))   # no duplicate labels
new = s9.power(B, mse0, r_model=R_MODEL)
mrg = old.astype({"effect_label": str}).merge(new.astype({"effect_label": str}), on=["countries", "seasons", "effect_label"], suffixes=("_old", "_new"))
if len(mrg) != len(old) or not np.allclose(mrg.power_old, mrg.power_new) or not np.allclose(mrg.se_old, mrg.se_new):
    stop("E1: power() no longer reproduces s9_power.csv")
print("E1 passed: s9_prospective.power() reproduces s9_power.csv exactly")
new.to_csv(os.path.join(DER, "s12_power.csv"), index=False)
OUT["E_r_rs_Byear"], OUT["E_r_rs_B"], OUT["E_r_main_Byear"], OUT["E_r_main_B"] = r_rs_by, r_rs_b, r_main_by, r_main_b
OUT["E_mse0"] = mse0
for K in (15, 30):
    se = float(new[(new.countries == K) & (new.seasons == 3)].se.iloc[0])
    OUT[f"E_se_K{K}"] = se
    OUT[f"E_rmin80_K{K}"] = float(np.sqrt((1.96 + 0.8416) * se / mse0))   # power 0.80: |e| = 2.80 se
    for lab in [round(r_rs_by, 2), round(r_rs_b, 2), round(r_main_b, 2), 0.22, 0.45]:
        OUT[f"E_pow_K{K}_r{lab:.2f}"] = float(new[(new.countries == K) & (new.seasons == 3) &
                                                  (new.effect_label == f"model r={lab}")].power.iloc[0])
print(f"E2: power at r = {r_rs_by:.2f}: {OUT[f'E_pow_K15_r{round(r_rs_by,2):.2f}']:.2f}-{OUT[f'E_pow_K30_r{round(r_rs_by,2):.2f}']:.2f}; "
      f"smallest r with power 0.80: {OUT['E_rmin80_K30']:.2f} (30 countries), {OUT['E_rmin80_K15']:.2f} (15)")

# ------------------------------------------------------------------ Part F: rho_t of the matched model
import s11_matched_sim as s11
cal = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv"))
rmax = {}
for proto in ["RS", "main"]:
    d, panel = s11.data_panel(proto)
    _, cnt, _ = s11.run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(s11.SEED + 1))
    scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
    rmax[proto] = max(scale[c] * np.exp(panel[c]["L"]).max() for c in panel)
    over = [c for c in panel if scale[c] * np.exp(panel[c]["L"]).max() > 1]
    OUT[f"F_countries_over1_{proto}"] = len(over)
    OUT[f"F_count_min_over1_{proto}"] = min(panel[c]["count"] for c in over) if over else np.nan
    OUT[f"F_count_max_under1_{proto}"] = max(panel[c]["count"] for c in panel if c not in over)
    OUT[f"F_rho_max_{proto}"] = rmax[proto]
    OUT[f"F_rho_c_median_{proto}"] = float(np.median(list(scale.values())))
print(f"F: largest rho_t in the matched model: {rmax['RS']:.3f} (original), {rmax['main']:.3f} (main); "
      f"countries above 1: {OUT['F_countries_over1_RS']} and {OUT['F_countries_over1_main']}, "
      f"each with a median count of at least {OUT['F_count_min_over1_RS']:.0f} and {OUT['F_count_min_over1_main']:.0f} a week")

# ------------------------------------------------------------------ Part G: country groups after adjustment
# The first testing adjustment (B and T) was run on the main countries only.  The reviewer asked why
# the proxy kept r = 0.27 there.  G records the same adjustments by country group, and a z-test of the
# difference between the main and held-out pooled values (Fisher scale; standard errors read off the
# 95 % DerSimonian-Laird intervals).  It is one of several possible subgroup comparisons: descriptive.
from scipy.stats import norm
P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
for proto in ["RS", "main"]:
    for adj in ["none", "B", "B_year", "B_T"]:
        zz = {}
        for grp in ["main", "holdout", "all"]:
            x = P7[(P7.protocol == proto) & (P7.group == grp) & (P7["sample"] == "testing") & (P7.adjust == adj)
                   & (P7.outcome == "size") & (P7.predictor == "lam_mean")]
            if len(x) != 1:
                stop(f"G: {proto} {grp} {adj} not found in s7_pooled.csv")
            x = x.iloc[0]
            OUT[f"G_{proto}_{grp}_{adj}_r"], OUT[f"G_{proto}_{grp}_{adj}_lo"], OUT[f"G_{proto}_{grp}_{adj}_hi"] = x.r, x.lo, x.hi
            OUT[f"G_{proto}_{grp}_{adj}_k"] = x.k
            OUT[f"G_{proto}_{grp}_{adj}_p"] = x.p_shuffle
            zz[grp] = (np.arctanh(x.r), (np.arctanh(x.hi) - np.arctanh(x.lo)) / (2 * 1.959964))
        dz = zz["main"][0] - zz["holdout"][0]
        se = np.hypot(zz["main"][1], zz["holdout"][1])
        OUT[f"G_{proto}_{adj}_diff_p"] = float(2 * norm.sf(abs(dz) / se))
print(f"G: original protocol given B: main {OUT['G_RS_main_B_r']:.2f}, held-out {OUT['G_RS_holdout_B_r']:.2f} "
      f"(difference p {OUT['G_RS_B_diff_p']:.3f}); main protocol: {OUT['G_main_main_B_r']:.2f}, {OUT['G_main_holdout_B_r']:.2f}")

# ------------------------------------------------------------------ Part H: heterogeneity of the main pooled values
# Reviewer A asked for tau^2, I^2 and Q.  The per-country (partial) correlations are recomputed from
# s7_seasons.csv with the functions of s11_matched_sim.py; the pooled r must equal s7_pooled.csv (check H1).
# Q = sum w (z - z_F)^2 with w = 1/v, v = 1/(n - p - 3); I^2 = max(0, (Q - (k - 1))/Q).
from scipy.stats import chi2
S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
het = []
for proto in ["RS", "main"]:
    for pred in ["lam_mean", "mean_I"]:
        for sample, adj, covs in [("full", "none", []), ("full", "year", ["season"]), ("testing", "B", ["logB"]),
                                  ("testing", "B_year", ["logB", "season"])]:
            d = S7[S7.protocol == proto].dropna(subset=[pred, "size"])
            if sample == "testing":
                d = d.dropna(subset=["logB", "logT"])
                nn = d.groupby("country").size()
                d = d[d.country.isin(nn[nn >= 6].index)]
            rs, ns = [], []
            for c, g in d.groupby("country"):
                rs.append(s11.partial_r(g[pred].to_numpy(float), g["size"].to_numpy(float), [g[c_].to_numpy(float) for c_ in covs]))
                ns.append(len(g))
            r_pool, k = s11.dl_pool(rs, ns, len(covs))
            ref = P7[(P7.protocol == proto) & (P7.group == "all") & (P7["sample"] == sample) & (P7.adjust == adj)
                     & (P7.outcome == "size") & (P7.predictor == pred)]
            if len(ref) != 1 or abs(ref.r.iloc[0] - r_pool) > 1e-6:
                stop(f"H1: {proto} {pred} {adj}: {r_pool:.4f} differs from s7_pooled.csv")
            r_, n_ = np.asarray(rs, float), np.asarray(ns, float)
            ok = np.isfinite(r_) & (n_ - len(covs) - 3 > 0)
            z, w = np.arctanh(np.clip(r_[ok], -0.999999, 0.999999)), n_[ok] - len(covs) - 3
            zf = np.sum(w * z) / np.sum(w)
            Q = float(np.sum(w * (z - zf) ** 2))
            het.append(dict(protocol=proto, predictor=pred, adjust=adj, k=int(ok.sum()), r=r_pool, Q=Q,
                            p_Q=float(chi2.sf(Q, ok.sum() - 1)), I2=max(0.0, (Q - (ok.sum() - 1)) / Q) if Q > 0 else 0.0,
                            tau2=float(ref.tau2.iloc[0])))
H = pd.DataFrame(het)
H.to_csv(os.path.join(DER, "s12_heterogeneity.csv"), index=False)
print("H1 passed: pooled values reproduced; heterogeneity written")
print(H.round(3).to_string(index=False))

# ------------------------------------------------------------------ Part I: proxy minus mean incidence given B and year
# Table 1 lacked this row.  The bootstrap comparison of s7_robustness.py (imported, not changed) is
# run with B and year as covariates.  I1: with B alone it must reproduce the point estimate of s7_compare.csv.
import s7_robustness as s7r
C7 = pd.read_csv(os.path.join(DER, "s7_compare.csv"))
for proto in ["RS", "main"]:
    data = S7[S7.protocol == proto].dropna(subset=["logB", "logT"])
    chk = s7r.compare(data, np.random.default_rng(1), ("logB",))
    ref = C7[(C7.protocol == proto) & (C7.group == "all") & (C7.adjust == "B")].iloc[0]
    if abs(chk["diff"] - ref["diff"]) > 1e-9 or chk["k"] != ref["k"]:
        stop(f"I1: {proto}: compare() given B gives {chk['diff']:.4f}, s7_compare.csv {ref['diff']:.4f}")
    res = s7r.compare(data, np.random.default_rng(1202), ("logB", "season"))
    OUT[f"I_{proto}_diff"], OUT[f"I_{proto}_lo"], OUT[f"I_{proto}_hi"], OUT[f"I_{proto}_k"] = res["diff"], res["lo"], res["hi"], res["k"]
print(f"I1 passed; difference given B and year: original {OUT['I_RS_diff']:.2f} [{OUT['I_RS_lo']:.2f}, {OUT['I_RS_hi']:.2f}], "
      f"main {OUT['I_main_diff']:.2f} [{OUT['I_main_lo']:.2f}, {OUT['I_main_hi']:.2f}]")

# ------------------------------------------------------------------ Part J: second-moment drift constant
# The revised-version review suggested the constant should be -(iota + iota^2 - (1+m^2)/2).  With
# W2(x) = 1 + x^2, (1+m^2)/2 W2(x) - E[W2(x')|x] has constant -(iota + iota^2 + (1-m^2)/2), as printed.
xx = sp_.symbols("x", positive=True)
EW2 = 1 + (mm * xx + it) + (mm * xx + it) ** 2
zero((1 + mm ** 2) / 2 * (1 + xx ** 2) - EW2
     - ((1 - mm ** 2) / 2 * xx ** 2 - (mm + 2 * mm * it) * xx - (it + it ** 2 + (1 - mm ** 2) / 2)), "J1 drift constant")
print("J1 passed: the printed drift constant is correct")

pd.DataFrame(sorted(OUT.items()), columns=["name", "value"]).to_csv(os.path.join(DER, "s12_checks.csv"), index=False)
print("ALL CHECKS PASSED")
