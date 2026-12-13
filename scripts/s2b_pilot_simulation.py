"""
s2b_pilot_simulation.py  --  pilot test P4: does the bias matter in a seasonal epidemic?
======================================================================================

Pass mark (Stage 2a report, Section 5, written before this script was run)
  In seasonally forced stochastic simulations tuned to the count levels seen in
  the usable series' assessment windows, the rank correlation with the true
  susceptible pool must differ between <lambda> and m_c by at least 0.10 in at
  least one realistic import scenario.  Below 0.05 everywhere = fail.

Model (one "season" = one quiet assessment block; seasons are independent)
  s     = S*/N, the susceptible fraction at the start of the block, drawn
          uniformly on [0.25, 0.38] each season  -> the quantity to be ranked
  beta_k= beta_bar (1 + a cos(2 pi (k - k_peak)/52)), k = 0..26 (27 weeks),
          beta_bar = 2.0, a = 0.3, k_peak = 32  (block sits in the trough and
          early rise of the transmission season; the weekly multiplier
          m_k = beta_k S_k/N stays below 1 inside the block)
  x_{k+1} ~ Poisson(beta_k S_k x_k / N + iota),  S_{k+1} = S_k - x_{k+1}
  y_k     ~ Poisson(rho x_k), rho = 0.5          (reported cases)
  iota    = imported infections per week for that season =
            iota_bar * LogNormal with mean 1 and coefficient of variation c
  Count level: iota_bar chosen so that the median reported count in the block is
  about 30 or about 250 (the range of the usable series in P3: 26.5 to 276).
  A low level (about 5) is also run for information; it is not part of the pass mark.
  Import variability c in {0, 0.5, 1.0}.
  Each scenario: 300 simulated sites x 20 seasons.

Estimators per season (same code as the data analysis, ds_core):
  <lambda> : mean of 12-pair running lambda over the last 16 window-end weeks
  m_c      : corrected multiplier on the whole 27-week block
  <I>      : mean reported count in the block
  For each site: Spearman rank correlation of each estimator with the true s.

Checks (stop with a clear error)
  S1 conservation: S_0 - S_end equals the total of new infections, exactly;
  S2 known limit: with no seasonality (a = 0), S held fixed, and a very long block, lambda over
     the block equals Theorem 1's lambda_inf (m = beta s, rho = 0.5, b = 0) to 0.01;
  S3 the same seed reproduces the summary exactly;
  S4 every block keeps m_k < 1 (the quiet-period assumption of the theory).
Outputs: data/derived/s2b_sim_sites.csv (per site), s2b_sim_summary.csv
Run from the project root:  python scripts/s2b_pilot_simulation.py
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
N, RHO, BETA_BAR, AMP, K_PEAK, BLOCK = 1_000_000, 0.5, 2.0, 0.3, 32, 27
S_LO, S_HI = 0.25, 0.38
SITES, SEASONS, SEED = 300, 20, 7
T_WIN, N_ASSESS = 12, 16


def beta(k, amp=AMP):
    return BETA_BAR * (1 + amp * np.cos(2 * np.pi * (k - K_PEAK) / 52))


def simulate_blocks(s, iota, rng, weeks=BLOCK, amp=AMP, burn=20, deplete=True):
    """Simulate one block per entry of s (vectorised). Returns y (weeks x n), m_max, S-check."""
    n = len(s)
    S = s * N
    S0 = S.copy()
    # start x at its quasi-stationary level for the first week's multiplier,
    # then run 'burn' weeks at that week's beta so the start is forgotten
    m0 = beta(0, amp) * s
    x = rng.poisson(iota / np.maximum(1 - m0, 0.05)).astype(float)
    newinf = np.zeros(n)
    for _ in range(burn):
        x = rng.poisson(beta(0, amp) * S * x / N + iota).astype(float)
    y = np.empty((weeks, n)); mmax = np.zeros(n)
    for k in range(weeks):
        y[k] = rng.poisson(RHO * x)
        m_k = beta(k, amp) * S / N
        mmax = np.maximum(mmax, m_k)
        x = rng.poisson(m_k * x + iota).astype(float)
        if deplete:                              # deplete=False only for check S2
            x = np.minimum(x, S)                 # cannot infect more than remain
            S = S - x
        newinf += x
    cons = np.max(np.abs((S0 - S) - newinf))     # S1
    return y, mmax, cons


def iota_for_level(level):
    """Mean imports giving roughly 'level' reported cases per week in the block."""
    m_mid = beta(13) * 0.5 * (S_LO + S_HI)
    return level * (1 - m_mid) / RHO


def lognormal_factor(c, size, rng):
    if c == 0:
        return np.ones(size)
    sig2 = np.log(1 + c ** 2)
    return rng.lognormal(-sig2 / 2, np.sqrt(sig2), size)


def run(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for level in [30, 250, 5]:
        for c in [0.0, 0.5, 1.0]:
            ib = iota_for_level(level)
            for site in range(SITES):
                s = rng.uniform(S_LO, S_HI, SEASONS)
                iota = ib * lognormal_factor(c, SEASONS, rng)
                y, mmax, cons = simulate_blocks(s, iota, rng)
                if cons != 0:
                    sys.exit("STOP S1: susceptibles not conserved")
                if mmax.max() >= 1:
                    sys.exit("STOP S4: weekly multiplier reached 1 inside a block")
                lam = np.array([np.nanmean(dc.rolling_lambda(y[:, j], T_WIN)[BLOCK - N_ASSESS:])
                                for j in range(SEASONS)])
                mc = np.array([dc.corrected_m(y[:, j]) for j in range(SEASONS)])
                mI = y.mean(axis=0)
                rec = dict(level=level, c=c, site=site, median_count=float(np.median(y)))
                for nm, v in [("lam", lam), ("mc", mc), ("meanI", mI)]:
                    ok = np.isfinite(v)
                    rec[f"rs_{nm}"] = (stats.spearmanr(v[ok], s[ok])[0] if ok.sum() >= 5 else np.nan)
                rec["mc_undefined"] = int((~np.isfinite(mc)).sum())
                rows.append(rec)
    sites = pd.DataFrame(rows)
    summ = (sites.groupby(["level", "c"])
                 .agg(median_count=("median_count", "median"),
                      rs_lam=("rs_lam", "mean"), rs_mc=("rs_mc", "mean"),
                      rs_meanI=("rs_meanI", "mean"),
                      mc_undefined_per_site=("mc_undefined", "mean"))
                 .reset_index())
    summ["diff_lam_minus_mc"] = summ["rs_lam"] - summ["rs_mc"]
    return sites, summ


# S2: known limit, no seasonality, long block, constant imports
rng0 = np.random.default_rng(99)
s_test, iota_test = np.array([0.35]), np.array([20.0])
# depletion is switched off here: Theorem 1 holds S* fixed (over 200 000 weeks
# the imports alone would otherwise use up the susceptibles)
y_long, _, _ = simulate_blocks(s_test, iota_test, rng0, weeks=200_000, amp=0.0, burn=200,
                               deplete=False)
m = BETA_BAR * 0.35
mu = 20.0 / (1 - m); s2 = mu / (1 - m ** 2); mu_y = RHO * mu
lam_inf = (RHO ** 2 * m * s2 + mu_y ** 2) / (RHO ** 2 * s2 + mu_y + mu_y ** 2)
lam_sim = dc.lambda_window(y_long[:, 0])
if abs(lam_sim - lam_inf) > 0.01:
    sys.exit(f"STOP S2: long-block lambda {lam_sim:.4f} vs Theorem 1 {lam_inf:.4f}")
print(f"S2 passed: long-block lambda {lam_sim:.4f} vs Theorem 1 {lam_inf:.4f} (m = {m:.2f})")

sites, summ = run(SEED)
_, summ2 = run(SEED)
if not summ.equals(summ2):
    sys.exit("STOP S3: same seed gave a different summary")
print("S1/S3/S4 passed: conservation exact, reproducible, m_k < 1 in every block")
summ["realistic"] = summ["level"].isin([30, 250])
ok_real = summ[summ.realistic]
best = ok_real["diff_lam_minus_mc"].abs().max()
verdict = "PASS" if best >= 0.10 else ("FAIL" if best < 0.05 else "BORDERLINE")
summ["P4_verdict"] = verdict
sites.to_csv(os.path.join(DER, "s2b_sim_sites.csv"), index=False)
summ.to_csv(os.path.join(DER, "s2b_sim_summary.csv"), index=False)
print(summ.to_string(index=False))
print(f"P4 verdict: {verdict} (largest |difference| in realistic scenarios = {best:.3f}; mark 0.10)")
