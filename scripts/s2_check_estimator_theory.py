"""
s2_check_estimator_theory.py  --  numerical check of Theorem 1 (Stage 2 report)
==============================================================================

What this script checks
-----------------------
Section 3 of the Stage 2 report derives, step by step, what the through-origin
multiplier of Rypdal & Sugihara (2019),

        lambda_hat = sum_t y_t y_{t+1} / sum_t y_t^2 ,

converges to when the weekly counts y_t come from the simplest stochastic model
of an inter-outbreak period:

  latent infections (branching process with immigration)
        x_{t+1} | x_t  ~  Poisson( m x_t + iota )
  reported cases (Poisson reporting with background)
        y_t | x_t      ~  Poisson( rho x_t + b )

Theorem 1 (report, eq. 3.12):
        lambda_inf = ( rho^2 m s2 + mu_y^2 ) / ( rho^2 s2 + mu_y + mu_y^2 ),
        with mu = iota/(1-m), s2 = mu/(1-m^2), mu_y = rho mu + b.
Corollary (report, eq. 3.15): the moment-corrected estimator
        m_hat_c = gamma1_hat / (gamma0_hat - y_bar)
converges to the true weekly multiplier m.

This script simulates long series and compares.  It is a check of algebra,
not a result of the paper; the pilot (Stage 2b) runs only after Bernard's "next".

Built-in checks (stop with a clear error if any fails)
  T1  simulated lambda_hat agrees with lambda_inf to within 0.005 on every grid point;
  T2  m_hat_c agrees with m to within 0.02 on every grid point;
  T3  the simulated stationary mean and variance of x agree with mu and s2
      (an independent route to the two moments the theorem is built on);
  T4  re-running with the same seed reproduces the table exactly.

Output: data/derived/s2_theorem_check.csv   (one row per grid point)
Run from the project root:  python scripts/s2_check_estimator_theory.py
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "derived")
os.makedirs(OUT, exist_ok=True)
T_LONG = 400_000          # weeks simulated per grid point (long, so sampling error is small)
BURN = 2_000              # weeks discarded so the chain forgets its start
SEED = 20261212


def theory(m, iota, rho, b):
    """Return (mu, s2, mu_y, lambda_inf) from eqs. (3.4), (3.6), (3.8), (3.12)."""
    mu = iota / (1.0 - m)
    s2 = mu / (1.0 - m ** 2)
    mu_y = rho * mu + b
    lam = (rho ** 2 * m * s2 + mu_y ** 2) / (rho ** 2 * s2 + mu_y + mu_y ** 2)
    return mu, s2, mu_y, lam


def simulate_all(M, IOTA, RHO, B, T, rng):
    """Simulate all grid points at once (one column each) for T weeks.

    x[t+1] ~ Poisson(m x[t] + iota)  -- latent branching process with immigration
    y[t]   ~ Poisson(rho x[t] + b)   -- reported cases
    """
    k = len(M)
    x = np.empty((T + BURN, k))
    x[0] = IOTA / (1 - M)                      # start near the stationary mean
    for t in range(T + BURN - 1):
        x[t + 1] = rng.poisson(M * x[t] + IOTA)
    x = x[BURN:]
    y = rng.poisson(RHO * x + B).astype(float)
    return x, y


def run(seed):
    rng = np.random.default_rng(seed)
    grid = list(itertools.product([0.5, 0.7, 0.85, 0.95],   # m: weekly multiplier
                                  [0.5, 2.0, 10.0],          # iota: imported infections / week
                                  [1.0, 0.3],                # rho: reporting fraction
                                  [0.0, 1.0]))               # b: background reports / week
    M, IOTA, RHO, B = (np.array(c, dtype=float) for c in zip(*grid))
    X, Y = simulate_all(M, IOTA, RHO, B, T_LONG, rng)
    rows = []
    for j, (m, iota, rho, b) in enumerate(grid):
        x, y = X[:, j], Y[:, j]
        mu, s2, mu_y, lam = theory(m, iota, rho, b)
        lam_hat = np.sum(y[:-1] * y[1:]) / np.sum(y[:-1] ** 2)   # Rypdal-Sugihara estimator
        yb = y.mean()
        g0 = np.mean((y - yb) ** 2)                               # lag-0 autocovariance
        g1 = np.mean((y[:-1] - yb) * (y[1:] - yb))                # lag-1 autocovariance
        m_c = g1 / (g0 - yb)                                      # corrected estimator
        rows.append(dict(m=m, iota=iota, rho=rho, b=b, mu=mu, s2=s2,
                         sim_mean_x=x.mean(), sim_var_x=x.var(),
                         lambda_inf=lam, lambda_hat_sim=lam_hat, m_hat_c=m_c))
    return pd.DataFrame(rows)


tab = run(SEED)
# T1
err1 = (tab.lambda_hat_sim - tab.lambda_inf).abs().max()
if err1 > 0.005:
    sys.exit(f"STOP T1: |lambda_hat - lambda_inf| reaches {err1:.4f} > 0.005")
# T2
err2 = (tab.m_hat_c - tab.m).abs().max()
if err2 > 0.02:
    sys.exit(f"STOP T2: |m_hat_c - m| reaches {err2:.4f} > 0.02")
# T3 (relative errors; variance converges more slowly near m = 1)
e_mu = ((tab.sim_mean_x - tab.mu) / tab.mu).abs().max()
e_s2 = ((tab.sim_var_x - tab.s2) / tab.s2).abs().max()
if e_mu > 0.02 or e_s2 > 0.05:
    sys.exit(f"STOP T3: stationary moments off (mean {e_mu:.3f}, variance {e_s2:.3f})")
# T4
if not tab.equals(run(SEED)):
    sys.exit("STOP T4: same seed did not reproduce the table")
tab.to_csv(os.path.join(OUT, "s2_theorem_check.csv"), index=False)
print(f"T1 passed: max |lambda_hat - lambda_inf| = {err1:.4f}")
print(f"T2 passed: max |m_hat_c - m| = {err2:.4f}")
print(f"T3 passed: max relative error mean {e_mu:.4f}, variance {e_s2:.4f}")
print("T4 passed: same seed reproduces the table")
print(f"range of lambda_inf over grid: {tab.lambda_inf.min():.3f} to {tab.lambda_inf.max():.3f} "
      f"(true m from 0.5 to 0.95)")
print("ALL CHECKS PASSED")
