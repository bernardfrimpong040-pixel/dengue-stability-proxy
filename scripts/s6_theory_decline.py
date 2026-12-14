"""
s6_theory_decline.py  --  Theorem 2 in its decomposed form, checked on falling blocks
====================================================================================
Why this script exists
  In the influenza data most assessment windows lie on the decline after the previous
  season (counts fall in 96 % of main-protocol seasons), whereas the earlier checks of
  Theorem 2 (s3_theory_rising.py) used blocks in the trough and early rise.  Theorem 2
  holds for any sequence m_t, so it should describe falling blocks too.  This script
  (i) checks an exact rewriting of Theorem 2 that makes its meaning plain, and
  (ii) checks Theorem 2 against simulation on falling blocks.

The rewriting (b = 0).  From mu_{t+1} = m_t mu_t + iota, the growth term is exactly
      G_t = mu_{t+1}/mu_t - 1 = m_t - 1 + iota/mu_t .
  Substituting into lambda_t = (1 + G_t + m_t Q_t)/(1 + Q_t + 1/(rho mu_t)):
      lambda_t = A_t m_t + I_t,
      A_t = (1 + Q_t)/(1 + Q_t + 1/(rho mu_t))      (attenuation by reporting noise, < 1)
      I_t = (iota/mu_t)/(1 + Q_t + 1/(rho mu_t))    (import term).
  Far above the import-sustained level (iota/mu_t -> 0) with many reports (rho mu_t
  large), lambda_t -> m_t; near that level the import term pulls lambda_t towards 1.

Falling blocks (fixed before running): 27 weeks with transmission falling after its
  peak, beta_k = 2 (1 + 0.3 cos(2 pi k / 52)), k = 0..26; fixed susceptible fraction
  s in {0.25, 0.30, 0.38} (m_k = beta_k s < 1); imports iota set so that the
  import-sustained level is about 30 reported cases per week at rho = 0.5; the block
  starts F = 10 or 50 times above that level (x_0 ~ Poisson(F iota / (1 - m_0))).
  3000 independent seasons per scenario, no depletion (as the theory holds S fixed).

Checks (stop with a clear error)
  D1 G_t = m_t - 1 + iota/mu_t and lambda_t = A_t m_t + I_t agree with the Theorem 2
     formula to 1e-12 on random sequences (also with Q_t and rho varied);
  D2 at G_t = 0 (stationary mean) the decomposition equals Theorem 1 to 1e-12;
  D3 on every falling scenario, the pooled ratio over the simulated seasons agrees with
     Theorem 2 for every 12-pair window to within 0.01;
  D4 a second run reproduces every output.
Outputs: data/derived/s6_theory_decline.csv (per scenario and window end: theory and
         simulation), s6_theory_decline_weeks.csv (per scenario and week: m_t, mu_t,
         A_t, I_t, lambda_t)
Run from the project root:  python scripts/s6_theory_decline.py
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
RHO, BLOCK, T_WIN, N_SEASONS, SEED = 0.5, 27, 12, 3000, 13
SS, FS = [0.25, 0.30, 0.38], [10, 50]


def beta_fall(k):
    return 2.0 * (1 + 0.3 * np.cos(2 * np.pi * k / 52))


def recursion(m, iota, mu0, V0):
    """Exact mean and variance of x_t (eq. recursions of Theorem 2)."""
    mu, V = [mu0], [V0]
    for t in range(len(m) - 1):
        mu.append(m[t] * mu[-1] + iota)
        V.append(m[t] * mu[-2] + iota + m[t] ** 2 * V[-1])
    return np.array(mu), np.array(V)


def lam_formula(m, mu, V, iota, rho):
    """Theorem 2 per-week form (b = 0), and the decomposition A m + I."""
    G = mu[1:] / mu[:-1] - 1
    Q = V[:-1] / mu[:-1] ** 2
    lam = (1 + G + m[:-1] * Q) / (1 + Q + 1 / (rho * mu[:-1]))
    den = 1 + Q + 1 / (rho * mu[:-1])
    A, I = (1 + Q) / den, (iota / mu[:-1]) / den
    return lam, A, I, G, Q


def expected_products(m, mu, V, iota, rho):
    """E[y_t y_{t+1}] and E[y_t^2] (b = 0)."""
    Eyy = rho ** 2 * m[:-1] * (V[:-1] + mu[:-1] ** 2) + rho ** 2 * iota * mu[:-1]
    Ey2 = rho ** 2 * V + rho * mu + (rho * mu) ** 2
    return Eyy, Ey2


def run(seed):
    rng = np.random.default_rng(seed)
    # D1: random sequences
    for _ in range(200):
        n = 30
        m = rng.uniform(0.2, 0.97, n); iota = rng.uniform(0.1, 50); rho = rng.uniform(0.1, 1)
        mu, V = recursion(m, iota, rng.uniform(1, 5000), rng.uniform(1, 1e5))
        lam, A, I, G, Q = lam_formula(m, mu, V, iota, rho)
        if not (np.allclose(G, m[:-1] - 1 + iota / mu[:-1], rtol=0, atol=1e-12)
                and np.allclose(lam, A * m[:-1] + I, rtol=0, atol=1e-12)):
            sys.exit("STOP D1: decomposition differs from Theorem 2")
        Eyy, Ey2 = expected_products(m, mu, V, iota, rho)
        if not np.allclose(lam, Eyy / Ey2[:-1], rtol=1e-10, atol=0):
            sys.exit("STOP D1: per-week form differs from the ratio of expected products")
    # D2: stationary case equals Theorem 1
    for m0, iota, rho in itertools.product([0.5, 0.8, 0.95], [0.5, 2, 10], [0.3, 1.0]):
        mu_s = iota / (1 - m0); s2 = mu_s / (1 - m0 ** 2); my = rho * mu_s
        th1 = (rho ** 2 * m0 * s2 + my ** 2) / (rho ** 2 * s2 + my + my ** 2)
        Q = s2 / mu_s ** 2; den = 1 + Q + 1 / (rho * mu_s)
        if abs((1 + Q) / den * m0 + (iota / mu_s) / den - th1) > 1e-12:
            sys.exit("STOP D2: decomposition at G = 0 differs from Theorem 1")
    rows, wrows = [], []
    for s, F in itertools.product(SS, FS):
        m = beta_fall(np.arange(BLOCK)) * s
        iota = 30 * (1 - m[-1]) / RHO                         # import level ~30 reports/week
        X0 = F * iota / (1 - m[0])
        mu, V = recursion(m, iota, X0, X0)                     # Poisson start: mean = variance
        lam, A, I, G, Q = lam_formula(m, mu, V, iota, RHO)
        for t in range(BLOCK - 1):
            wrows.append(dict(s=s, F=F, week=t, m=m[t], mu=mu[t], reports=RHO * mu[t], G=G[t], Q=Q[t],
                              A=A[t], I=I[t], lam_t=lam[t], lam_minus_m=lam[t] - m[t]))
        Eyy, Ey2 = expected_products(m, mu, V, iota, RHO)
        # simulation
        x = rng.poisson(X0, N_SEASONS).astype(float)
        Y = np.empty((BLOCK, N_SEASONS))
        for k in range(BLOCK):
            Y[k] = rng.poisson(RHO * x)
            x = rng.poisson(m[k] * x + iota).astype(float)
        for t_end in range(T_WIN, BLOCK):
            pairs = range(t_end - T_WIN, t_end)                # pairs (u, u+1)
            th = sum(Eyy[u] for u in pairs) / sum(Ey2[u] for u in pairs)
            sim = sum((Y[u] * Y[u + 1]).sum() for u in pairs) / sum((Y[u] ** 2).sum() for u in pairs)
            if abs(sim - th) > 0.01:
                sys.exit(f"STOP D3: s={s}, F={F}, window end {t_end}: simulation {sim:.4f} vs theory {th:.4f}")
            m_bar = np.mean([m[u] for u in pairs])
            rows.append(dict(s=s, F=F, window_end=t_end, theory=th, simulation=sim, abs_err=abs(sim - th),
                             mean_m_in_window=m_bar))
    return pd.DataFrame(rows), pd.DataFrame(wrows)


R1, W1 = run(SEED)
print("D1/D2 passed: G_t = m_t - 1 + iota/mu_t and lambda_t = A_t m_t + I_t are exact; G = 0 gives Theorem 1")
print(f"D3 passed: Theorem 2 matches simulation on falling blocks (max error {R1.abs_err.max():.4f})")
R2, W2 = run(SEED)
if not (R1.equals(R2) and W1.equals(W2)):
    sys.exit("STOP D4: second run differs")
print("D4 passed: reproducible")
R1.to_csv(os.path.join(DER, "s6_theory_decline.csv"), index=False)
W1.to_csv(os.path.join(DER, "s6_theory_decline_weeks.csv"), index=False)
hi = W1[W1.reports >= 300]; lo = W1[W1.reports <= 45]
print(f"weeks with >= 300 expected reports: {len(hi)}; max |lambda_t - m_t| = {hi.lam_minus_m.abs().max():.3f}; "
      f"import share I_t/lambda_t <= {(hi.I / hi.lam_t).max():.3f}")
print(f"weeks near the import level (<= 45 reports): {len(lo)}; lambda_t - m_t from {lo.lam_minus_m.min():.3f} "
      f"to {lo.lam_minus_m.max():.3f}; import share from {(lo.I / lo.lam_t).min():.2f} to {(lo.I / lo.lam_t).max():.2f}")
