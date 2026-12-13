"""
s3_theory_rising.py  --  gate P5: theory of the multiplier on a rising transmission arm
======================================================================================

Pass mark (Stage 2b pilot report, Option 1, written before this work)
  A closed-form or asymptotic expression for the limit of lambda_hat under a
  rising multiplier must
   (A) agree with simulation to within 0.02 across the simulated range, and
   (B) reproduce the ranking advantage of lambda_hat over mean incidence seen in
       the P4 simulation (same sign, within 0.10).

The expression tested (Stage 3a report, Theorem 2 and eq. (4.9)):
  latent  x_{t+1} | x_t ~ Poisson(m_t x_t + iota),  reports y_t | x_t ~ Poisson(rho x_t)
  exact moment recursions   mu_{t+1} = m_t mu_t + iota
                            V_{t+1}  = m_t^2 V_t + m_t mu_t + iota
  per-week value            lambda_t = (1 + G_t + m_t Q_t) / (1 + Q_t + 1/(rho mu_t)),
                            G_t = mu_{t+1}/mu_t - 1,  Q_t = V_t / mu_t^2
  window value              Lambda_W = sum_t w_t lambda_t,  w_t = E[y_t^2] / sum_s E[y_s^2]
  The reported quantity <lambda> averages Lambda_W over the complete window ends of the
  27-week block (15 of them), exactly as the P4 simulation averaged lambda_hat.

The simulator is the P4 one (s2b_pilot_simulation.py): same model, same parameters.
Susceptible depletion inside the block is followed in the theory through the
expected number of new infections (it is under 5 % of S over a block).

Checks (stop with a clear error)
  K1 with no seasonality the recursion reproduces Theorem 1's closed form (1e-9);
  K2 Theorem 2 is the exact ensemble limit: pooling numerators and denominators
     over many simulated replicates matches Lambda_W within 0.005;
  K3 the simulator used here gives exactly the P4 simulator's output for one seed;
  K4 same seed, same results.
Outputs: data/derived/s3_theory_grid.csv  (part A),  s3_theory_ranking.csv (part B)
Run from the project root:  python scripts/s3_theory_rising.py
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

# ---- the P4 simulator, loaded from its own file (functions only, not its run) ----
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2b_pilot_simulation.py")).read()
src = src.split("# S2: known limit")[0]          # definitions and parameters only
P4 = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2b_pilot_simulation.py")}
exec(src, P4)
simulate_blocks, beta, iota_for_level, lognormal_factor = (
    P4["simulate_blocks"], P4["beta"], P4["iota_for_level"], P4["lognormal_factor"])
N, RHO, BLOCK, T_WIN, N_ASSESS = P4["N"], P4["RHO"], P4["BLOCK"], P4["T_WIN"], P4["N_ASSESS"]
S_LO, S_HI, SITES, SEASONS = P4["S_LO"], P4["S_HI"], P4["SITES"], P4["SEASONS"]
# A 27-week block holds 15 complete 12-pair windows (window ends 12..26); P4 averaged
# exactly these (its nanmean skips the incomplete 16th), so the theory does the same.
FIRST_END = max(T_WIN, BLOCK - N_ASSESS)


def theory_block(s, iota, amp=None, weeks=BLOCK, burn=20):
    """Exact first two moments of x and y through the block (Theorem 2).

    Mirrors simulate_blocks(): burn-in at beta(0) with S fixed, started at the
    stationary moments for that multiplier; then 'weeks' block weeks in which
    m_k = beta(k) S_k / N and S falls by the expected new infections.
    Returns arrays (length weeks) of mu, V, Ey, Eyy (E[y_k y_{k+1}]), Ey2, G, m.
    """
    amp = P4["AMP"] if amp is None else amp
    m0 = beta(0, amp) * s
    mu = iota / (1 - m0); V = mu / (1 - m0 ** 2)     # stationary start (eqs 3.7, 3.9)
    for _ in range(burn):                             # burn-in, S fixed
        mu, V = m0 * mu + iota, m0 ** 2 * V + m0 * mu + iota
    S = s * N
    out = {k: np.empty(weeks) for k in ["mu", "V", "Ey", "Eyy", "Ey2", "G", "m"]}
    for k in range(weeks):
        m = beta(k, amp) * S / N
        mu_n = m * mu + iota
        V_n = m ** 2 * V + m * mu + iota
        out["mu"][k], out["V"][k], out["m"][k] = mu, V, m
        out["Ey"][k] = RHO * mu
        out["Ey2"][k] = RHO ** 2 * V + RHO * mu + (RHO * mu) ** 2
        out["Eyy"][k] = RHO ** 2 * m * (V + mu ** 2) + RHO ** 2 * iota * mu   # b = 0
        out["G"][k] = mu_n / mu - 1
        S = S - mu_n                                   # expected depletion
        mu, V = mu_n, V_n
    return out


def theory_lambda(th):
    """<Lambda>: Lambda_W of each complete 12-pair window in the block, averaged."""
    vals = []
    for t in range(FIRST_END, BLOCK):                # window ends t: pairs (t-12 .. t-1, +1)
        idx = np.arange(t - T_WIN, t)
        vals.append(th["Eyy"][idx].sum() / th["Ey2"][idx].sum())
    return float(np.mean(vals))


def per_week_form(th):
    """The same window values through eq. (4.9): weighted mean of lambda_t."""
    Q = th["V"] / th["mu"] ** 2
    lam_t = (1 + th["G"] + th["m"] * Q) / (1 + Q + 1 / (RHO * th["mu"]))
    vals = []
    for t in range(FIRST_END, BLOCK):
        idx = np.arange(t - T_WIN, t)
        w = th["Ey2"][idx] / th["Ey2"][idx].sum()
        vals.append(np.sum(w * lam_t[idx]))
    return float(np.mean(vals))


# ---------------- K1: stationary limit reproduces Theorem 1 ----------------
s0, i0 = 0.35, 20.0
th = theory_block(s0, i0, amp=0.0, weeks=400, burn=0)
m = P4["BETA_BAR"] * s0
# with amp = 0 and no depletion the stationary start stays stationary; depletion in
# the block changes m slightly, so compare the first window, before depletion matters
mu = i0 / (1 - m); s2 = mu / (1 - m ** 2); mu_y = RHO * mu
lam1 = (RHO ** 2 * m * s2 + mu_y ** 2) / (RHO ** 2 * s2 + mu_y + mu_y ** 2)
lam_w0 = th["Eyy"][:1].sum() / th["Ey2"][:1].sum()
if abs(lam_w0 - lam1) > 1e-9:
    sys.exit(f"STOP K1: recursion gives {lam_w0:.10f}, Theorem 1 gives {lam1:.10f}")
if abs(per_week_form(theory_block(0.3, 5.0)) - theory_lambda(theory_block(0.3, 5.0))) > 1e-12:
    sys.exit("STOP K1: eq. (4.9) and the direct ratio of expected sums disagree")
print("K1 passed: recursion reproduces Theorem 1; eq. (4.9) equals the direct ratio")

# ---------------- K3: same simulator as P4 ----------------
rngA, rngB = np.random.default_rng(5), np.random.default_rng(5)
yA = simulate_blocks(np.array([0.3, 0.33]), np.array([20.0, 20.0]), rngA)[0]
exec_ns = {}
yB = P4["simulate_blocks"](np.array([0.3, 0.33]), np.array([20.0, 20.0]), rngB)[0]
if not np.array_equal(yA, yB):
    sys.exit("STOP K3: simulator differs from P4")
print("K3 passed: same simulator as P4")


# ---------------- Part A: theory vs simulation over the simulated range ----------------
def part_a(seed, reps=3000):
    rng = np.random.default_rng(seed)
    rows = []
    for level in [30, 250]:
        ib = iota_for_level(level)
        for s in [0.25, 0.29, 0.33, 0.38]:
            y, _, _ = simulate_blocks(np.full(reps, s), np.full(reps, ib), rng)
            lam = np.array([np.nanmean(dc.rolling_lambda(y[:, j], T_WIN)[BLOCK - N_ASSESS:])
                            for j in range(reps)])
            # K2 quantity: pooled ratio for the last window, numerators and denominators
            # summed over replicates (ratio of sums -> ratio of expectations)
            t = BLOCK - 1; idx = np.arange(t - T_WIN, t)
            pooled = np.sum(y[idx] * y[idx + 1]) / np.sum(y[idx] ** 2)
            th = theory_block(s, ib)
            lamW_last = th["Eyy"][idx].sum() / th["Ey2"][idx].sum()
            meanI = y.mean(axis=0)
            rows.append(dict(level=level, s=s, iota=ib,
                             sim_mean_lam=float(np.nanmean(lam)), sd_lam=float(np.nanstd(lam)),
                             theory_lam=theory_lambda(th),
                             high_count_limit=float(np.mean(1 + th["G"][FIRST_END - T_WIN:BLOCK - 1])),
                             pooled_last=float(pooled), theory_last=float(lamW_last),
                             sim_meanI=float(meanI.mean()), cv_meanI=float(meanI.std() / meanI.mean()),
                             theory_meanI=float(th["Ey"].mean())))
    return pd.DataFrame(rows)


A = part_a(11)
if not A.equals(part_a(11)):
    sys.exit("STOP K4: part A not reproducible")
k2 = (A.pooled_last - A.theory_last).abs().max()
if k2 > 0.005:
    sys.exit(f"STOP K2: pooled simulation differs from Theorem 2 by {k2:.4f}")
print(f"K2 passed: Theorem 2 is the ensemble limit (max difference {k2:.4f})")
A["abs_err"] = (A.sim_mean_lam - A.theory_lam).abs()
errA = A.abs_err.max()
verdict_A = "PASS" if errA <= 0.02 else "FAIL"
A.to_csv(os.path.join(DER, "s3_theory_grid.csv"), index=False)
print(A[["level", "s", "sim_mean_lam", "theory_lam", "abs_err", "high_count_limit",
         "sim_meanI", "theory_meanI"]].to_string(index=False))
print(f"P5(A): max |simulated <lambda> - theory| = {errA:.4f}  -> {verdict_A} (mark 0.02)")


# ---------------- Part B: ranking advantage ----------------
# Theory supplies each season's expected <lambda> and <I> from its (s, iota);
# the size of the season-to-season sampling noise is taken from part A
# (sd of <lambda>; coefficient of variation of <I>) at the same count level.
def part_b(seed):
    rng = np.random.default_rng(seed)
    p4 = pd.read_csv(os.path.join(DER, "s2b_sim_summary.csv"))
    rows = []
    for level in [30, 250]:
        sd_lam = float(A[A.level == level].sd_lam.mean())
        cv_I = float(A[A.level == level].cv_meanI.mean())
        ib = iota_for_level(level)
        for c in [0.5, 1.0]:
            r_lam, r_I = [], []
            for site in range(SITES):
                s = rng.uniform(S_LO, S_HI, SEASONS)
                iota = ib * lognormal_factor(c, SEASONS, rng)
                lam_e = np.array([theory_lambda(theory_block(a, b)) for a, b in zip(s, iota)])
                I_e = np.array([theory_block(a, b)["Ey"].mean() for a, b in zip(s, iota)])
                lam_p = lam_e + rng.normal(0, sd_lam, SEASONS)
                I_p = I_e * (1 + rng.normal(0, cv_I, SEASONS))
                r_lam.append(stats.spearmanr(lam_p, s)[0]); r_I.append(stats.spearmanr(I_p, s)[0])
            obs = p4[(p4.level == level) & (p4.c == c)].iloc[0]
            pred_adv = np.mean(r_lam) - np.mean(r_I)
            obs_adv = obs.rs_lam - obs.rs_meanI
            rows.append(dict(level=level, c=c, pred_rs_lam=np.mean(r_lam), pred_rs_meanI=np.mean(r_I),
                             obs_rs_lam=obs.rs_lam, obs_rs_meanI=obs.rs_meanI,
                             pred_advantage=pred_adv, obs_advantage=obs_adv))
    return pd.DataFrame(rows)


B = part_b(13)
if not B.equals(part_b(13)):
    sys.exit("STOP K4: part B not reproducible")
B["same_sign"] = np.sign(B.pred_advantage) == np.sign(B.obs_advantage)
B["abs_diff"] = (B.pred_advantage - B.obs_advantage).abs()
verdict_B = "PASS" if (B.same_sign.all() and (B.abs_diff <= 0.10).all()) else "FAIL"
B.to_csv(os.path.join(DER, "s3_theory_ranking.csv"), index=False)
print(B.to_string(index=False))
print(f"P5(B): ranking advantage -> {verdict_B} (same sign and within 0.10 in every scenario)")
verdict = "PASS" if (verdict_A == "PASS" and verdict_B == "PASS") else "FAIL"
pd.DataFrame([dict(P5A=verdict_A, P5A_max_err=errA, P5B=verdict_B,
                   P5B_max_diff=B.abs_diff.max(), P5=verdict, K2_max=k2)]).to_csv(
    os.path.join(DER, "s3_theory_verdict.csv"), index=False)
print(f"P5 verdict: {verdict}")
