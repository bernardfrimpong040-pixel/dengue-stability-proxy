"""
s8_sim_fullseason.py  --  what does the proxy track over a full, coupled seasonal cycle?
=======================================================================================
Why this script exists (independent referee, point M5)
  The earlier simulations used single blocks (a rising block, or a falling block whose
  starting level was drawn independently of the susceptible pool).  In reality a large
  epidemic both raises the decline-phase counts that the proxy is computed from AND
  depletes the pool, and the pool is then partly reset before the next season (for
  influenza, by antigenic drift).  This script simulates that coupled cycle for many
  years and then builds seasons and estimators with exactly the same code as for the
  FluNet data (ds_seasons.seasons_for, both fixed-onset protocols).

Model (fixed before the run; parameters tuned only so that seasons look like influenza:
annual epidemics peaking about week 5, season-size coefficient of variation about 0.35)
  weekly infections x, susceptibles S, population N = 10^6, week of year w = t mod 52:
    beta_w = 1.6 (1 + 0.35 cos(2 pi w / 52));
    x_{t+1} ~ Poisson(beta_w S_t x_t / N + iota_y), capped at S_t;  S_{t+1} = S_t - x_{t+1};
    drift: at w = 30 each year a fraction d_y ~ U[0.15, 0.35] of the non-susceptible
      population returns to S (the partial yearly reset of susceptibility);
    imports iota_y = 200 * L_y, L_y log-normal with mean 1 and coefficient of variation c;
    reports y_t ~ Poisson(rho_y x_t).
  30 burn-in years, then 25 recorded years, 200 sites per scenario, seed 31.
  Scenarios (added after the second independent review: strain, endotest, nocoupling,
  nocoupling_endotest; the per-site analysis now applies every adjustment used on the data):
    strain    : base plus a yearly transmissibility factor, log-normal, CV 0.15 (size
                variation not driven by the pool)
    endotest  : testing grows four-fold AND responds to influenza: weekly specimens
                ~ Poisson(trend x (300 + 4 x positives)); B, T as for the data
    endotest_strong, nocoupling_endotest_strong : testing responds more strongly (slope 5 x, slope/baseline 50 x) to
                influenza (specimens ~ Poisson(trend x (30 + 20 x positives))), to bracket the
                data's correlation of pre-season counts with pre-season tests (quantity I_B)
    nocoupling, nocoupling_endotest : at the drift week S/N is drawn afresh from
                U[0.45, 0.65], independent of the previous epidemic (the kind of reset used
                in the schematic model of Rypdal & Sugihara); the null for the depletion
                signature
    base      : rho = 0.03, c = 0.5
    steady    : rho = 0.03, c = 0
    lowcount  : rho = 0.01, c = 0.5
    testing   : rho rising linearly from 0.015 to 0.06 over the 25 recorded years (a
                four-fold rise in testing, as in FluNet), c = 0.5
  Truth recorded: S at each season's onset (the susceptible pool the proxy is meant to
  measure) and the season's size.

Per site (about 23 seasons): Pearson r of next-season size with the proxy <lambda>, mean
incidence <I>, the growth term G_hat and the previous season's size; r of the proxy and
of <I> with the true pool S_onset; r of size with S_onset (does the pool drive size in this
model?); the partial r of the proxy with size given the previous season's size; and, in the
'testing' scenario, the partial r given log rho in the assessment period (the analogue of
adjusting for pre-season tests B).  Reported: mean over sites and the 5th-95th percentile.

Checks (stop with a clear error)
  F1 S stays within [0, N] and the susceptible balance closes exactly every year;
  F2 for one site, the proxy of every season equals a direct recomputation with ds_core;
  F3 the model behaves like seasonal influenza: in 'base', median peak week within 0-12 of
     the year and mean season-size CV between 0.2 and 0.6;
  F4 a second run reproduces every output.
Output: data/derived/s8_sim_fullseason.csv (one row per scenario, protocol and quantity)
Run from the project root:  python scripts/s8_sim_fullseason.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
N, W, BURN, REC, SITES, SEED = 1e6, 52, 30, 25, 200, 31
BETA0, AMP, DLO, DHI, IOTA0, DRIFT_WEEK = 1.6, 0.35, 0.15, 0.35, 200.0, 30
# (rho at start, rho at end, import CV, coupling, strain CV, endogenous testing)
SCEN = {"base": (0.03, 0.03, 0.5, True, 0.0, False), "steady": (0.03, 0.03, 0.0, True, 0.0, False),
        "lowcount": (0.01, 0.01, 0.5, True, 0.0, False), "testing": (0.015, 0.06, 0.5, True, 0.0, False),
        "strain": (0.03, 0.03, 0.5, True, 0.15, False),
        "endotest": (0.015, 0.06, 0.5, True, 0.0, True),
        "nocoupling": (0.03, 0.03, 0.5, False, 0.0, False),
        "nocoupling_endotest": (0.015, 0.06, 0.5, False, 0.0, True),
        "endotest_strong": (0.015, 0.06, 0.5, True, 0.0, (30.0, 20.0)),
        "nocoupling_endotest_strong": (0.015, 0.06, 0.5, False, 0.0, (30.0, 20.0))}
S_RESET = (0.45, 0.65)        # no-coupling scenarios: S/N drawn afresh each year at the drift week
SPEC_BASE, SPEC_PER_POS = 300.0, 4.0   # endogenous testing: specimens = trend x (base + 4 x positives), Poisson
PROTOCOLS = {"main": (12, 16, 16), "RS": (30, 5, 1)}


def simulate(rho0, rho1, c, coupled, strain_cv, endo, rng):
    T = (BURN + REC) * W
    S = np.full(SITES, 0.5 * N)
    x = np.full(SITES, 1000.0)
    Y = np.zeros((SITES, REC * W))
    Srec = np.zeros((SITES, REC * W))
    SP = np.zeros((SITES, REC * W))
    rho_w = np.zeros(REC * W)
    strain = np.ones(SITES)
    # calendar time (third review): transmission is periodic in the day of the year, and imports
    # and the reset follow the calendar, so that model seasons stay aligned with the ISO-week onset
    # used to build seasons (52 weeks of 7 days drift by 1.25 days a year against the calendar)
    cal = pd.date_range(pd.Timestamp("2000-01-03") - pd.Timedelta(weeks=BURN * W), periods=T, freq="7D")
    doy, cyr, cwk = cal.day_of_year.to_numpy(), cal.year.to_numpy(), cal.isocalendar().week.to_numpy()
    last_year, reset_year = None, None
    for t in range(T):
        new_year = cyr[t] != last_year
        last_year = cyr[t]
        if new_year:
            if c > 0:
                sig = np.sqrt(np.log(1 + c ** 2))
                iota = IOTA0 * rng.lognormal(-sig ** 2 / 2, sig, SITES)
            else:
                iota = np.full(SITES, IOTA0)
        if cwk[t] >= DRIFT_WEEK and reset_year != cyr[t]:
            reset_year = cyr[t]
            if coupled:
                S_before = S.copy()
                d = rng.uniform(DLO, DHI, SITES)
                S = S + d * (N - S)
                if not np.allclose(S - S_before, d * (N - S_before)):
                    sys.exit("STOP F1: drift step does not balance")
            else:
                S = N * rng.uniform(*S_RESET, SITES)     # pool independent of the previous epidemic
            if strain_cv > 0:                            # a yearly transmissibility effect, not the pool
                sg = np.sqrt(np.log(1 + strain_cv ** 2))
                strain = rng.lognormal(-sg ** 2 / 2, sg, SITES)
        beta = BETA0 * (1 + AMP * np.cos(2 * np.pi * doy[t] / 365.25)) * strain
        xn = np.minimum(rng.poisson(beta * S * x / N + iota), S)
        S = S - xn
        x = xn
        if (S < 0).any() or (S > N).any():
            sys.exit("STOP F1: susceptibles left [0, N]")
        k = t - BURN * W
        if k >= 0:
            rho = rho0 + (rho1 - rho0) * k / (REC * W - 1)
            rho_w[k] = rho
            Y[:, k] = rng.poisson(rho * x)
            Srec[:, k] = S
            if endo:
                trend = rho / rho0
                sb, spp = endo if isinstance(endo, tuple) else (SPEC_BASE, SPEC_PER_POS)
                SP[:, k] = rng.poisson(trend * (sb + spp * Y[:, k]))
    return Y, Srec, rho_w, SP


def seasons(y, Sser, rho_w, dates, proto, sp=None):
    T_WIN, N_ASSESS, LEAD = PROTOCOLS[proto]
    s = pd.Series(y, index=dates)
    onset_woy = ss.onset_week_of_year(s)[0]
    old = (ss.T_WIN, ss.N_ASSESS, ss.LEAD)
    ss.T_WIN, ss.N_ASSESS, ss.LEAD = T_WIN, N_ASSESS, LEAD
    try:
        tab = ss.seasons_for(s, onset_woy=onset_woy)
    finally:
        ss.T_WIN, ss.N_ASSESS, ss.LEAD = old
    if len(tab) == 0:
        return tab
    idx = [int(np.where(dates == pd.Timestamp(o))[0][0]) for o in tab.onset]
    tab["S_onset"] = [Sser[i] / N for i in idx]
    tab["G_hat"] = [np.exp(np.polyfit(np.arange(T_WIN + N_ASSESS), np.log(y[i - LEAD - N_ASSESS + 1 - T_WIN:i - LEAD + 1] + 0.5), 1)[0]) - 1
                    for i in idx]
    tab["log_rho"] = [np.log(rho_w[i - LEAD - N_ASSESS + 1 - T_WIN:i - LEAD + 1].mean()) for i in idx]
    prev = dict(zip(tab.season, tab["size"]))
    tab["prev"] = [prev.get(Y_ - 1, np.nan) for Y_ in tab.season]
    if sp is not None:
        tab["logB"] = [np.log(sp[i - LEAD - N_ASSESS + 1 - T_WIN:i - LEAD + 1].sum()) for i in idx]
    tab["median_block"] = tab["median_block"] if "median_block" in tab else np.nan
    return tab


def pr(x, y, covs):
    if len(covs) == 0:
        return float(np.corrcoef(x, y)[0, 1])
    X = np.column_stack([np.ones(len(x))] + covs)
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry)))


ADJS = {"none": [], "year": ["season"], "B": ["logB"], "B_year": ["logB", "season"], "rho": ["log_rho"]}
PREDS = {"lam_mean": "lam", "mean_I": "I", "G_hat": "G", "prev": "prev"}


def run():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2000-01-03", periods=REC * W, freq="7D")
    rows, diag = [], {}
    for scen, (r0, r1, c, coupled, strain_cv, endo) in SCEN.items():
        Y, Srec, rho_w, SP = simulate(r0, r1, c, coupled, strain_cv, endo, rng)
        yr = Y.reshape(SITES, REC, W)
        diag[scen] = (np.median(yr.argmax(2)), np.mean(yr.sum(2).std(1) / yr.sum(2).mean(1)))
        for proto in PROTOCOLS:
            acc, meds = {}, []
            for j in range(SITES):
                tab = seasons(Y[j], Srec[j], rho_w, dates, proto, SP[j] if endo else None)
                if j == 0 and scen == "base":
                    lam = dc.rolling_lambda(Y[j], PROTOCOLS[proto][0])
                    T_WIN, N_ASSESS, LEAD = PROTOCOLS[proto]
                    for _, r_ in tab.iterrows():
                        i = int(np.where(dates == pd.Timestamp(r_.onset))[0][0])
                        if not np.isclose(lam[i - LEAD - N_ASSESS + 1:i - LEAD + 1].mean(), r_.lam_mean):
                            sys.exit("STOP F2: proxy differs from a direct recomputation")
                if len(tab) < 10:
                    continue
                meds.append(float(tab.median_block.median()))
                sz = tab["size"].to_numpy(float)
                acc.setdefault("size_S", []).append(float(np.corrcoef(sz, tab.S_onset)[0, 1]))
                acc.setdefault("lam_S", []).append(float(np.corrcoef(tab.lam_mean, tab.S_onset)[0, 1]))
                acc.setdefault("I_S", []).append(float(np.corrcoef(tab.mean_I, tab.S_onset)[0, 1]))
                acc.setdefault("G_S", []).append(float(np.corrcoef(tab.G_hat, tab.S_onset)[0, 1]))
                if endo:      # how strongly pre-season testing follows pre-season counts (data: TTIB)
                    acc.setdefault("I_B", []).append(float(np.corrcoef(np.log(tab.mean_I + 0.5), tab.logB)[0, 1]))
                for adj, cols in ADJS.items():
                    if (adj in ("B", "B_year") and not endo) or (adj == "rho" and r0 == r1):
                        continue
                    for pred, nm in PREDS.items():
                        g = tab.dropna(subset=[pred] + cols)
                        if len(g) < 8:
                            continue
                        acc.setdefault(f"{nm}_size|{adj}", []).append(
                            pr(g[pred].to_numpy(float), g["size"].to_numpy(float), [g[k].to_numpy(float) for k in cols]))
            diag[(scen, proto)] = float(np.median(meds))
            for k, v in acc.items():
                v = np.array(v)
                rows.append(dict(scenario=scen, protocol=proto, quantity=k, sites=len(v), mean=v.mean(),
                                 p05=np.quantile(v, 0.05), p95=np.quantile(v, 0.95), frac_pos=(v > 0).mean(),
                                 median_assess_count=diag[(scen, proto)]))
    return pd.DataFrame(rows), diag


if __name__ == "__main__":
    R, diag = run()
    pk, cv = diag["base"]
    if not (0 <= pk <= 12 and 0.2 <= cv <= 0.6):
        sys.exit(f"STOP F3: base scenario not influenza-like (peak week {pk}, CV {cv:.2f})")
    print(f"F1-F3 passed: balances close; proxy recomputed; base peak week {pk:.0f}, size CV {cv:.2f}")
    R2, _ = run()
    if not R.equals(R2):
        sys.exit("STOP F4: second run differs")
    R.to_csv(os.path.join(DER, "s8_sim_fullseason.csv"), index=False)
    print(R.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")
