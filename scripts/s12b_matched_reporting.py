"""
s12b_matched_reporting.py  --  does the matched-simulation verdict survive noisier reporting?
==============================================================================================
Why this script exists
  The Discussion names two features that the matched models leave out and that could blur the
  link between the susceptible pool and the pre-season counts: overdispersed reporting, and
  ascertainment that changes within a season.  A referee can fairly ask whether a real effect of
  the pool would still survive the testing adjustment if the models had them.  This script adds
  each to the matched simulation of s11_matched_sim.py and repeats the comparison.

Design (rules fixed before the first run)
  Everything is as in s11_matched_sim.py (countries, season years, count calibration, timing
  spread, testing trajectory, pooling) except the report step:
  (1) overdispersed: reports are negative binomial with mean rho_t x_t and size theta = 5
      (variance mean + mean^2/5), the value used in Remark 1 of the supplement;
  (2) drifting ascertainment: reports are Poisson with mean rho_t x_t exp(eta_w), where eta_w is
      a stationary AR(1) process in weeks with autocorrelation 0.9 and standard deviation 0.3
      (reporting drifts by about +-30 % over a few weeks, independently of testing and incidence).
  Scenarios coupled, uncoupled and artefact; 200 replicate panels each; the count calibration
  (rho_c) is redone for each variant.
  Reading rule: the conclusion of s11 survives if, in both variants and both protocols, the
  data's proxy given B, and given B and year, lies at or below the 5th percentile of the coupled
  model (one-sided p <= 0.05).

Checks (stop with a clear error)
  R1 with theta = infinity and eta = 0 the replacement simulator reproduces s11.simulate exactly;
  R2 the data's pooled values equal those of s11_matched_summary.csv;
  R3 the count calibration of each variant is within 25 % of the data's (median country);
  R4 susceptibles stay in [0, N].
Output: data/derived/s12b_matched_reporting.csv (saved after each protocol)
Run from the project root:  python scripts/s12b_matched_reporting.py   (about 20 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11_matched_sim as s11

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
R_FINAL = int(os.environ.get("S12B_R", 200))
SEED = 1301
THETA, AR, SD_ETA = 5.0, 0.9, 0.3
ORIGINAL_SIMULATE = s11.simulate


def make_simulator(theta=None, sd_eta=0.0):
    """s11.simulate with negative-binomial reports (size theta) or AR(1) ascertainment drift.

    The code is s11.simulate line for line; only the marked report lines differ."""
    def simulate(rho_c, Lmat, n_years, scen, sd_phi, rng):
        sites = len(rho_c)
        dates = pd.date_range(s11.START, periods=(s11.BURN + n_years) * 52 + 26, freq="7D")
        doy, yr, wk = dates.day_of_year.to_numpy(), dates.year.to_numpy(), dates.isocalendar().week.to_numpy()
        y0 = yr[0] + s11.BURN
        S = np.full(sites, 0.5 * s11.N)
        x = np.full(sites, 1000.0)
        rec = yr >= y0
        Y = np.zeros((sites, rec.sum())); SP = np.zeros((sites, rec.sum()))
        phi = np.zeros(sites)
        iota = np.full(sites, s11.IOTA0)
        sig = np.sqrt(np.log(1 + s11.IOTA_CV ** 2))
        eta = np.zeros(sites)
        last_year, reset_year, k = None, None, 0
        for t in range(len(dates)):
            if yr[t] != last_year:
                last_year = yr[t]
                iota = s11.IOTA0 * rng.lognormal(-sig ** 2 / 2, sig, sites)
            if wk[t] >= 30 and reset_year != yr[t]:
                reset_year = yr[t]
                if scen == "coupled":
                    S = S + rng.uniform(s11.DLO, s11.DHI, sites) * (s11.N - S)
                elif scen == "uncoupled":
                    S = s11.N * rng.uniform(0.45, 0.65, sites)
                else:
                    S = np.full(sites, 0.55 * s11.N)
                phi = rng.normal(0, sd_phi, sites) if sd_phi > 0 else np.zeros(sites)
            beta = s11.BETA0 * (1 + s11.AMP * np.cos(2 * np.pi * (doy[t] / 365.25 - phi / 52.18)))
            xn = np.minimum(rng.poisson(beta * S * x / s11.N + iota), S)
            S = S - xn
            x = xn
            if (S < 0).any() or (S > s11.N).any():
                sys.exit("STOP R4: susceptibles left [0, N]")
            if rec[t]:
                j = min(yr[t] - y0, Lmat.shape[1] - 1)
                tr = np.exp(Lmat[:, j])
                mean = rho_c * tr * x
                if sd_eta > 0:                                            # changed: AR(1) drift
                    eta = AR * eta + np.sqrt(1 - AR ** 2) * rng.normal(0, sd_eta, sites)
                    mean = mean * np.exp(eta - sd_eta ** 2 / 2)
                if theta is None:
                    Y[:, k] = rng.poisson(mean)
                else:                                                     # changed: negative binomial
                    Y[:, k] = rng.negative_binomial(theta, theta / (theta + np.maximum(mean, 1e-12)))
                SP[:, k] = rng.poisson(tr * (300 + 4 * Y[:, k]))
                k += 1
        return Y, SP, dates[rec], y0
    return simulate


def calibrate(proto, panel, sdphi):
    _, cnt, _ = s11.run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(s11.SEED + 1))
    scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
    _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, sdphi, np.random.default_rng(s11.SEED + 3), scale)
    ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    if not 0.75 <= ratio <= 1.25:
        sys.exit(f"STOP R3: {proto}: calibrated counts off by a factor {ratio:.2f}")
    return scale, float(ratio)


# R1: exact reproduction of s11 when both changes are switched off
d, panel = s11.data_panel("RS")
cs = sorted(panel)[:3]
Lm = np.array([np.r_[panel[c]["L"], np.full(25 - len(panel[c]["L"]), panel[c]["L"][-1])] for c in cs])
a = ORIGINAL_SIMULATE(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
b = make_simulator()(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
    sys.exit("STOP R1: the replacement simulator does not reproduce s11.simulate")
print("R1 passed", flush=True)

CAL = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv")).set_index("protocol")
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
VARIANTS = {"overdispersed": dict(theta=THETA), "drifting": dict(sd_eta=SD_ETA)}
rng = np.random.default_rng(SEED)
out = []
for proto in ["RS", "main"]:
    sdphi = float(CAL.loc[proto, "sd_phi"])
    d, panel = s11.data_panel(proto)
    dat = s11.pooled_from_tables([g for _, g in d.groupby("country")])
    for (pred, adj), (r, k) in dat.items():
        ref = MS[(MS.protocol == proto) & (MS.scenario == "coupled") & (MS.predictor == pred) & (MS.adjust == adj)]
        if len(ref) != 1 or abs(ref.data.iloc[0] - r) > 1e-9:
            sys.exit(f"STOP R2: {proto} {pred} {adj}")
    for name, kw in VARIANTS.items():
        s11.simulate = make_simulator(**kw)
        scale, ratio = calibrate(proto, panel, sdphi)
        for scen in ["coupled", "uncoupled", "artefact"]:
            rows, _, _ = s11.run_panel(proto, panel, scen, R_FINAL, sdphi, rng, scale)
            Rr = pd.DataFrame([dict(predictor=p_, adjust=a_, r=res[(p_, a_)][0]) for res in rows for (p_, a_) in res])
            for (pred, adj), g in Rr.groupby(["predictor", "adjust"]):
                dv = dat[(pred, adj)][0]
                out.append(dict(protocol=proto, variant=name, scenario=scen, count_ratio=ratio, predictor=pred,
                                adjust=adj, data=dv, sim_mean=g.r.mean(), sim_lo=g.r.quantile(0.025),
                                sim_hi=g.r.quantile(0.975), p_low=float(np.mean(g.r <= dv))))
            print(f"{proto} {name} {scen} done", flush=True)
    pd.DataFrame(out).to_csv(os.path.join(DER, "s12b_matched_reporting.csv"), index=False)
s11.simulate = ORIGINAL_SIMULATE
F = pd.DataFrame(out)
cp = F[(F.scenario == "coupled") & (F.predictor == "lam_mean") & F.adjust.isin(["B", "B_year"])]
print(F[(F.predictor == "lam_mean") & F.adjust.isin(["B", "B_year"])].round(3).to_string(index=False))
print("Reading rule:", "SURVIVES" if (cp.p_low <= 0.05).all() else
      "BROKEN in " + ", ".join(f"{r.protocol}/{r.variant}/{r.adjust} (p {r.p_low:.3f})" for r in cp.itertuples() if r.p_low > 0.05))
print("ALL CHECKS PASSED")
