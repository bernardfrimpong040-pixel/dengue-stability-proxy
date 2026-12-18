"""
s12_matched_sensitivity.py  --  is the matched-simulation verdict an artefact of a too-tight
                                link between testing and counts?  (fourth review, major point 2)
=============================================================================================
Why this script exists
  In the matched simulation (s11_matched_sim.py) the reporting fraction follows each country's
  testing trajectory one for one, rho_t = rho_c exp(L_c), and weekly specimens respond to
  incidence, Poisson(exp(L_c) (300 + 4 y_t)).  The fourth review noted that the testing-artefact
  model then overstates the raw correlation of mean incidence with season size (0.76 against
  0.36 in the data, original protocol), so the simulated counts follow testing more closely than
  the real ones.  That link sets how much real signal an adjustment for testing removes.  If it is
  too tight in the model, the model may understate what a real effect keeps after adjustment, or
  overstate it.  This script asks whether the coupled model still lies above the data when the
  link is loosened until the models reproduce the data's raw association of mean incidence.

Design (rules fixed before the first run)
  Two loosenings, each applied to all three scenarios of s11 (coupled, uncoupled, artefact):
  (1) Partial pass-through of testing into reporting: rho_t = rho_c exp(alpha L_c), alpha in
      {1, 0.75, 0.5, 0.25, 0}.  alpha = 1 is s11.  Specimens still follow exp(L_c), so B carries
      the country's testing history exactly as before.  In a pilot (40 replicate panels per
      value) we choose, per protocol, the alpha whose ARTEFACT model's mean raw correlation of
      mean incidence with size is closest to the data's ("tuned to the artefact"), and the alpha
      whose COUPLED model's is closest ("tuned to the coupled model").  Each is then run with 200
      replicate panels.
  (2) Weaker incidence-driven testing: specimens Poisson(exp(L_c) (300 + 1 y_t)) instead of
      (300 + 4 y_t), with alpha = 1; 200 replicate panels.
  Everything else (countries, season years, count calibration, timing spread, pooling) is
  exactly s11's: the functions are imported from s11_matched_sim.py and only the simulator is
  replaced.  The count calibration (rho_c) is redone for each alpha, as in s11.
  Reading rule: the conclusion of s11 survives if, in every variant, the data's proxy given B
  (the primary adjustment) and given B and year lies at or below the 5th percentile of the
  coupled model (one-sided p <= 0.05); otherwise we report which variant breaks it.

Checks (stop with a clear error)
  Q1 with alpha = 1 and coefficient 4 the replacement simulator reproduces s11.simulate exactly;
  Q2 the data's pooled values equal those of s11_matched_summary.csv;
  Q3 the count calibration of each variant is within 25 % of the data's (median country);
  Q4 the susceptible balance is checked inside the simulator (as s11, M3).
Outputs: data/derived/s12_matched_pilot.csv, s12_matched_sensitivity.csv
Run from the project root:  python scripts/s12_matched_sensitivity.py   (about 15 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11_matched_sim as s11

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
R_PILOT = int(os.environ.get("S12_RPILOT", 40))
R_FINAL = int(os.environ.get("S12_R", 200))
ALPHAS = [1.0, 0.75, 0.5, 0.25, 0.0]
SEED = 1201
ORIGINAL_SIMULATE = s11.simulate


def make_simulator(alpha, coef):
    """s11.simulate with reporting rho_c exp(alpha L) and specimens exp(L)(300 + coef y).

    The code is s11.simulate line for line; only the two marked lines differ."""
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
                sys.exit("STOP Q4: susceptibles left [0, N]")
            if rec[t]:
                j = min(yr[t] - y0, Lmat.shape[1] - 1)
                tr = np.exp(Lmat[:, j])
                Y[:, k] = rng.poisson(rho_c * tr ** alpha * x)            # changed: tr ** alpha
                SP[:, k] = rng.poisson(tr * (300 + coef * Y[:, k]))       # changed: coef
                k += 1
        return Y, SP, dates[rec], y0
    return simulate


def calibrate(proto, panel):
    _, cnt, _ = s11.run_panel(proto, panel, "coupled", 3, 0.0, np.random.default_rng(s11.SEED + 1))
    scale = {c: 0.03 * panel[c]["count"] / cnt[c] for c in panel}
    _, cnt2, _ = s11.run_panel(proto, panel, "coupled", 3, SDPHI[proto], np.random.default_rng(s11.SEED + 3), scale)
    ratio = np.median([cnt2[c] / panel[c]["count"] for c in panel if np.isfinite(cnt2[c])])
    if not 0.75 <= ratio <= 1.25:
        sys.exit(f"STOP Q3: {proto}: calibrated counts off by a factor {ratio:.2f}")
    return scale, float(ratio)


def summarise(rows, dat):
    Rr = pd.DataFrame([dict(predictor=p_, adjust=a_, r=res[(p_, a_)][0]) for res in rows for (p_, a_) in res])
    out = []
    for (pred, adj), g in Rr.groupby(["predictor", "adjust"]):
        dv = dat[(pred, adj)][0]
        out.append(dict(predictor=pred, adjust=adj, data=dv, sim_mean=g.r.mean(), sim_lo=g.r.quantile(0.025),
                        sim_hi=g.r.quantile(0.975), sim_p05=g.r.quantile(0.05), p_low=float(np.mean(g.r <= dv))))
    return out


# ---------------------------------------------------------------- Q1: exact reproduction of s11
d, panel = s11.data_panel("RS")
cs = sorted(panel)[:3]
sub = {c: panel[c] for c in cs}
Lm = np.array([np.r_[sub[c]["L"], np.full(25 - len(sub[c]["L"]), sub[c]["L"][-1])] for c in cs])
a = ORIGINAL_SIMULATE(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
b = make_simulator(1.0, 4)(np.full(3, 0.03), Lm, 25, "coupled", 4.0, np.random.default_rng(5))
if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
    sys.exit("STOP Q1: the replacement simulator does not reproduce s11.simulate")
print("Q1 passed: alpha = 1, coefficient 4 reproduces s11.simulate exactly")

CAL = pd.read_csv(os.path.join(DER, "s11_matched_calibration.csv")).set_index("protocol")
SDPHI = {p: float(CAL.loc[p, "sd_phi"]) for p in ["RS", "main"]}
MS = pd.read_csv(os.path.join(DER, "s11_matched_summary.csv"))
rng = np.random.default_rng(SEED)
pilot, final = [], []
for proto in ["RS", "main"]:
    d, panel = s11.data_panel(proto)
    dat = s11.pooled_from_tables([g for _, g in d.groupby("country")])
    for (pred, adj), (r, k) in dat.items():
        ref = MS[(MS.protocol == proto) & (MS.scenario == "coupled") & (MS.predictor == pred) & (MS.adjust == adj)]
        if len(ref) != 1 or abs(ref.data.iloc[0] - r) > 1e-9:
            sys.exit(f"STOP Q2: {proto} {pred} {adj}")
    data_I = dat[("mean_I", "none")][0]
    # ---- pilot over alpha
    scales = {}
    for al in ALPHAS:
        s11.simulate = make_simulator(al, 4)
        scales[al], ratio = calibrate(proto, panel)
        for scen in ["artefact", "coupled"]:
            rows, _, _ = s11.run_panel(proto, panel, scen, R_PILOT, SDPHI[proto], rng, scales[al])
            for row in summarise(rows, dat):
                pilot.append(dict(protocol=proto, alpha=al, scenario=scen, count_ratio=ratio, **row))
        print(f"pilot {proto} alpha {al} done", flush=True)
    P = pd.DataFrame(pilot)
    P = P[(P.protocol == proto) & (P.predictor == "mean_I") & (P.adjust == "none")]
    a_art = float(P[P.scenario == "artefact"].assign(dd=lambda q: (q.sim_mean - data_I).abs()).sort_values("dd").alpha.iloc[0])
    a_cpl = float(P[P.scenario == "coupled"].assign(dd=lambda q: (q.sim_mean - data_I).abs()).sort_values("dd").alpha.iloc[0])
    variants = [("tuned_artefact", a_art, 4, ["coupled", "uncoupled", "artefact"])]
    if a_cpl != a_art:
        variants.append(("tuned_coupled", a_cpl, 4, ["coupled", "uncoupled", "artefact"]))
    variants.append(("weak_testing", 1.0, 1, ["coupled", "uncoupled", "artefact"]))
    for name, al, coef, scens in variants:
        s11.simulate = make_simulator(al, coef)
        scale, ratio = calibrate(proto, panel)
        for scen in scens:
            rows, _, _ = s11.run_panel(proto, panel, scen, R_FINAL, SDPHI[proto], rng, scale)
            for row in summarise(rows, dat):
                final.append(dict(protocol=proto, variant=name, alpha=al, coef=coef, scenario=scen,
                                  count_ratio=ratio, data_mean_I_raw=data_I, **row))
            print(f"final {proto} {name} {scen} done", flush=True)
    # save after each protocol, so that an interrupted run keeps what it has finished
    pd.DataFrame(pilot).to_csv(os.path.join(DER, "s12_matched_pilot.csv"), index=False)
    pd.DataFrame(final).to_csv(os.path.join(DER, "s12_matched_sensitivity.csv"), index=False)
s11.simulate = ORIGINAL_SIMULATE
pd.DataFrame(pilot).to_csv(os.path.join(DER, "s12_matched_pilot.csv"), index=False)
F = pd.DataFrame(final)
F.to_csv(os.path.join(DER, "s12_matched_sensitivity.csv"), index=False)
show = F[(F.predictor == "lam_mean") & F.adjust.isin(["B", "B_year"]) | ((F.predictor == "mean_I") & (F.adjust == "none"))]
print(show.round(3).to_string(index=False))
cp = F[(F.scenario == "coupled") & (F.predictor == "lam_mean") & F.adjust.isin(["B", "B_year"])]
print("Reading rule:", "SURVIVES" if (cp.p_low <= 0.05).all() else
      "BROKEN in " + ", ".join(f"{r.protocol}/{r.variant}/{r.adjust} (p {r.p_low:.3f})" for r in cp.itertuples() if r.p_low > 0.05))
print("ALL CHECKS PASSED")
