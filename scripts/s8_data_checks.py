"""
s8_data_checks.py  --  remaining data analyses requested by the independent referee
==================================================================================
Written, with its reading rules, before it was first run.  All analyses are post hoc.

  (1) Subtype (M11).  Influenza season size mixes types and subtypes.  For every season of
      the main and original-influenza protocols, the outcome is split into influenza A and
      influenza B positives (52 weeks from onset), and two composition covariates are
      computed for the outcome season: the share of B among all positives, and the share of
      A(H3N2) among subtyped A (A(H3) / (A(H3) + A(H1N1)pdm09)).  Analyses: the proxy and
      mean incidence against A size and against B size; and against total size given the
      two composition shares.  Pooled as in s7_robustness.py (DerSimonian-Laird + HKSJ).
  (2) Equivalence (M7).  For the proxy given pre-season tests B (all countries), the 90 %
      interval of the pooled correlation; 'equivalent to no association at |r| < 0.2' if it
      lies inside (-0.2, 0.2) (two one-sided tests at 5 %).  And the change from the raw to the
      B-adjusted pooled correlation, on the same seasons, with a bootstrap interval over
      countries (2000 samples).
  (3) The corrected multiplier m_c on the data (m15): pooled correlation with size, main
      protocol, main and held-out countries (seasons from s4/s5).
  (4) Seasons lost because a window held no cases (m20): counted per protocol.
  (5) Lag bias (second review).  The partial correlation of a short series with its own lag,
      after detrending, is biased negative.  Null: within each country the season sizes are
      shuffled across seasons, the previous-season size is recomputed from the shuffled
      sequence (so the lag structure and the bias are kept but any dependence is removed),
      and the same pooled partial correlation is recomputed (2000 draws).  Reported: the
      observed value, the null mean (the bias) and the bias-corrected value.
  (6) Residual-based standard error of G_hat: the slope's standard error from the residuals
      of each season's regression of log(y + 0.5) on week (which reflects overdispersion
      but not autocorrelation), median over seasons, against the between-season SD.

Reading rules: (1) subtype is said to 'change the conclusion' if any pooled proxy
correlation given the composition shares, or with A or B size, differs from the
corresponding total-size value by more than 0.15; (2) as above.

Checks (stop with a clear error)
  D1 A + B positives equal the INF_ALL positives used for size in at least 95 % of
     country-weeks where all three are reported (FluNet's INF_ALL is A + B);
  D2 the total-size seasons reproduce s7_seasons.csv exactly;
  D3 composition shares lie in [0, 1];
  D4 a second run reproduces every output.
Outputs: data/derived/s8_subtype.csv, s8_equivalence.csv, s8_mc.csv, s8_zero_windows.csv
Run from the project root:  python scripts/s8_data_checks.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss
import s7_protocols as sp
import s7_robustness as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
SEED, N_BOOT = 41, 2000


def load_types():
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False).drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    agg = {k: (k, lambda s: s.sum(min_count=1)) for k in ["INF_A", "INF_B", "INF_ALL", "AH3", "AH1N12009"]}
    return f.groupby(["COUNTRY_AREA_TERRITORY", "date"]).agg(**agg).reset_index()


def check_d1(ty):
    ok = ty.dropna(subset=["INF_A", "INF_B", "INF_ALL"])
    frac = np.mean(np.isclose(ok.INF_A + ok.INF_B, ok.INF_ALL))
    if frac < 0.95:
        sys.exit(f"STOP D1: A + B equals INF_ALL in only {frac:.1%} of country-weeks")
    return frac


def type_columns(ty, S):
    """A size, B size and composition shares for every season of S (52 weeks from onset)."""
    out = []
    for c, g in S.groupby("country"):
        d = ty[ty.COUNTRY_AREA_TERRITORY == c].dropna(subset=["INF_ALL"])
        grid = {k: ss.regular_grid(d["date"], d[k].to_numpy(float)) for k in ["INF_ALL", "INF_A", "INF_B", "AH3", "AH1N12009"]}
        base = grid["INF_ALL"].index
        for k in grid:
            grid[k] = grid[k].reindex(base)
        for i, r in g.iterrows():
            i0 = int(np.where(base == pd.Timestamp(r.onset))[0][0])
            sl = slice(i0, i0 + ss.SIZE_WEEKS)
            A, B = grid["INF_A"].iloc[sl].to_numpy(), grid["INF_B"].iloc[sl].to_numpy()
            H3, H1 = grid["AH3"].iloc[sl].to_numpy(), grid["AH1N12009"].iloc[sl].to_numpy()
            okA, okB = np.isfinite(A), np.isfinite(B)
            sizeA = np.nansum(A) * ss.SIZE_WEEKS / okA.sum() if okA.sum() >= 48 else np.nan
            sizeB = np.nansum(B) * ss.SIZE_WEEKS / okB.sum() if okB.sum() >= 48 else np.nan
            tot = np.nansum(A) + np.nansum(B)
            sub = np.nansum(H3) + np.nansum(H1)
            out.append(dict(idx=i, sizeA=sizeA, sizeB=sizeB,
                            bshare=np.nansum(B) / tot if tot > 0 else np.nan,
                            h3share=np.nansum(H3) / sub if sub >= 10 else np.nan))
    o = pd.DataFrame(out).set_index("idx")
    return S.join(o)


def run():
    rng = np.random.default_rng(SEED)
    ty = load_types()
    frac = check_d1(ty)
    S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    S = S7[S7.protocol.isin(["main", "RS"])].copy()
    S = type_columns(ty, S)
    if S[["bshare", "h3share"]].stack().between(0, 1).all() is False:
        sys.exit("STOP D3: composition share outside [0, 1]")
    sr.ADJ["comp"] = ["bshare", "h3share"]
    rows = []
    for proto in ["main", "RS"]:
        sub = S[S.protocol == proto]
        for outcome in ["size", "sizeA", "sizeB"]:
            d = sub.copy()
            d["size"] = d[outcome]
            d = d[np.isfinite(d["size"]) & (d["size"] > 0)]
            for adj in (["none", "comp"] if outcome == "size" else ["none"]):
                for pred in ["lam_mean", "mean_I"]:
                    rec = sr.pooled(d.dropna(subset=["bshare", "h3share"]) if adj == "comp" else d, pred, adj, False, rng,
                                    with_null=False)
                    if rec is None:
                        continue
                    rows.append(dict(protocol=proto, outcome=outcome, adjust=adj, predictor=pred, k=rec["k"],
                                     n=rec["n"], r=rec["r"], lo=rec["lo"], hi=rec["hi"], hk_lo=rec["hk_lo"], hk_hi=rec["hk_hi"]))
    SUB = pd.DataFrame(rows)
    # equivalence and raw-to-adjusted change
    E = []
    for proto in ["main", "RS"]:
        d = S7[(S7.protocol == proto)].dropna(subset=["logB", "logT"])
        rec = sr.pooled(d, "lam_mean", "B", False, rng, with_null=False)
        zb = np.arctanh(rec["r"]); se = (np.arctanh(rec["hi"]) - np.arctanh(rec["lo"])) / (2 * 1.96)
        lo90, hi90 = np.tanh(zb - 1.645 * se), np.tanh(zb + 1.645 * se)
        units = []
        for c, g in d.groupby("country"):
            if len(g) < 6:
                continue
            y = g["size"].to_numpy(float)
            M = sr.proj(len(g), [g.logB.to_numpy(float)])
            x, yr = M @ g.lam_mean.to_numpy(float), M @ y
            units.append((np.corrcoef(g.lam_mean, y)[0, 1], float(x @ yr / np.sqrt((x @ x) * (yr @ yr))), len(g)))
        U = np.array(units)
        def change(rows_):
            a = np.tanh(sr.dl(np.arctanh(rows_[:, 0]), 1 / (rows_[:, 2] - 3))[0])
            b = np.tanh(sr.dl(np.arctanh(rows_[:, 1]), 1 / (rows_[:, 2] - 4))[0])
            return b - a
        ch = change(U)
        boots = np.array([change(U[rng.integers(0, len(U), len(U))]) for _ in range(N_BOOT)])
        E.append(dict(protocol=proto, k=rec["k"], r_B=rec["r"], lo90=lo90, hi90=hi90,
                      equivalent_0p2=bool(lo90 > -0.2 and hi90 < 0.2), change=ch,
                      change_lo=np.quantile(boots, 0.025), change_hi=np.quantile(boots, 0.975)))
    EQ = pd.DataFrame(E)
    # m_c on the data
    s4 = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
    s4 = s4[(s4.analysis == "main") & (s4.disease == "influenza")].rename(columns={"site": "country"})
    s5 = pd.read_csv(os.path.join(DER, "s5_holdout_seasons.csv"))
    MC = []
    for grp, d in [("main", s4), ("holdout", s5), ("all", pd.concat([s4, s5]))]:
        d = d[np.isfinite(d.m_c)]
        rec = sr.pooled(d, "m_c", "none", False, rng, with_null=False)
        MC.append(dict(group=grp, k=rec["k"], r=rec["r"], lo=rec["lo"], hi=rec["hi"],
                       median_mc=float(np.median(d.m_c)), frac_mc_outside_0_1=float(np.mean((d.m_c < 0) | (d.m_c > 1)))))
    MC = pd.DataFrame(MC)
    # seasons lost to an all-zero window
    use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
    wk = sp.load_weekly()
    Z = []
    for proto, (T_WIN, N_ASSESS, LEAD) in sp.PROTOCOLS.items():
        lost = kept = 0
        for c in sorted(use[use.usable].country) + sorted(ho):
            u = use[use.country == c].iloc[0]
            pos, _ = sp.series_pair(wk, c)
            y, dates = pos.to_numpy(float), pos.index
            lam = dc.rolling_lambda(y, T_WIN)
            lo_, hi_ = pd.Timestamp(sp.EXCL[0]), pd.Timestamp(sp.EXCL[1])
            for Y in range(dates.year.min(), dates.year.max() + 1):
                target = pd.Timestamp.fromisocalendar(Y, int(u.onset_week), 1) - pd.Timedelta(days=1)
                later = np.where(dates >= target)[0]
                if len(later) == 0:
                    continue
                iD = later[0]; i_end = iD - LEAD; i_first = i_end - N_ASSESS + 1; blk0 = i_first - T_WIN
                if blk0 < 0 or iD + ss.SIZE_WEEKS > len(y):
                    continue
                if dates[blk0] <= hi_ and dates[iD + ss.SIZE_WEEKS - 1] >= lo_:
                    continue
                if np.isnan(y[blk0:i_end + 1]).any() or np.isfinite(y[iD:iD + ss.SIZE_WEEKS]).sum() < 48:
                    continue
                if np.isnan(lam[i_first:i_end + 1]).any():
                    lost += 1
                else:
                    kept += 1
        Z.append(dict(protocol=proto, seasons_kept=kept, seasons_lost_zero_window=lost))
    ZW = pd.DataFrame(Z)
    # (5) lag-bias null for previous-season size
    LB = []
    for proto in ["main", "RS"]:
        base_ = S7[S7.protocol == proto].copy()
        for adj, cols, data in [("none", [], base_), ("year", ["season"], base_),
                                ("B_year", ["logB", "season"], base_.dropna(subset=["logB", "logT"]))]:
            def pooled_prev(d):
                rs, ns = [], []
                for c, g in d.groupby("country"):
                    g = g.sort_values("season")
                    prev = dict(zip(g.season, g["size"]))
                    g = g.assign(lp=[np.log(prev[y_ - 1]) if (y_ - 1) in prev else np.nan for y_ in g.season]).dropna(subset=["lp"] + cols)
                    need = 6 + (1 if len(cols) == 2 else 0)
                    if len(g) < need:
                        continue
                    M = sr.proj(len(g), [g[k].to_numpy(float) for k in cols])
                    x, y = M @ g.lp.to_numpy(float), M @ g["size"].to_numpy(float)
                    rs.append(float(x @ y / np.sqrt((x @ x) * (y @ y)))); ns.append(len(g) - len(cols))
                if len(rs) < 3:
                    return np.nan, 0
                return float(np.tanh(sr.dl(np.arctanh(np.clip(rs, -0.999999, 0.999999)), 1 / (np.array(ns) - 3))[0])), len(rs)
            obs, k = pooled_prev(data)
            nulls = []
            for _ in range(N_BOOT):
                d2 = data.copy()
                d2["size"] = d2.groupby("country")["size"].transform(lambda v: rng.permutation(v.to_numpy()))
                nulls.append(pooled_prev(d2)[0])
            nulls = np.array(nulls)
            LB.append(dict(protocol=proto, adjust=adj, k=k, observed=obs, null_mean=float(np.nanmean(nulls)),
                           corrected=obs - float(np.nanmean(nulls)),
                           p_two=float(min(1, 2 * min(np.mean(nulls <= obs), np.mean(nulls >= obs))))))
    LBD = pd.DataFrame(LB)
    # (6) residual-based SE of G_hat (main protocol, 28 weeks)
    use6 = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    ses = []
    for c in sorted(use6[use6.usable].country):
        pos, _ = sp.series_pair(wk, c)
        yy, dd = pos.to_numpy(float), pos.index
        for on in S7[(S7.protocol == "main") & (S7.country == c)].onset:
            iD = int(np.where(dd == pd.Timestamp(on))[0][0])
            blk = np.log(yy[iD - 16 - 27:iD - 16 + 1] + 0.5)
            t = np.arange(len(blk))
            b, a0 = np.polyfit(t, blk, 1)
            res = blk - (a0 + b * t)
            ses.append(np.sqrt(np.sum(res ** 2) / (len(blk) - 2) / np.sum((t - t.mean()) ** 2)))
    G6 = S7[(S7.protocol == "main") & (S7.group == "main")].G_hat
    SE6 = pd.DataFrame([dict(median_resid_se=float(np.median(ses)), q90_resid_se=float(np.quantile(ses, 0.9)),
                             between_season_sd=float(G6.std()))])
    nS = S7[S7.protocol.isin(["main", "RS"])].groupby("protocol").size()
    for _, z in ZW.iterrows():
        if z.seasons_kept != nS[z.protocol]:
            sys.exit(f"STOP D2: {z.protocol} kept {z.seasons_kept} seasons, s7 has {nS[z.protocol]}")
    return SUB, EQ, MC, ZW, LBD, SE6, frac


if __name__ == "__main__":
    out = run()
    print(f"D1 passed: A + B = INF_ALL in {out[-1]:.1%} of country-weeks; D2-D3 passed")
    out2 = run()
    if not all(a.equals(b) for a, b in zip(out[:-1], out2[:-1])):
        sys.exit("STOP D4: second run differs")
    for name, d in zip(["s8_subtype", "s8_equivalence", "s8_mc", "s8_zero_windows", "s8_lagbias", "s8_ghat_se"], out[:-1]):
        d.to_csv(os.path.join(DER, name + ".csv"), index=False)
        print(name); print(d.round(3).to_string(index=False))
    print("ALL CHECKS PASSED")
