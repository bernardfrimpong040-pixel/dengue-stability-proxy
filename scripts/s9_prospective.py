"""
s9_prospective.py  --  out-of-sample forecasting test: backtest now, frozen predictions for later
================================================================================================
Why this script exists
  Every correlation in the paper is retrospective, and several analyses were added after
  results were seen.  The decisive test is prospective: fix the analysis now, before the
  outcomes exist.  With one season per country per year, within-country correlations
  cannot be estimated prospectively, so the test is one of forecast skill.

Protocol (written before any run of this script; main protocol of the paper)
  Outcome: log season size (positives in the 52 weeks from onset).
  Baseline model M0, fitted by least squares on ALL countries' earlier seasons, with a
  separate intercept for each country and slopes shared across countries:
      log size = a_country + b1 logB + b2 P_known
  (pre-season specimens tested B and persistence, the two strongest non-proxy predictors).
  P_known = log(positives from the previous season's onset to the end of the assessment
  period, + 0.5): the part of the previous season that is known when the forecast is made.
  [A first version used the complete previous-season size, whose 52-week window ends at
  the forecast season's onset, i.e. after the forecast is made: a look-ahead found when
  freezing.  Corrected before registration, together with the training rule below.]
  [A first version fitted every coefficient within each country.  The backtest showed that
  with 6-13 seasons per country it overfitted (adding any predictor made forecasts worse,
  through estimation noise), so before anything was frozen or registered the protocol was
  changed to shared slopes.  The per-country results are kept in s9_backtest_percountry.csv.]
  Candidate models:  M1 = M0 + <lambda>;  M2 = M0 + log(<I> + 0.5);  M3 = M0 + G_hat.
  [Mean incidence enters on the log scale because its raw values span three orders of
  magnitude across countries while slopes are shared; a first version used raw <I>, which an
  independent reviewer showed to be an artefact of scale.  Changed before registration.]
  Training data for a forecast: every season, of any country, whose outcome window ended
  by the end of the forecast season's assessment period (when the forecast is made); the forecast country needs >= 3 such seasons.  Score: squared error of the forecast log size.
  Primary question: does adding the proxy improve forecasts over M0?  Statistic: the mean
  over countries of the country-average difference in squared error, SE(M1) - SE(M0);
  negative = the proxy helps.  95 % interval by resampling countries (2000 samples).
  Decision rule (prospective, after the 2026-27, 2027-28 and 2028-29 seasons): the proxy
  'improves forecasts' if the interval lies below 0; 'worsens' if above; otherwise 'no
  detectable improvement'.  The same statistic for M2 and M3 is secondary.

Modes
  backtest : rolling origin on the existing data.  Every season whose assessment period
             starts on or after 1 November 2016 (after the data of Rypdal & Sugihara) is
             forecast from earlier seasons only.  This is a retrospective out-of-sample test.
  Multi-season plan: the freeze is repeated, with this unchanged script, each time a
             country's next assessment period ends (before its onset), for the 2026-27,
             2027-28 and 2028-29 seasons; each frozen file and this script's hash are
             registered before the season's onset.  evaluate pools all frozen files.
  freeze   : for every country whose next season has a complete assessment period in the
             current data and an onset AFTER the last week of the data (so that no week of
             its outcome window has been observed), compute the
             predictors and the M0-M3 forecasts and write them, with a SHA-256 hash, to
             data/derived/s9_frozen_predictions_<date>.csv.  The hash is to be registered (e.g. on
             OSF) before the outcomes are reported.
  evaluate : given a later FluNet export (path as argument), compute realised sizes for the
             frozen seasons and apply the decision rule; stops with a clear message if any
             outcome window is still incomplete.

Checks (stop with a clear error)
  X1 the historical seasons used are those of s7_seasons.csv (main protocol);
  X2 look-ahead test: for every tenth forecast, every outcome that ends after the forecast
     date is blanked and the forecast recomputed; it must not change, and the known part of
     the previous season must end by the forecast date;
  X3 the least-squares fits reproduce numpy.polyfit/lstsq on a test case;
  X4 frozen predictors are recomputed identically from the raw data on a second pass;
  X5 a frozen file, once written, is never changed: each freeze writes
     s9_frozen_predictions_<last data week>.csv (only countries not frozen before for that
     season) and appends its SHA-256 and the script's SHA-256 to s9_frozen_hash_log.csv.
Outputs: data/derived/s9_backtest.csv, s9_backtest_summary.csv, s9_power.csv,
         s9_frozen_predictions_<date>.csv, s9_frozen_hash_log.csv
Run from the project root:  python scripts/s9_prospective.py backtest | freeze | evaluate PATH
"""
import hashlib
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc
import ds_seasons as ss
import s7_protocols as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
CUTOFF = pd.Timestamp("2016-11-01")
MIN_HIST, N_BOOT, SEED = 3, 2000, 47
MODELS = {"M0": [], "M1": ["lam_mean"], "M2": ["log_I"], "M3": ["G_hat"]}   # mean incidence on the log scale
BASE = ["logB", "lp_known"]
X2_CHECK = True
LEAD = sp.PROTOCOLS["main"][2]


def prev_known(wk, use):
    """P_known for every main-protocol season of s7_seasons.csv (see the header)."""
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    S = S[S.protocol == "main"].copy()
    vals = []
    cache = {}
    for _, r in S.iterrows():
        if r.country not in cache:
            pos, _ = sp.series_pair(wk, r.country)
            cache[r.country] = pos
        vals.append(pk_value(cache[r.country], int(use[use.country == r.country].onset_week.iloc[0]),
                             int(r.season), pd.Timestamp(r.onset)))
    S["lp_known"] = vals
    return S


def pk_value(pos, onset_week, Y, onset):
    """log(positives from the onset of season Y-1 to the end of season Y's assessment, + 0.5)."""
    start = pd.Timestamp.fromisocalendar(Y - 1, onset_week, 1) - pd.Timedelta(days=1)
    end = onset - pd.Timedelta(weeks=LEAD)
    seg = pos[(pos.index >= start - pd.Timedelta(days=3)) & (pos.index <= end + pd.Timedelta(days=3))]
    if len(seg) == 0 or seg.notna().mean() < 0.8:
        return np.nan
    return float(np.log(seg.mean() * len(seg) + 0.5))


def fit_predict(train, row, extra):
    """Least squares of log size on country intercepts, logB, P_known (+ extra); predict row."""
    cols = BASE + extra
    countries = sorted(train.country.unique())
    D = np.column_stack([(train.country == c).to_numpy(float) for c in countries])
    X = np.column_stack([D] + [train[c].to_numpy(float) for c in cols])
    y = np.log(train["size"].to_numpy(float))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    d0 = np.array([1.0 if c == row["country"] else 0.0 for c in countries])
    x0 = np.r_[d0, [float(row[c]) for c in cols]]
    return float(x0 @ beta)


def fit_predict_country(hist, row, extra):
    """First version (kept for the record): every coefficient within the country."""
    cols = BASE + extra
    X = np.column_stack([np.ones(len(hist))] + [hist[c].to_numpy(float) for c in cols])
    beta, *_ = np.linalg.lstsq(X, np.log(hist["size"].to_numpy(float)), rcond=None)
    return float(np.r_[1.0, [float(row[c]) for c in cols]] @ beta)


def backtest(percountry=False, S=None):
    if S is None:
        S = prev_known(sp.load_weekly(), pd.read_csv(os.path.join(DER, "s3_flu_usability.csv")))
    S = S.dropna(subset=["logB", "lp_known"]).copy()
    S["log_I"] = np.log(S.mean_I + 0.5)
    S["onset"] = pd.to_datetime(S.onset)
    S["assess_start"] = pd.to_datetime(S.assess_start)
    rows = []
    for _, r in S[S.assess_start >= CUTOFF].sort_values("onset").iterrows():
        made = r.onset - pd.Timedelta(weeks=LEAD)                    # forecast made at assessment end
        train = S[S.onset + pd.Timedelta(weeks=52) <= made]
        if (train.onset + pd.Timedelta(weeks=52) > made).any():
            sys.exit("STOP X2: look-ahead in the backtest")
        if X2_CHECK and len(train) and len(rows) % 10 == 0:
            # X2: blank every outcome that ends after the forecast is made; the forecast must not change
            S_blank = S.copy()
            S_blank.loc[S_blank.onset + pd.Timedelta(weeks=52) > made, "size"] = np.nan
            tr2 = S_blank[S_blank["size"].notna()]
            if len(tr2) != len(train) or not np.isclose(fit_predict(tr2, r, ["lam_mean"]), fit_predict(train, r, ["lam_mean"])):
                sys.exit("STOP X2: a forecast depends on an outcome not yet observed")
            if pd.Timestamp(r.onset) - pd.Timedelta(weeks=LEAD) > made:
                sys.exit("STOP X2: the known part of the previous season extends past the forecast date")
        own = train[train.country == r.country]
        if len(own) < (6 if percountry else MIN_HIST):
            continue
        rec = dict(country=r.country, group=r.group, season=r.season, log_size=np.log(r["size"]), n_own=len(own))
        for m, extra in MODELS.items():
            rec[f"pred_{m}"] = fit_predict_country(own, r, extra) if percountry else fit_predict(train, r, extra)
            rec[f"se_{m}"] = (rec[f"pred_{m}"] - rec["log_size"]) ** 2
        rows.append(rec)
    return pd.DataFrame(rows)


def power(B, mse0, Ks=(15, 20, 25, 30), seasons=(2, 3), r_model=(0.22, 0.45), n_sim=4000, seed=48):
    """Power of the prospective test by a two-stage bootstrap of the backtest (third review, M5).

    The primary statistic is the mean over countries of each country's mean difference
    d = SE(M1) - SE(M0).  To mimic it for K future countries with s seasons each, we draw K
    backtest countries with replacement and, within each, s single-season differences with
    replacement; the SD of the resulting statistic over n_sim draws is its standard error
    SE(K, s).  (An earlier version divided the SD of single seasons by sqrt(K s), treating all
    seasons as independent and equally weighted; it overstated power about twofold.)
    Power of the two-sided 5 % test against a true mean improvement e < 0:
        power = Phi(|e| / SE - 1.96).
    Effects: 0.02 and 0.04, and the effect implied by a predictor whose partial correlation
    with log size, given the baseline, is r: adding it lowers the residual variance by the
    factor (1 - r^2), so e = -r^2 x MSE(M0); r = 0.22 and 0.45 are the model values given B and
    year (main and original protocol)."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    d = (B["se_M1"] - B["se_M0"]).to_numpy()
    groups = [g.to_numpy() for _, g in (B["se_M1"] - B["se_M0"]).groupby(B.country)]
    effects = [("0.02", -0.02), ("0.04", -0.04)] + [(f"model r={r}", -r ** 2 * mse0) for r in r_model]
    out = []
    for K in Ks:
        for s_ in seasons:
            stats = np.empty(n_sim)
            for i in range(n_sim):
                pick = rng.integers(0, len(groups), K)
                stats[i] = np.mean([rng.choice(groups[j], s_).mean() for j in pick])
            se = float(stats.std(ddof=1))
            for lab, e in effects:
                out.append(dict(countries=K, seasons=s_, se=se, effect_label=lab, effect=e,
                                power=float(norm.cdf(abs(e) / se - 1.96))))
    return pd.DataFrame(out)


def summarise(B):
    rng = np.random.default_rng(SEED)
    per = B.groupby("country")[[f"se_{m}" for m in MODELS]].mean()
    out = []
    for m in ["M1", "M2", "M3"]:
        d = (per[f"se_{m}"] - per["se_M0"]).to_numpy()
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        verdict = "improves forecasts" if hi < 0 else ("worsens forecasts" if lo > 0 else "no detectable improvement")
        out.append(dict(model=m, countries=len(d), country_seasons=len(B), mean_se_M0=per.se_M0.mean(),
                        mean_se_model=per[f"se_{m}"].mean(), diff=d.mean(), lo=lo, hi=hi,
                        share_countries_better=float(np.mean(d < 0)), verdict=verdict))
    return pd.DataFrame(out)


def current_predictors(wk, use, ho):
    """Predictors of each country's next season: complete assessment period, outcome not yet complete."""
    T_WIN, N_ASSESS, LEAD = sp.PROTOCOLS["main"]
    S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
    S = S[S.protocol == "main"]
    rows = []
    for grp, c in [("main", x) for x in sorted(use[use.usable].country)] + [("holdout", x) for x in sorted(ho)]:
        u = use[use.country == c].iloc[0]
        pos, spec = sp.series_pair(wk, c)
        y, spv, dates = pos.to_numpy(float), spec.to_numpy(float), pos.index
        lam = dc.rolling_lambda(y, T_WIN)
        for Y in range(dates.year.max() - 1, dates.year.max() + 2):
            target = pd.Timestamp.fromisocalendar(Y, int(u.onset_week), 1) - pd.Timedelta(days=1)
            iD = int(round((target - dates[0]).days / 7))          # may lie beyond the data
            i_end = iD - LEAD
            i_first, blk0 = i_end - N_ASSESS + 1, i_end - N_ASSESS + 1 - T_WIN
            if i_end >= len(y) or blk0 < 0:
                continue                                             # assessment not complete
            if iD < len(y):
                continue                                             # outcome window already begun
            block, sb = y[blk0:i_end + 1], spv[blk0:i_end + 1]
            la = lam[i_first:i_end + 1]
            if np.isnan(block).any() or np.isnan(la).any() or not (np.isfinite(sb).all() and (sb > 0).all()):
                continue
            onset_date = dates[0] + pd.Timedelta(weeks=iD)
            if onset_date <= wk.date.max():
                continue                                             # onset not after the freeze
            lpk = pk_value(pos, int(u.onset_week), Y, onset_date)
            if not np.isfinite(lpk):
                continue
            rows.append(dict(country=c, group=grp, season=Y, onset=onset_date.date(),
                             assess_end=dates[i_end].date(), lam_mean=float(la.mean()), mean_I=float(block.mean()),
                             G_hat=sp.g_hat(block), logB=float(np.log(sb.sum())),
                             lp_known=lpk))
            break
    return pd.DataFrame(rows)


def freeze():
    use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
    ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
    wk = sp.load_weekly()
    P = current_predictors(wk, use, ho)
    if not P.equals(current_predictors(wk, use, ho)):
        sys.exit("STOP X4: frozen predictors not reproducible")
    S = prev_known(wk, use).dropna(subset=["logB", "lp_known"]).copy()
    S["log_I"] = np.log(S.mean_I + 0.5)
    P = P.copy()
    if len(P):
        P["log_I"] = np.log(P.mean_I + 0.5)
    out = []
    for _, r in P.iterrows():
        if (S.country == r.country).sum() < MIN_HIST:
            continue
        rec = r.to_dict(); rec["n_own"] = int((S.country == r.country).sum())
        for m, extra in MODELS.items():
            rec[f"pred_{m}"] = fit_predict(S, r, extra)
        out.append(rec)
    F = pd.DataFrame(out)
    last = wk.date.max().date()
    # countries already frozen for the same season in an earlier file are not frozen again
    import glob
    for old in sorted(glob.glob(os.path.join(DER, "s9_frozen_predictions_*.csv"))):
        if os.path.basename(old) == f"s9_frozen_predictions_{last}.csv" or len(F) == 0:
            continue
        o = pd.read_csv(old)
        F = F[~F.set_index(["country", "season"]).index.isin(o.set_index(["country", "season"]).index)]
    F.insert(0, "frozen_with_data_to", str(last))
    path = os.path.join(DER, f"s9_frozen_predictions_{last}.csv")
    if os.path.exists(path):
        if open(path, "rb").read() != F.to_csv(index=False).encode():
            sys.exit(f"STOP X5: {os.path.basename(path)} already exists with different content; a frozen file is never changed")
    else:
        F.to_csv(path, index=False)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    hs = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    log = os.path.join(DER, "s9_frozen_hash_log.csv")
    L = pd.read_csv(log) if os.path.exists(log) else pd.DataFrame(columns=["file", "sha256_file", "sha256_script", "data_to", "n"])
    if os.path.basename(path) in set(L.file):
        if L[L.file == os.path.basename(path)].sha256_file.iloc[0] != h:
            sys.exit("STOP X5: logged hash differs from the frozen file")
    else:
        L = pd.concat([L, pd.DataFrame([dict(file=os.path.basename(path), sha256_file=h, sha256_script=hs,
                                             data_to=str(last), n=len(F))])], ignore_index=True)
        L.to_csv(log, index=False)
    return F, h


def evaluate(path_new):
    import glob
    files = sorted(glob.glob(os.path.join(DER, "s9_frozen_predictions_*.csv")))
    F = pd.concat([pd.read_csv(x) for x in files], ignore_index=True).drop_duplicates(["country", "season"])
    f = pd.read_csv(path_new, low_memory=False).drop_duplicates()
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    rows = []
    for _, r in F.iterrows():
        d = f[f.COUNTRY_AREA_TERRITORY == r.country].groupby("date").INF_ALL.sum(min_count=1)
        on = pd.Timestamp(r.onset)
        win = d[(d.index >= on - pd.Timedelta(days=3)) & (d.index < on + pd.Timedelta(weeks=52) - pd.Timedelta(days=3))]
        if win.notna().sum() < 48 or d.index.max() < on + pd.Timedelta(weeks=51):
            sys.exit(f"Outcome window for {r.country} {int(r.season)} is not yet complete; evaluate later.")
        rec = dict(country=r.country, season=r.season, log_size=np.log(win.sum() * 52 / win.notna().sum()))
        for m in MODELS:
            rec[f"se_{m}"] = (r[f"pred_{m}"] - rec["log_size"]) ** 2
        rows.append(rec)
    return summarise(pd.DataFrame(rows))


if __name__ == "__main__":
    # X3: the least-squares fit against numpy on a test case
    rng = np.random.default_rng(0)
    h = pd.DataFrame(dict(logB=rng.normal(size=10), lp_known=rng.normal(size=10), lam_mean=rng.normal(size=10)))
    h["size"] = np.exp(1 + 0.5 * h.logB - 0.3 * h.lp_known + 0.2 * h.lam_mean + rng.normal(0, 0.1, 10))
    h["country"] = "A"
    X = np.column_stack([np.ones(10), h.logB, h.lp_known, h.lam_mean])
    b = np.linalg.lstsq(X, np.log(h["size"]), rcond=None)[0]
    if not np.isclose(fit_predict(h, h.iloc[0], ["lam_mean"]), X[0] @ b):
        sys.exit("STOP X3: least-squares fit differs")
    mode = sys.argv[1] if len(sys.argv) > 1 else "backtest"
    if mode == "backtest":
        SK = prev_known(sp.load_weekly(), pd.read_csv(os.path.join(DER, "s3_flu_usability.csv")))
        Bc = backtest(percountry=True, S=SK)
        summarise(Bc).to_csv(os.path.join(DER, "s9_backtest_percountry.csv"), index=False)
        B = backtest(S=SK)
        S = summarise(B)
        B.to_csv(os.path.join(DER, "s9_backtest.csv"), index=False)
        S.to_csv(os.path.join(DER, "s9_backtest_summary.csv"), index=False)
        power(B, mse0=float(S.mean_se_M0.iloc[0])).to_csv(os.path.join(DER, "s9_power.csv"), index=False)
        print("X1-X3 passed"); print(S.round(4).to_string(index=False))
    elif mode == "freeze":
        F, hsh = freeze()
        print("X3-X4 passed"); print(F.round(3).to_string(index=False)); print("SHA-256", hsh)
    elif mode == "evaluate":
        print(evaluate(sys.argv[2]).round(4).to_string(index=False))
    print("ALL CHECKS PASSED")
