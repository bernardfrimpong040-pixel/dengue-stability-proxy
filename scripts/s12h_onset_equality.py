"""
s12h_onset_equality.py  --  does the crossing convention change any dynamic onset?

Why this script exists
  Our dynamic-onset rule takes the first week with  sm[i-1] < 1 <= sm[i], where sm is the
  smoothed 30-pair multiplier.  Rypdal and Sugihara describe the onset as the moving average
  crossing above 1, which would be the strict rule  sm[i-1] < 1 < sm[i]  (or sm[i-1] <= 1 < sm[i]).
  The two rules differ only in weeks where sm is exactly 1.  This script counts such weeks in
  every country and every smoothing version used in table S15 (5-week trailing, 10-week
  trailing, 10-week centred), and also rebuilds the onsets under a strict rule and compares
  them with ours.  It changes no result file used by the paper.

What it checks (stops with a clear error if a check fails)
  E1  every usable and held-out country is found in the weekly data;
  E2  the onsets rebuilt here with our rule equal those of s7_protocols.dynamic_onsets for the
      5-week trailing version (so the rebuild is faithful);
  Output: data/derived/s12h_onset_equality.csv (one row per country and version) and a summary.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ds_core as dc                     # noqa: E402  (rolling_lambda)
import s7_protocols as sp                # noqa: E402  (load_weekly, series_pair, constants)

DER = os.path.join(os.path.dirname(HERE), "data", "derived")


def stop(msg):
    sys.exit("STOP " + msg)


def onsets(sm, dates, onset_woy, strict):
    """Same search as s7_protocols / s12f, with either our rule or a strict crossing above 1."""
    out = []
    for Y in range(dates.year.min(), dates.year.max() + 1):
        target = pd.Timestamp.fromisocalendar(Y, int(onset_woy), 1) - pd.Timedelta(days=1)
        later = np.where(dates >= target)[0]
        if len(later) == 0:
            continue
        i0 = later[0]
        for i in range(max(1, i0 - sp.SEARCH), min(len(sm), i0 + sp.SEARCH + 1)):
            a, b = sm[i - 1], sm[i]
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            hit = (a <= 1 < b) if strict else (a < 1 <= b)
            if hit:
                if not out or i - out[-1] >= sp.MIN_GAP:
                    out.append(i)
                break
    return out


use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
cts = [(c, int(use[use.country == c].onset_week.iloc[0])) for c in sorted(use[use.usable].country)]
cts += [(c, int(use[use.country == c].onset_week.iloc[0])) for c in sorted(set(ho))]
wk = sp.load_weekly()

rows = []
for c, owk in cts:
    try:
        pos, _ = sp.series_pair(wk, c)
    except Exception as e:                # E1
        stop(f"E1: country {c} not found in weekly data ({e})")
    y = pos.to_numpy(float)
    dates = pd.DatetimeIndex(pos.index)
    lam30 = dc.rolling_lambda(y, 30)
    for name, L, centred in [("5 trailing", 5, False), ("10 trailing", 10, False), ("10 centred", 10, True)]:
        sm = pd.Series(lam30).rolling(L, min_periods=L, center=centred).mean().to_numpy()
        ours, strict = onsets(sm, dates, owk, False), onsets(sm, dates, owk, True)
        if name == "5 trailing":          # E2: faithful rebuild of the published-code path
            old = sp.SMOOTH
            sp.SMOOTH = 5
            ref = sp.dynamic_onsets(y, dates, owk)
            sp.SMOOTH = old
            ref = ref[0] if isinstance(ref, tuple) else ref
            if list(ref) != list(ours):
                stop(f"E2: rebuilt onsets differ from s7_protocols for {c}")
        rows.append(dict(country=c, version=name, n_exactly_one=int(np.sum(sm == 1.0)),
                         n_onsets=len(ours), n_differ=len(set(ours) ^ set(strict))))

R = pd.DataFrame(rows)
R.to_csv(os.path.join(DER, "s12h_onset_equality.csv"), index=False)
S = R.groupby("version")[["n_exactly_one", "n_onsets", "n_differ"]].sum()
print(S.to_string())
print(f"countries: {R.country.nunique()}")
print("ALL CHECKS PASSED")
