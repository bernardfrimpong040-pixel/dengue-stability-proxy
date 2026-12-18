"""
s12f_protocol_sensitivity.py  --  the published onset smoothing and the alternative reading of the lead
=====================================================================================================
Why this script exists
  Rypdal & Sugihara (2019, Methods) define outbreak onset with "an arbitrary 10-week moving average"
  of the local multiplier: onset is the week at which the smoothed multiplier crosses 1 from below.
  Our dynamic-onset protocol (s7_protocols.py, 'dyn') used a 5-week trailing average, and its header
  wrongly says the smoothing was not published.  Their influenza Methods also say: windows of 30
  weeks, "an assessment interval of 5 weeks (includes incidence values beginning 35 weeks prior to
  an outbreak). This means that the proxy calculation is made 5 weeks prior to the outbreak."
  Our original-protocol reading (5 window ends, the last one week before onset) uses data from 35
  weeks before onset, matching the "35 weeks"; a referee reads "made 5 weeks prior" as a 5-week
  lead.  The text is ambiguous, so both readings are computed.

Variants (all 30 countries, 52-week outcome, COVID-19 exclusion as in s7)
  dyn5      the paper's dynamic-onset protocol as run before (5-week trailing average; lead 1)
  dyn10     published smoothing: 10-week trailing average (usable in real time); lead 1
  dyn10c    10-week centred average (the paper does not say trailing or centred); lead 1
  RS_lead5  original windows (30 pairs, 5 window ends) with the last window 5 weeks before our
            climatological onset
  dyn10_l5  dyn10 onsets with the 5-week lead
  The onset search (within 13 weeks of the country's typical onset week, onsets >= 52 weeks apart)
  is kept from s7_protocols.py; it is our addition, needed so that one onset is found per season.

What is computed
  For each variant: pooled correlation (DerSimonian-Laird on Fisher's scale, as s7_robustness.pooled)
  of the proxy and of mean incidence with next-season size, raw and given season year (all seasons),
  and given B and given B and year (testing sample); and the bootstrap difference proxy - mean
  incidence, raw (s7_robustness.compare).  Reading rule: none; the results are reported as they are.

Checks (stop with a clear error)
  V1 dyn5 reproduces the 'dyn' seasons of data/derived/s7_seasons.csv exactly;
  V2 the fixed-onset original protocol with lead 1 reproduces the 'RS' seasons there;
  V3 every dynamic onset satisfies the crossing rule of its own smoothing (checked inside
     s7_protocols.dynamic_table) and onsets are >= 52 weeks apart;
  V4 the pooled raw values for dyn5 and RS equal those of data/derived/s7_pooled.csv.
Outputs: data/derived/s12f_protocol_seasons.csv, data/derived/s12f_protocol_sensitivity.csv
Run from the project root:  python scripts/s12f_protocol_sensitivity.py   (about 3 minutes)
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s7_protocols as sp
import s7_robustness as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
SEED = 1701
COLS = ["season", "onset", "lam_mean", "mean_I", "G_hat", "size", "logB", "logT", "assess_start"]
ORIG_ONSETS = sp.dynamic_onsets


def stop(msg):
    sys.exit("STOP " + msg)


def centred_onsets(y, dates, onset_woy):
    """As s7_protocols.dynamic_onsets, but with a centred moving average of length SMOOTH."""
    import ds_core as dc
    lam30 = dc.rolling_lambda(y, 30)
    sm = pd.Series(lam30).rolling(sp.SMOOTH, min_periods=sp.SMOOTH, center=True).mean().to_numpy()
    onsets = []
    for Y in range(dates.year.min(), dates.year.max() + 1):
        target = pd.Timestamp.fromisocalendar(Y, int(onset_woy), 1) - pd.Timedelta(days=1)
        later = np.where(dates >= target)[0]
        if len(later) == 0:
            continue
        i0 = later[0]
        for i in range(max(1, i0 - sp.SEARCH), min(len(y), i0 + sp.SEARCH + 1)):
            if np.isfinite(sm[i - 1]) and np.isfinite(sm[i]) and sm[i - 1] < 1 <= sm[i]:
                if not onsets or i - onsets[-1] >= sp.MIN_GAP:
                    onsets.append(i)
                break
    return onsets, sm


def build_variant(wk, countries, kind, smooth, lead, centred=False):
    old = (sp.SMOOTH, sp.PROTOCOLS["RS"], sp.dynamic_onsets)
    sp.SMOOTH, sp.PROTOCOLS["RS"] = smooth, (30, 5, lead)
    if centred:
        sp.dynamic_onsets = centred_onsets
    out = []
    try:
        for grp, c, owk in countries:
            pos, spec = sp.series_pair(wk, c)
            tab = sp.dynamic_table(pos, spec, owk) if kind == "dyn" else sp.fixed_onset_table(pos, spec, owk, "RS")
            if len(tab) == 0:
                continue
            tab = tab[COLS].copy()
            tab.insert(0, "country", c); tab.insert(0, "group", grp)
            out.append(tab)
    finally:
        sp.SMOOTH, sp.PROTOCOLS["RS"], sp.dynamic_onsets = old
    return pd.concat(out, ignore_index=True)


use = pd.read_csv(os.path.join(DER, "s3_flu_usability.csv"))
ho = pd.read_csv(os.path.join(DER, "s5_holdout_sites.csv")).country.tolist()
countries = ([("main", c, int(use[use.country == c].onset_week.iloc[0])) for c in sorted(use[use.usable].country)]
             + [("holdout", c, int(use[use.country == c].onset_week.iloc[0])) for c in sorted(ho)])
wk = sp.load_weekly()
S7 = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))

VARIANTS = [("dyn5", "dyn", 5, 1, False), ("dyn10", "dyn", 10, 1, False), ("dyn10c", "dyn", 10, 1, True),
            ("RS_lead1", "fixed", 5, 1, False), ("RS_lead5", "fixed", 5, 5, False), ("dyn10_l5", "dyn", 10, 5, False)]
tabs = {}
for name, kind, smooth, lead, centred in VARIANTS:
    tabs[name] = build_variant(wk, countries, kind, smooth, lead, centred).assign(variant=name)
    print(f"{name}: {tabs[name].country.nunique()} countries, {len(tabs[name])} seasons", flush=True)

# V1, V2
for name, proto in [("dyn5", "dyn"), ("RS_lead1", "RS")]:
    a = tabs[name].sort_values(["country", "season"]).reset_index(drop=True)
    b = S7[S7.protocol == proto].sort_values(["country", "season"]).reset_index(drop=True)
    num = ["season", "lam_mean", "mean_I", "G_hat", "size", "logB", "logT"]
    if len(a) != len(b) or not np.allclose(a[num].to_numpy(float), b[num].to_numpy(float), equal_nan=True):
        stop(f"V{1 if name == 'dyn5' else 2}: {name} does not reproduce the s7 '{proto}' seasons")
print("V1-V3 passed", flush=True)

rng = np.random.default_rng(SEED)
rows = []
for name, *_ in VARIANTS:
    sub = tabs[name]
    testing = sub.dropna(subset=["logB", "logT"])
    for sample, data, adjs in [("full", sub, ["none", "year"]), ("testing", testing, ["B", "B_year"])]:
        for adj in adjs:
            for pred in ["lam_mean", "mean_I"]:
                rec = sr.pooled(data, pred, adj, False, rng, with_null=False)
                if rec is None:
                    continue
                rows.append(dict(variant=name, sample=sample, adjust=adj, predictor=pred, k=rec["k"], n=rec["n"],
                                 r=rec["r"], lo=rec["lo"], hi=rec["hi"], tau2=rec["tau2"]))
    c = sr.compare(sub, rng)
    rows.append(dict(variant=name, sample="full", adjust="none", predictor="difference", k=c["k"],
                     r=c["diff"], lo=c["lo"], hi=c["hi"]))
R = pd.DataFrame(rows)

# V4
P7 = pd.read_csv(os.path.join(DER, "s7_pooled.csv"))
for name, proto in [("dyn5", "dyn"), ("RS_lead1", "RS")]:
    ref = P7[(P7.protocol == proto) & (P7.group == "all") & (P7["sample"] == "full") & (P7.adjust == "none")
             & (P7.outcome == "size") & (P7.predictor == "lam_mean")].r.iloc[0]
    mine = R[(R.variant == name) & (R.adjust == "none") & (R.predictor == "lam_mean")].r.iloc[0]
    if abs(ref - mine) > 1e-9:
        stop(f"V4: {name} raw proxy {mine} differs from s7_pooled.csv {ref}")
print("V4 passed", flush=True)

pd.concat(tabs.values(), ignore_index=True).to_csv(os.path.join(DER, "s12f_protocol_seasons.csv"), index=False)
R.to_csv(os.path.join(DER, "s12f_protocol_sensitivity.csv"), index=False)
show = R[R.predictor.isin(["lam_mean", "difference"]) | ((R.predictor == "mean_I") & (R.adjust == "none"))]
print(show.round(3).to_string(index=False))
print("ALL CHECKS PASSED")
