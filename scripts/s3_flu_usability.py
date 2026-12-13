"""
s3_flu_usability.py  --  gate P3-flu: how many FluNet countries are usable?
==========================================================================

Pass mark (Stage 2b pilot report, Option 1, written before any influenza analysis)
  A country is USABLE if it has
    (i)   at least 10 complete seasons outside 2020-2022,
    (ii)  a seasonality R^2 >= 0.20 (average seasonal profile of log(1 + y)), and
    (iii) a median of at least 1 positive specimen per week in its assessment blocks.
  Pass: at least 15 usable countries.

Series used: weekly influenza-positive specimens (INF_ALL) per country, after
removing exact duplicate rows and adding the surveillance-site types together
(as in the Stage 1 audit).  Weeks absent from the record are missing, not zero.
Seasons are built exactly as for dengue (ds_seasons.py; same onset rule, same
12-pair windows, 16-week assessment, 16-week lead, 52-week outbreak window).
"Outside 2020-2022" = no week of the assessment block or outbreak window falls
between 2020-03-01 and 2022-12-31.

This script only decides the gate.  It computes NO correlation with outbreak
size: that is the main influenza test, which runs after this gate.

Checks (stop with a clear error):
  F1 the shared season code reproduces the dengue pilot's San Juan table (P2);
  F2 after removing exact duplicates, no country-week-site row appears twice;
  F3 no season kept touches the excluded period;
  F4 a second run reproduces the output exactly.
Output: data/derived/s3_flu_usability.csv
Run from the project root:  python scripts/s3_flu_usability.py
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
EXCL = ("2020-03-01", "2022-12-31")


def check_against_p2():
    d = pd.read_csv(os.path.join(ROOT, "data", "raw", "noaa_dengue_challenge",
                                 "combined_sanjuan_testing.csv"))
    d.columns = [c.strip() for c in d.columns]
    dts = pd.to_datetime(d["week_start_date"], format="%m/%d/%Y")
    o = np.argsort(dts.to_numpy())
    s = pd.Series(d["total_cases"].to_numpy(float)[o], index=pd.DatetimeIndex(dts.to_numpy()[o]))
    gen = ss.seasons_for(s, fixed_date=(9, 1))
    p2 = pd.read_csv(os.path.join(DER, "s2b_sanjuan_seasons.csv"))
    cols = ["lam_mean", "m_c", "mean_I", "size"]
    if len(gen) != len(p2) or not np.allclose(gen[cols].to_numpy(), p2[cols].to_numpy(), equal_nan=True):
        sys.exit("STOP F1: shared season code does not reproduce the P2 San Juan table")


def load_flu():
    f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False)
    f = f.drop_duplicates()
    if f.duplicated(["COUNTRY_CODE", "ISOYW", "ORIGIN_SOURCE"]).any():
        sys.exit("STOP F2: conflicting FluNet rows remain")
    f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
    wk = (f.groupby(["COUNTRY_AREA_TERRITORY", "date"])
            .agg(inf=("INF_ALL", lambda s: s.sum(min_count=1)),
                 hemi=("HEMISPHERE", "first")).reset_index())
    out = {}
    for name, d in wk.groupby("COUNTRY_AREA_TERRITORY"):
        d = d.dropna(subset=["inf"])
        if len(d) < 52 * 5:
            continue
        out[name] = (ss.regular_grid(d["date"], d["inf"].to_numpy(float)), d["hemi"].iloc[0])
    return out


def run():
    rows = []
    for name, (s, hemi) in sorted(load_flu().items()):
        onset, trough, peak = ss.onset_week_of_year(s)
        tab = ss.seasons_for(s, onset_woy=onset, exclude=EXCL)
        if len(tab):
            on = pd.to_datetime(tab["onset"])
            lo, hi = pd.Timestamp(EXCL[0]), pd.Timestamp(EXCL[1])
            # F3: the outbreak window starts at onset and lasts 52 weeks; the block
            # ends 16 weeks before onset and starts 43 weeks before onset
            touch = ((on - pd.Timedelta(weeks=43)) <= hi) & ((on + pd.Timedelta(weeks=51)) >= lo)
            if touch.any():
                sys.exit(f"STOP F3: {name} keeps a season touching 2020-2022")
        r2 = ss.seasonality_r2(s)
        med = float(np.median(tab["median_block"])) if len(tab) else np.nan
        rows.append(dict(country=name, hemisphere=hemi, onset_week=onset, trough_week=trough,
                         peak_week=peak, seasonality_r2=r2, complete_seasons=len(tab),
                         median_count_in_blocks=med,
                         usable=bool((len(tab) >= 10) and (r2 >= 0.20) and (med >= 1))))
    return pd.DataFrame(rows)


dc.self_test()
check_against_p2()
print("F1 passed: shared season code reproduces the P2 San Juan table")
tab = run()
if not tab.equals(run()):
    sys.exit("STOP F4: second run differs")
print("F2/F3/F4 passed")
tab.to_csv(os.path.join(DER, "s3_flu_usability.csv"), index=False)
n = int(tab.usable.sum())
print(f"countries examined (>= 5 years of reports): {len(tab)}")
print(f"P3-flu: {n} usable  ->  {'PASS' if n >= 15 else 'FAIL'} (mark 15)")
print(tab[tab.usable][["country", "hemisphere", "complete_seasons", "seasonality_r2",
                       "median_count_in_blocks"]].to_string(index=False))
print("failing (i) seasons:", int((tab.complete_seasons < 10).sum()),
      "| (ii) seasonality:", int((tab.seasonality_r2 < 0.20).sum()),
      "| (iii) counts:", int((tab.median_count_in_blocks < 1).sum()))
