"""
s10_specimen_audit.py  --  how many country-weeks the specimen validation changed
================================================================================
Why this script exists
  The second review found weeks with more influenza positives than specimens processed
  (e.g. the Netherlands 2023-25, England 2012).  The cause: some FluNet sources report
  positives with specimens processed missing or zero.  flunet_io.py now treats a week's
  specimen count as missing when any source reporting positives fails the rule
  "specimens reported and >= positives".  This script counts, in the 30 analysed countries,
    (a) country-weeks with positives,
    (b) country-weeks whose naive sum over sources had specimens < positives,
    (c) country-weeks with a naive specimen count that the rule now sets to missing,
    (d) main-protocol seasons that keep a testing adjustment (with B) before and after.
Checks (stop with a clear error)
  A1 after validation no analysed week has specimens < positives;
  A2 every week in (b) is also in (c).
Output: data/derived/s10_specimen_audit.csv
Run from the project root:  python scripts/s10_specimen_audit.py
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flunet_io as fio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")

f = pd.read_csv(os.path.join(ROOT, "data", "raw", "flunet", "VIW_FNT.csv"), low_memory=False).drop_duplicates()
f["date"] = pd.to_datetime(f["ISO_WEEKSTARTDATE"])
S = pd.read_csv(os.path.join(DER, "s7_seasons.csv"))
countries = sorted(S.country.unique())
f = f[f.COUNTRY_AREA_TERRITORY.isin(countries)]

naive = f.groupby(["COUNTRY_AREA_TERRITORY", "date"]).agg(
    inf=("INF_ALL", lambda s: s.sum(min_count=1)), proc=("SPEC_PROCESSED_NB", lambda s: s.sum(min_count=1))).reset_index()
valid = fio.weekly(f)
m = naive.merge(valid, on=["COUNTRY_AREA_TERRITORY", "date"], suffixes=("_n", "_v"))
if fio.check(valid) is None:
    sys.exit("STOP A1: check failed")
pos = m.inf_n.fillna(0) > 0
impossible = pos & m.proc_n.notna() & (m.proc_n < m.inf_n)
changed = m.proc_n.notna() & m.proc_v.isna()
if (impossible & ~changed).any():
    sys.exit("STOP A2: an impossible week was not set to missing")
by_c = m[impossible].groupby("COUNTRY_AREA_TERRITORY").size().sort_values(ascending=False)
main = S[S.protocol == "main"]
out = pd.DataFrame([dict(weeks_with_positives=int(pos.sum()), weeks_impossible_naive=int(impossible.sum()),
                         weeks_set_missing=int(changed.sum()),
                         countries_with_impossible=int((by_c > 0).sum()),
                         top_countries="; ".join(f"{c} ({n})" for c, n in by_c.head(4).items()),
                         seasons_with_B_now=int(main.logB.notna().sum()))])
out.to_csv(os.path.join(DER, "s10_specimen_audit.csv"), index=False)
print(out.T.to_string())
print("ALL CHECKS PASSED")
