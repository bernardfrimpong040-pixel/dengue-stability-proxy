"""
f_make_tables.py  --  number macros for the Stage 5 (figures) report
===================================================================
Reads the data files written by the figure scripts and the analysis scripts, and
writes papers/tables/f_numbers.tex, so every number in a figure caption traces to a
file written by a script.
Checks: N1 inputs present; N2 the window slope recomputed from f1_canada_window.csv
equals the running estimate stored in f1_canada_weekly.csv; N3 the fold changes are
positive and the country counts match the figure (29 reporting, 30 analysed).
Run from the project root (after f1-f5):  python scripts/f_make_tables.py
"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_core as dc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables"); os.makedirs(TAB, exist_ok=True)
fs = ["f1_canada_weekly.csv", "f1_canada_window.csv", "f2_theory_curves.csv", "f3_ranking_boxes.csv",
      "f4_forest_rows.csv", "f5_testing_volume.csv", "f5_fold_change.csv", "s4_site_results.csv", "s4_seasons.csv"]
for f in fs:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP N1: missing {f} (run the figure scripts first)")
WK, WIN, CUR, BOX, ROWS, VOL, FOLD, SR, SE = (pd.read_csv(os.path.join(DER, f)) for f in fs)

yw = np.append(WIN.y_t.to_numpy(), WIN.y_t_plus_1.iloc[-1])
slope = dc.lambda_window(yw)
end_week = pd.Timestamp(WIN.week_t.iloc[-1]) + pd.Timedelta(weeks=1)
stored = WK.loc[pd.to_datetime(WK.week) == end_week, "lambda_hat_t"].iloc[0]
if not np.isclose(slope, stored):
    sys.exit("STOP N2: window slope differs from the stored running estimate")
if (FOLD.fold_2017_2019 <= 0).any() or VOL.country.nunique() != 29 or len(ROWS) != 30:
    sys.exit("STOP N3: unexpected fold changes or country counts")

can = SR[(SR.analysis == "main") & (SR.site == "Canada")].iloc[0]
cse = SE[(SE.analysis == "main") & (SE.site == "Canada")]
b30 = BOX[(BOX.level == 250) & (BOX.c == 1.0)].set_index("estimator")
b0 = BOX[(BOX.level == 250) & (BOX.c == 0.0)].set_index("estimator")
mac = {
    "FCanR": f"{can.r_lam_mean:.2f}", "FCanN": int(can.n),
    "FCanFirst": int(cse.season.min()), "FCanLast": int(cse.season.max()),
    "FCanSizeMin": f"{cse['size'].min() / 1000:.0f}", "FCanSizeMax": f"{cse['size'].max() / 1000:.0f}",
    "FWinSlope": f"{slope:.2f}",
    "FBlockBelow": f"{100 * (WK.loc[WK.in_block, 'lambda_hat_t'] < 1).mean():.0f}",
    "FBlockMax": f"{WK.loc[WK.in_block, 'lambda_hat_t'].max():.2f}",
    "FFoldEarly": f"{FOLD.fold_2017_2019.median():.1f}", "FFoldLate": f"{FOLD.fold_2023_2025.median():.1f}",
    "FFoldN": int(len(FOLD)), "FFoldLateN": int(FOLD.fold_2023_2025.notna().sum()),
    "FVolN": int(VOL.country.nunique()),
    "FRankLamHi": f"{b30.loc['lam_mean', 'mean']:.2f}", "FRankIHi": f"{b30.loc['mean_I', 'mean']:.2f}",
    "FRankMcHi": f"{b30.loc['m_c', 'mean']:.2f}", "FRankIConst": f"{b0.loc['mean_I', 'mean']:.2f}",
    "FRankLamConst": f"{b0.loc['lam_mean', 'mean']:.2f}",
}
with open(os.path.join(TAB, "f_numbers.tex"), "w") as h:
    h.write("% written by scripts/f_make_tables.py -- do not edit by hand\n")
    for k, v in mac.items():
        h.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(mac); print("ALL CHECKS PASSED")
