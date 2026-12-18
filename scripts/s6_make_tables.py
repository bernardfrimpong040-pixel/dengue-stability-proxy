"""
s6_make_tables.py  --  tables and number macros for the review-stage analyses (Stage 8)
======================================================================================
Reads data/derived/s6_testing_pooled.csv, s6_testing_sites.csv, s6_pooling_robustness.csv,
s6_sim_grid.csv, s6_citation_screen.csv (written by the s6_* scripts) and
s3_flu_usability.csv, s5_holdout_sites.csv.
Writes papers/tables/s6_testing_table.tex, s6_pooling_table.tex (longtable),
s6_sim_table.tex and s6_numbers.tex.
Checks: G1 inputs present; G2 the testing verdict recorded by s6_testing_adjustment.py
equals the rule recomputed here; G3 the simulation counts add up (scenarios with c > 0
are 54, with c = 0 are 27).
Run from the project root:  python scripts/s6_make_tables.py
"""
import os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DER = os.path.join(ROOT, "data", "derived")
TAB = os.path.join(ROOT, "papers", "tables"); os.makedirs(TAB, exist_ok=True)


def tex_minus(s):
    """True minus signs (\\ensuremath{-}) for negative numbers; dates untouched."""
    return re.sub(r"(?<![\w$.])-(?=\d)", r"\\ensuremath{-}", s)


fs = ["s6_testing_pooled.csv", "s6_testing_sites.csv", "s6_pooling_robustness.csv", "s6_sim_grid.csv",
      "s6_citation_screen.csv", "s3_flu_usability.csv", "s5_holdout_sites.csv",
      "s6_theory_decline.csv", "s6_theory_decline_weeks.csv"]
for f in fs:
    if not os.path.isfile(os.path.join(DER, f)):
        sys.exit(f"STOP G1: missing {f}")
TP, TS, PR, SG, CS, US, HO, _, _ = (pd.read_csv(os.path.join(DER, f)) for f in fs)
NM = {"lam_mean": r"$\langle\hat\lambda\rangle$", "mean_I": r"$\langle I\rangle$", "G_hat": r"$\hat G$"}
ci = lambda r, lo, hi: f"{r:.2f} [{lo:.2f}, {hi:.2f}]"


def row(df, **kw):
    g = df
    for k, v in kw.items():
        g = g[g[k] == v]
    if len(g) != 1:
        sys.exit(f"STOP: expected one row for {kw}, found {len(g)}")
    return g.iloc[0]


# G2: testing verdict
a = TP[TP.set == "all"]
mech_ok = all(row(a, analysis="mechanism", quantity=q).lo95 > 0 for q in ["logsize_vs_T", "logI_vs_B"])
adj = {p: row(a, analysis="given_testing", quantity=p) for p in ["lam_mean", "mean_I"]}
keeps = any(adj[p].pooled >= 0.30 and adj[p].lo95 > 0 for p in adj)
gone = all(adj[p].pooled < 0.30 and adj[p].lo95 <= 0 for p in adj)
v = "NOT SUPPORTED" if keeps else ("SUPPORTED" if (mech_ok and gone) else "UNCLEAR")
if v != TP.verdict_all30.iloc[0]:
    sys.exit("STOP G2: testing verdict differs from the recorded one")

# ---------------------------------------------------------------- testing table
L = [r"\begin{tabular}{@{}l l l l l l@{}}", r"\toprule",
     r"Quantity & Correlation & Main & Held-out & All & Original protocol\\", r"\midrule"]
for q, lab in [("logsize_vs_T", r"$\log$ size vs $\log$ tests (outcome weeks)"),
               ("logI_vs_B", r"$\log\langle I\rangle$ vs $\log$ tests (assessment weeks)"),
               ("lam_vs_B", r"$\langle\hat\lambda\rangle$ vs $\log$ tests (assessment weeks)")]:
    vals = [row(TP, set=s, analysis="mechanism", quantity=q) for s in ["main", "holdout", "all", "main_RS"]]
    L.append(f"{lab} & Pearson & " + " & ".join(ci(x.pooled, x.lo95, x.hi95) for x in vals) + r"\\")
L.append(r"\midrule")
for kind, lab in [("raw_same_seasons", "Raw (same seasons)"), ("given_testing", "Given tests"),
                  ("given_testing_and_year", "Given tests and year")]:
    for p in ["lam_mean", "mean_I", "G_hat"]:
        vals = [row(TP, set=s, analysis=kind, quantity=p) for s in ["main", "holdout", "all", "main_RS"]]
        L.append(f"{NM[p]} vs size & {lab} & " + " & ".join(ci(x.pooled, x.lo95, x.hi95) for x in vals) + r"\\")
    if kind != "given_testing_and_year":
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s6_testing_table.tex"), "w").write(tex_minus(("\n".join(L) + "\n").replace("-0.00", "0.00")))

# ---------------------------------------------------------------- pooling robustness table
AN = {"main": "Main", "positivity": "Positivity", "RS_flu_windows": "Original protocol", "holdout": "Held-out",
      "all30": "All 30", "testing_main": "Main, tests", "testing_holdout": "Held-out, tests", "testing_main_RS": "Original protocol, tests",
      "testing_all": "All, tests"}
KD = {"raw": "raw", "given_year": "given year", "given_testing": "given tests"}
L = [r"\begin{longtable}{@{}l l l r l l r@{}}",
     r"\caption{Pooled correlations of the main, original-window, positivity, held-out and 30-country analyses (raw and given season year) and of the first testing adjustment, under three methods: DerSimonian--Laird (DL) interval, Hartung--Knapp--Sidik--Jonkman (HKSJ) interval and a two-sided permutation $p$-value for a pooled correlation of zero (5\,000 within-country shuffles of the outcome or, with covariates, of its residuals). File \texttt{data/derived/s6\_pooling\_robustness.csv}.}\label{tab:s-pool}\\",
     r"\toprule", r"Analysis & Correlation & Predictor & $k$ & DL: $r$ [95\,\% interval] & HKSJ interval & $p_{\rm perm}$\\",
     r"\midrule", r"\endfirsthead", r"\toprule",
     r"Analysis & Correlation & Predictor & $k$ & DL: $r$ [95\,\% interval] & HKSJ interval & $p_{\rm perm}$\\",
     r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
for _, r in PR.iterrows():
    pp = "$<$0.001" if r.p_perm < 0.001 else f"{r.p_perm:.3f}"
    L.append(f"{AN[r.analysis]} & {KD[r.correlation]} & {NM[r.predictor]} & {int(r.sites)} & "
             f"{ci(r.dl, r.dl_lo, r.dl_hi)} & [{r.hk_lo:.2f}, {r.hk_hi:.2f}] & {pp}\\\\")
L.append(r"\end{longtable}")
open(os.path.join(TAB, "s6_pooling_table.tex"), "w").write(tex_minus(("\n".join(L) + "\n").replace("-0.00", "0.00")))

# ---------------------------------------------------------------- simulation summary table
L = [r"\begin{tabular}{@{}r r c c c c@{}}", r"\toprule",
     r"Median count & $c$ & $\langle\hat\lambda\rangle$ & $\langle I\rangle$ & $\hat G$ & $\langle\hat\lambda\rangle$ beats $\langle I\rangle$\\",
     r"\midrule"]
for lev in [5, 30, 250]:
    for c in [0.0, 0.5, 1.0]:
        g = SG[(SG.level == lev) & (SG.c == c)]
        f = lambda col: f"{g[col].mean():.2f} ({g[col].min():.2f}\\textendash{{}}{g[col].max():.2f})"   # en dash as a command, so tex_minus leaves it alone
        L.append(f"{lev} & {c:g} & {f('rs_lam')} & {f('rs_meanI')} & {f('rs_G')} & "
                 f"{int((g.adv_lam_minus_I > 0).sum())} of {len(g)}\\\\")
    if lev != 250:
        L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]
sim_tex = tex_minus("\n".join(L) + "\n")
if "-\\ensuremath" in sim_tex:                       # G4: no range was turned into a minus sign
    sys.exit("STOP G4: a range in the simulation table was read as a minus sign")
open(os.path.join(TAB, "s6_sim_table.tex"), "w").write(sim_tex)

# ---------------------------------------------------------------- citation-screen table
CAT = {"cites_only": "Cites the paper only", "applies_proxy": "Uses the proxy as a susceptibility measure",
       "tests_proxy": "Tests, extends or critiques the estimator"}
LEV = {"title": "title", "abstract": "abstract", "full_text": "full text"}
L = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
     r"Category & Title & Abstract & Full text & Total\\", r"\midrule"]
cs = CS[CS.category != "all"]
for c in ["cites_only", "applies_proxy", "tests_proxy"]:
    g = cs[cs.category == c].set_index("screened_from").works
    vals = [int(g.get(l, 0)) for l in ["title", "abstract", "full_text"]]
    L.append(f"{CAT[c]} & " + " & ".join(map(str, vals)) + f" & {sum(vals)}\\\\")
L += [r"\midrule", f"All & & & & {int(CS[CS.category == 'all'].works.iloc[0])}\\\\", r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "s6_citation_table.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- macros
var, steady = SG[SG.c > 0], SG[SG.c == 0]
if len(var) != 54 or len(steady) != 27:
    sys.exit("STOP G3: unexpected number of scenarios")
var_hi = var[var.level >= 30]
mac = {"TTverdict": v.lower(), "TTn": int(row(TP, set="all", analysis="given_testing", quantity="lam_mean").sites),
       "TTnMain": int(row(TP, set="main", analysis="given_testing", quantity="lam_mean").sites),
       "TTnHold": int(row(TP, set="holdout", analysis="given_testing", quantity="lam_mean").sites)}
for q, k in [("logsize_vs_T", "SizeT"), ("logI_vs_B", "IB"), ("lam_vs_B", "LamB")]:
    x = row(TP, set="all", analysis="mechanism", quantity=q)
    mac[f"TT{k}"], mac[f"TT{k}Lo"], mac[f"TT{k}Hi"] = f"{x.pooled:.2f}", f"{x.lo95:.2f}", f"{x.hi95:.2f}"
for kind, kk in [("raw_same_seasons", "Raw"), ("given_testing", "Adj"), ("given_testing_and_year", "AdjY")]:
    for p, pk in [("lam_mean", "Lam"), ("mean_I", "I"), ("G_hat", "G")]:
        for s, sk in [("all", ""), ("main", "Main"), ("holdout", "Hold"), ("main_RS", "RS")]:
            x = row(TP, set=s, analysis=kind, quantity=p)
            mac[f"TT{kk}{pk}{sk}"] = f"{x.pooled:.2f}"
            mac[f"TT{kk}{pk}{sk}Lo"] = f"{x.lo95:.2f}"
            mac[f"TT{kk}{pk}{sk}Hi"] = f"{x.hi95:.2f}"
x = row(TP, set="main_RS", analysis="given_testing", quantity="lam_mean")
mac["TTAdjLamRSLoExact"] = f"{x.lo95:.3f}"                 # the interval only just includes 0
mac["TTnRS"] = int(x.sites)
mac["TTAdjYGHoldK"] = int(row(TP, set="holdout", analysis="given_testing_and_year", quantity="G_hat").sites)
# how closely testing volume follows season year within a country (median Pearson r over the
# countries that enter the adjustment, original influenza windows); this is why adjusting for
# testing alone or for year alone leaves part of a shared trend in place
TS = pd.read_csv(os.path.join(DER, "s6_testing_seasons.csv")).dropna(subset=["logB", "logT"])
_yr = [(np.corrcoef(g.season, g.logB)[0, 1], np.corrcoef(g.season, g.logT)[0, 1])
       for _, g in TS[TS.set == "main_RS"].groupby("country") if len(g) >= 6]
if len(_yr) != mac["TTnRS"]:
    sys.exit("STOP G5: the year-testing correlation used a different set of countries")
mac["TTyrB"], mac["TTyrT"] = f"{np.median([a for a, _ in _yr]):.2f}", f"{np.median([b for _, b in _yr]):.2f}"
mac["PRrows"] = len(PR); mac["PRchanged"] = int(PR.changes.sum())
mac["PRgenChanged"] = int((PR.generalises_dl != PR.generalises_hk).sum())
for an, kd, p, k in [("main", "raw", "lam_mean", "MainLam"), ("main", "raw", "mean_I", "MainI"),
                     ("holdout", "given_year", "G_hat", "HoldG"), ("holdout", "raw", "lam_mean", "HoldLam"),
                     ("testing_all", "given_testing", "lam_mean", "TestLam"),
                     ("testing_main_RS", "given_testing", "lam_mean", "TestRSLam"),
                     ("RS_flu_windows", "given_year", "lam_mean", "RSyearLam")]:
    x = row(PR, analysis=an, correlation=kd, predictor=p)
    mac[f"PR{k}HkLo"], mac[f"PR{k}HkHi"] = f"{x.hk_lo:.2f}", f"{x.hk_hi:.2f}"
    mac[f"PR{k}DlLo"], mac[f"PR{k}DlHi"] = f"{x.dl_lo:.2f}", f"{x.dl_hi:.2f}"
    mac[f"PR{k}Perm"] = ("$<$0.001" if x.p_perm < 0.001 else f"{x.p_perm:.3f}" if x.p_perm < 0.01
                         else f"{x.p_perm:.2f}")
mac.update({"SGn": len(SG), "SGvarN": len(var), "SGvarWins": int((var.adv_lam_minus_I > 0).sum()),
            "SGvarHiN": len(var_hi), "SGvarHiWins": int((var_hi.adv_lam_minus_I > 0).sum()),
            "SGvarHiMin": f"{var_hi.adv_lam_minus_I.min():.2f}", "SGvarHiMax": f"{var_hi.adv_lam_minus_I.max():.2f}",
            "SGlowMin": f"{var[var.level == 5].adv_lam_minus_I.min():.2f}",
            "SGlowMax": f"{var[var.level == 5].adv_lam_minus_I.max():.2f}",
            "SGsteadyN": len(steady), "SGsteadyIWins": int((steady.adv_lam_minus_I < 0).sum()),
            "SGgLow": f"{SG[SG.level == 5].rs_G.mean():.2f}", "SGgMid": f"{SG[SG.level == 30].rs_G.mean():.2f}",
            "SGgHigh": f"{SG[SG.level == 250].rs_G.mean():.2f}",
            "SGlamLow": f"{SG[SG.level == 5].rs_lam.mean():.2f}"})
cs_all = int(CS[CS.category == "all"].works.iloc[0])
mac.update({"CSn": cs_all,
            "CSapply": int(CS[CS.category == "applies_proxy"].works.sum()),
            "CStest": int(CS[CS.category == "tests_proxy"].works.sum()),
            "CStitle": int(CS[CS.screened_from == "title"].works.sum())})
ho_med = US[US.country.isin(HO.country)].median_count_in_blocks
main_med = US[US.usable].median_count_in_blocks
mac.update({"HOmedCount": f"{ho_med.median():.0f}", "MainMedCount": f"{main_med.median():.0f}"})
# precision of G_hat: with Poisson counts of mean mu, Var(log y) ~ 1/mu (delta method), so the
# least-squares slope over n = 28 weeks has standard error sqrt(12 / (n (n^2 - 1)) / mu)
NW = 28
se_slope = lambda mu: float(np.sqrt(12.0 / (NW * (NW ** 2 - 1)) / mu))
s4s = pd.read_csv(os.path.join(DER, "s4_seasons.csv"))
gm = s4s[(s4s.analysis == "main") & (s4s.disease == "influenza")].G_hat
gh = pd.read_csv(os.path.join(DER, "s5_holdout_seasons.csv")).G_hat
mac.update({"GseHold": f"{se_slope(ho_med.median()):.3f}", "GseMain": f"{se_slope(main_med.median()):.3f}",
            "GmedMain": f"{gm.median():.3f}", "GiqrMainLo": f"{gm.quantile(0.25):.3f}",
            "GiqrMainHi": f"{gm.quantile(0.75):.3f}", "GsdMain": f"{gm.std():.3f}",
            "GmedHold": f"{gh.median():.3f}", "GsdHold": f"{gh.std():.3f}", "NWblock": NW})
# where the assessment windows lie: share of seasons whose counts fall over the window
h5 = pd.read_csv(os.path.join(DER, "s5_holdout_seasons.csv"))
for an, dis, k in [("main", "influenza", "Main"), ("RS_flu_windows", "influenza", "RS"), ("main", "dengue", "Den")]:
    g = s4s[(s4s.analysis == an) & (s4s.disease == dis)]
    mac[f"Fall{k}"] = f"{100 * np.mean(g.G_hat < 0):.0f}"
    mac[f"Gmed{k}"] = f"{g.G_hat.median():.3f}"
mac["FallHold"] = f"{100 * np.mean(h5.G_hat < 0):.0f}"
lm = s4s[(s4s.analysis == "main") & (s4s.disease == "influenza")].lam_mean
mac["LamMedMain"] = f"{lm.median():.2f}"
DC = pd.read_csv(os.path.join(DER, "s6_theory_decline.csv"))
DW = pd.read_csv(os.path.join(DER, "s6_theory_decline_weeks.csv"))
hi, lo = DW[DW.reports >= 300], DW[DW.reports <= 45]
mac.update({"DecErr": f"{DC.abs_err.max():.4f}", "DecHiMax": f"{hi.lam_minus_m.abs().max():.2f}",
            "DecHiImp": f"{100 * (hi.I / hi.lam_t).max():.0f}", "DecLoMin": f"{lo.lam_minus_m.min():.2f}",
            "DecLoMax": f"{lo.lam_minus_m.max():.2f}", "DecLoImpMin": f"{100 * (lo.I / lo.lam_t).min():.0f}",
            "DecLoImpMax": f"{100 * (lo.I / lo.lam_t).max():.0f}", "DecScen": DC.groupby(["s", "F"]).ngroups})
with open(os.path.join(TAB, "s6_numbers.tex"), "w") as h:
    h.write("% written by scripts/s6_make_tables.py -- do not edit by hand\n")
    for k, val in mac.items():
        h.write(tex_minus(f"\\newcommand{{\\{k}}}{{{val}}}\n".replace("{-0.00}", "{0.00}")))
print(mac); print("ALL CHECKS PASSED")
