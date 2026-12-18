# Inter-outbreak stability as a proxy for the susceptible pool

Code, derived data and manuscript for:

> B. Frimpong, *Inter-outbreak stability as a proxy for the susceptible pool: in WHO influenza
> surveillance its predictive skill could not be separated from growth in testing*.
> Submitted to the Journal of the Royal Society Interface.

* **Archive:** Zenodo, doi:[10.5281/zenodo.25385342](https://doi.org/10.5281/zenodo.25385342) (all versions).
* **Registered prospective protocol:** OSF, doi:[10.17605/OSF.IO/AETYJ](https://doi.org/10.17605/OSF.IO/AETYJ).
* **Paper source:** `papers/ms_manuscript.tex` and the electronic supplementary material `papers/ms_supplement.tex`,
  with `papers/ms_preamble.tex`, `papers/ms_references.bib`, the tables in `papers/tables/` (written by the
  scripts) and the figures in `images/`. `build_all.ps1` compiles them.

## What the study does

Rypdal and Sugihara (Nat Commun 2019) proposed that a simple estimator of stability between outbreaks
tracks the pool of susceptible people and so predicts the next season's size. This project derives
what the estimator measures in a branching process with imports and imperfect reporting, then tests
the proxy on WHO FluNet influenza data from 30 countries: against mean incidence, after adjustment
for the number of specimens tested, against design-matched simulations, and in forecasts.

## Why the repository is called *dengue*-stability-proxy

The project began with dengue, the lead example of the original paper. Only 4 dengue series met the
pre-specified data rules (at least 15 were required), so the main analysis moved to influenza
(stage 3a below). The dengue results are reported in the supplementary material.

## How to rebuild

1. Download the WHO FluNet export into `data/raw/flunet/` (not redistributed; see `LICENSE-DATA.md`).
2. `pip install -r requirements.txt`
3. Run the scripts in the order given in each stage below; every script stops if a built-in check fails.
4. On Windows, `powershell -ExecutionPolicy Bypass -File .\build_all.ps1` compiles the papers and runs
   `scripts/m_check_manuscript.py`, which checks the documents against each other and the journal's limits.

## What is and is not in this repository

From version 1.3 the repository holds only what is needed to rerun the analysis and rebuild the paper:
code, data, the LaTeX source of the manuscript and supplement, the tables and figures, the registered
prospective protocol, and the dated stage reports as PDFs (`papers/ds_stage*.pdf`), which the paper cites as the
record of what was specified before each analysis (their LaTeX sources are in the repository's history). Kept privately: the cover letter and media summary,
the compiled PDFs of the paper, the AI-assisted pre-submission reviews and the author's responses to
them (see the paper's Declaration of AI use), the combined stage PDF, and copies of the original paper
(`papers/sources/`), which is available from its publisher.

## Licences
* Code (`scripts/`, `build_all.ps1`): MIT licence, see `LICENSE`.
* Derived files follow the terms of the data they come from: simulation- and theory-only files CC BY 4.0;
  FluNet-derived files WHO dataset terms (public health use, attribution, no commercial promotion);
  OpenDengue-derived files CC BY-SA 4.0; NOAA-derived summaries licence unconfirmed. Raw WHO FluNet and
  NOAA data are not redistributed; the OpenDengue extracts (CC BY 4.0) and the OpenAlex list of citing
  works (CC0) are included unchanged. Details and file lists: `LICENSE-DATA.md`.

---

# Development history

The sections below record the project stage by stage, as it was built.

## Stage 1 (research only)

* `papers/ds_stage1_research_report.pdf` -- survey, gate review, data audit, questions.
* `papers/ds_master_all_in_one.pdf` -- combined PDF of all stages so far (kept privately from version 1.3).
* `scripts/s1_inspect_data.py` -- audits the downloaded data (6 built-in checks).
* `scripts/s1_make_tables.py` -- writes the report's tables from the audit files.
* `data/raw/opendengue_v1_4/` -- OpenDengue V1.4 release zips (Clarke et al. 2024; CC BY-SA per the data paper).
  Cite: Clarke et al., Sci Data 11:296 (2024), doi:10.1038/s41597-024-03120-7, and the dataset, doi:10.6084/m9.figshare.24259573.
* `data/raw/noaa_dengue_challenge/` -- San Juan and Iquitos series (NOAA Dengue Forecasting Project, via
  github.com/lrjohnson0/vbdcast, commit df871e2). Licence not confirmed: excluded from git by `.gitignore`.
* `data/derived/` -- files written by the scripts; `s1_pubmed_topic_counts.csv` is a log of PubMed
  searches made on 2026-12-12 (prefix: the five journals J Theor Biol, Bull Math Biol, J Math Biol,
  Math Biosci, J R Soc Interface joined by OR; publication date 2024 onward).

Run order (from this folder): `python scripts/s1_inspect_data.py` then `python scripts/s1_make_tables.py`.
* `data/raw/flunet/` -- WHO FluNet export (VIW_FNT.csv) and field list, downloaded by Bernard 2026-12-12.
  Cite: Global Influenza Surveillance and Response System (GISRS), WHO, FluNet. Excluded from git until WHO terms are confirmed.
* `papers/sources/` -- Rypdal & Sugihara (2019) paper (CC BY 4.0), supplementary information and reporting summary.

## Stage 2a (journal study, mathematics, figure plan, pilot pass marks)
* `papers/ds_stage2a_plan_report.pdf` -- full derivations (Theorem 1, Propositions 1-2, Corollary 1), figure plan, pilot pass marks.
* `scripts/s2_check_estimator_theory.py` -- numerical check of the algebra (checks T1-T4); writes `data/derived/s2_theorem_check.csv`.
* `scripts/s2_make_tables.py` -- writes the Stage 2a table and number macros (checks S1-S3).
Run order: s1_inspect_data.py, s1_make_tables.py, s2_check_estimator_theory.py, s2_make_tables.py.

## Stage 2b (pilot, go/no-go)
* `papers/ds_stage2b_pilot_report.pdf` -- verdicts P1-P4, decision (NO-GO as designed), options.
* `scripts/ds_core.py` -- shared estimators with a self-test (run it directly to test).
* `scripts/s2b_pilot_sanjuan.py` (P2), `s2b_pilot_multisite.py` (P3 + first look),
  `s2b_pilot_simulation.py` (P4), `s2b_make_tables.py` (tables for the report).
Full run order: s1_inspect_data, s1_make_tables, s2_check_estimator_theory, s2_make_tables,
ds_core, s2b_pilot_sanjuan, s2b_pilot_multisite, s2b_pilot_simulation, s2b_make_tables.
Requires scipy (added to requirements.txt).

## Stage 3a (re-scoped project: gates P3-flu and P5)
* `papers/ds_stage3a_gates_report.pdf` -- P3-flu (15 usable FluNet countries) and P5 (Theorem 2, Propositions 3-4, checks).
* `scripts/ds_seasons.py` -- season construction shared by the multi-site analyses (copied from the dengue pilot).
* `scripts/s3_flu_usability.py` (P3-flu), `s3_theory_rising.py` (P5), `s3_make_tables.py` (report tables).
Full run order now: s1_inspect_data, s1_make_tables, s2_check_estimator_theory, s2_make_tables, ds_core,
s2b_pilot_sanjuan, s2b_pilot_multisite, s2b_pilot_simulation, s2b_make_tables,
s3_flu_usability, s3_theory_rising, s3_make_tables.

## Stage 3b (main analysis)
* `papers/ds_stage3b_main_report.pdf` -- pre-registered results, exploratory trend check, held-out test rules.
* `scripts/s4_main_analysis.py` (main test), `s4b_trend_diagnostic.py` (exploratory), `s4_make_tables.py`.
Full run order: as Stage 3a, then s4_main_analysis, s4b_trend_diagnostic, s4_make_tables.

## Stage 4 (held-out confirmatory test)
Report: `papers/ds_stage4_holdout_report.pdf`. Combined PDF: `papers/ds_master_all_in_one.pdf`.
* `scripts/s5_holdout_test.py` -- pre-registered test on the 15 held-out FluNet countries (checks H1-H5).
* `scripts/s5_make_tables.py` -- Stage 4 tables and number macros (checks G1-G3).
Full run order: as Stage 3b, then s5_holdout_test, s5_make_tables.

## Stage 5 (publication figures)
Report: `papers/ds_stage5_figures_report.pdf`. Figures: `images/fig1_estimator.png` ... `images/fig5_trends.png`
(175 mm wide, 400 dpi, J R Soc Interface double column).
* `scripts/fig_common.py` -- shared style and layout checks L1-L6 (size, text >= 7 pt, nothing outside, no overlaps, nothing over data).
* `scripts/f1_estimator.py`, `f2_theory.py`, `f3_ranking.py`, `f4_forest.py`, `f5_trends.py` -- one script per figure, each with its own data checks.
* `scripts/f_make_tables.py` -- caption numbers (checks N1-N3).
Full run order: as Stage 4, then f1_estimator, f2_theory, f3_ranking, f4_forest, f5_trends, f_make_tables.

## Stage 6 (manuscript and supplementary material)
Manuscript: `papers/ms_manuscript.pdf`; supplement: `papers/ms_supplement.pdf`; notes and decisions: `papers/ds_stage6_manuscript_report.pdf`.
Sources: `papers/ms_manuscript.tex`, `ms_supplement.tex`, `ms_preamble.tex`, `ms_references.bib` (clean list, every DOI checked).
Build order (cross-references between the two documents): supplement, manuscript, each with pdflatex, bibtex, pdflatex; then both once more.
* `scripts/m_check_manuscript.py` -- quality checks of the built PDFs (Q1-Q8: references resolved, abstract <= 200 words, keywords, every figure/table cited, DOIs, forbidden phrases, files present; warnings W1-W3).

## Stage 7 (final read, cover letter, submission checklist)
Report: `papers/ds_stage7_submission_report.pdf`. Cover letter: `papers/ms_cover_letter.tex`/`.pdf`; media summary: `papers/ms_media_summary.txt` (<= 100 words).
`scripts/m_check_manuscript.py` now also checks the media summary length and that the cover letter is built (Q9).

## Stage 8 (review-stage analyses and restructured manuscript)
Report: `papers/ds_stage8_review_report.pdf` (what was asked, results of the six gaps, errata, decisions).
Manuscript and supplement were rewritten so that the main text carries the key derivation of every result.
New scripts:
* `scripts/s6_citation_screen.py` -- recounts the coded list of works citing Rypdal & Sugihara (OpenAlex, 13 Dec 2026).
* `scripts/s6_testing_adjustment.py` -- partial correlations given specimens tested (and season year).
* `scripts/s6_pooling_robustness.py` -- every pooled value with HKSJ intervals and permutation tests (needs s6_testing_adjustment).
* `scripts/s6_sim_robustness.py` -- the 81-scenario simulation grid.
* `scripts/s6_theory_decline.py` -- Corollary 2 (lambda_t = A_t m_t + I_t) and Theorem 2 on falling blocks.
* `scripts/s6_make_tables.py` -- Stage 8 tables and number macros.
* `scripts/fs1_sim_grid.py` -- Figure S1.
* `scripts/m_check_algebra.py` -- symbolic (SymPy) check of every algebraic step of the theory.
`scripts/f5_trends.py` now reads `data/derived/s6_testing_pooled.csv`, so the figures run after the s6 scripts.

Full run order (from this folder):
s1_inspect_data, s1_make_tables, s2_check_estimator_theory, s2_make_tables, ds_core,
s2b_pilot_sanjuan, s2b_pilot_multisite, s2b_pilot_simulation, s2b_make_tables,
s3_flu_usability, s3_theory_rising, s3_make_tables, s4_main_analysis, s4b_trend_diagnostic,
s4_make_tables, s5_holdout_test, s5_make_tables,
s6_citation_screen, s6_testing_adjustment, s6_pooling_robustness, s6_sim_robustness,
s6_theory_decline, s6_make_tables,
s7_protocols, s7_robustness, s7_sim_decline, s7_make_tables,
s8_sim_fullseason, s8_data_checks, s8_small_counts, "s9_prospective backtest", "s9_prospective freeze",
s10_primary, s10_specimen_audit, s11_matched_sim, s11_data_sensitivity, s8_make_tables,
s12_checks, s12_matched_sensitivity, s12b_matched_reporting, s12_make_tables,
f1_estimator, f2_theory, f3_ranking, f4_forest, f5_trends, fs1_sim_grid, fs2_causal_diagram, f_make_tables,
m_check_algebra; then build the documents, then m_check_manuscript. Optional: rerun everything in an empty copy and
compare with `python scripts/m_compare_copies.py PATH_TO_COPY`.
Build order: ms_supplement, ms_manuscript (pdflatex, bibtex, pdflatex each), both twice more; then ms_cover_letter,
ms_response_reviews (after the manuscript and supplement), the stage reports, and ds_master_all_in_one last.
Python packages: numpy, pandas, scipy, matplotlib, pypdf, sympy, statsmodels.

## Stage 9 (referee-proofing: fair test, pre-season testing, forward-in-time test)
Report: `papers/ds_stage9_referee_report.pdf`.
* `scripts/s7_protocols.py` -- seasons for three protocols (main, original influenza, dynamic onset) in all 30 countries.
* `scripts/s7_robustness.py` -- pre-season testing adjustment (primary), proxy-vs-mean-incidence bootstrap,
  log outcome, shuffle and circular-shift nulls, forward-in-time test on seasons after Nov 2016.
* `scripts/s7_sim_decline.py` -- ranking of the susceptible pool on falling counts.
* `scripts/s7_make_tables.py` -- Stage 9 tables and macros.
`scripts/f5_trends.py` now reads `data/derived/s7_pooled.csv`, so the s7 scripts run before the figures (order above).

## Stage 10 (sealing: coupled simulation, subtype, small counts, forecasts, prospective test)
Report: `papers/ds_stage10_report.pdf`. Prospective protocol to register: `papers/ds_prospective_protocol.pdf`.
* `scripts/s8_sim_fullseason.py` -- multi-year coupled model (depletion + yearly partial reset), seasons built as for FluNet.
* `scripts/s8_data_checks.py` -- influenza A/B and subtype analyses, equivalence tests, m_c on data, zero-window seasons.
* `scripts/s8_small_counts.py` -- bias of the proxy at 1-30 reports per week.
* `scripts/s9_prospective.py` -- `backtest` (out-of-sample forecasts after Nov 2016), `freeze` (frozen forecasts + SHA-256),
  `evaluate PATH` (score frozen forecasts on a later FluNet export; refuses while outcomes are incomplete).
* `scripts/s8_make_tables.py` -- Stage 10 tables and macros.
* `scripts/flunet_io.py` -- validated weekly specimen counts (a week's specimens are missing if any source reporting
  positives reports fewer specimens); used by every script that reads specimens.
* `scripts/s10_specimen_audit.py` -- counts the country-weeks the validation changed.
* `scripts/s10_primary.py` -- the seven primary tests with Holm's adjustment, and the mixed-model sensitivity analysis.
Second-review changes: coupled model with strain, endogenous-testing and no-coupling scenarios analysed with the data's
adjustments; lag-bias null for the previous season's size; forecasts use only information available at forecast time
(baseline B + P_known, log mean incidence); the freeze covers only seasons whose onset follows the data and also hashes
the code; power analysis (`s9_power.csv`).
Note: `s9_prospective freeze` depends on the current FluNet export; rerunning it on the same export reproduces the same hash.

## Stage 11 (third independent review: design-matched simulation, honest power, sensitivity analyses)
Report: `papers/ds_stage11_report.pdf`; review: an AI-generated pre-submission review written during the project (kept privately; not a
report from the journal's referees).
* `scripts/s11_matched_sim.py` -- the coupled model simulated country by country to match the data (season years,
  2020-22 gap, count level, testing trajectory, onset-timing spread) and pooled exactly as the data (200 replicate
  panels); scenarios coupled, uncoupled and testing artefact (pool carries no signal). About 60 minutes.
* `scripts/s11_data_sensitivity.py` -- high-count countries only, first differences, test positivity in all 30 countries.
* `scripts/s8_sim_fullseason.py` now uses calendar-periodic transmission (seasons stay aligned with ISO-week onsets).
* `scripts/s9_prospective.py` -- power by a two-stage bootstrap with model-anchored effects; a real look-ahead test (X2);
  each freeze writes a new dated file and appends to `s9_frozen_hash_log.csv` (X5: frozen files never change).
* `scripts/f5_trends.py` -- panel b now shows the 30-country values of the original influenza protocol and positivity.

## Stage 12 (three pre-submission reviews, 14 December 2026)
Response: `papers/ms_response_reviews.pdf` lists every point of the three reviews and what changed.
* `scripts/s12_checks.py` -- the exact identity for the estimator, the exact growth term of Proposition 4, the limits
  under negative-binomial reporting (symbolic and Monte Carlo), the direction of the reporting effect, power of the
  prospective test re-anchored on adjusted model values (imports the registered `s9_prospective.py` without changing
  it and checks that it reproduces `s9_power.csv` exactly), the size of the matched model's reporting factor,
  results by country group and heterogeneity statistics. Under a minute.
* `scripts/s12_matched_sensitivity.py` -- the matched simulation with a looser link between testing and counts
  (partial pass-through of testing into reporting, tuned to the data's raw association of mean incidence; weaker
  incidence-driven testing). About 30 minutes; saves after each protocol.
* `scripts/s12b_matched_reporting.py` -- the matched simulation with overdispersed reports (negative binomial,
  size 5) and with ascertainment drifting within seasons. About 25 minutes; saves after each protocol.
* `scripts/s12_make_tables.py` -- macros and supplementary tables of Stage 12.
* `scripts/fs2_causal_diagram.py` -- the causal diagram of the testing adjustment (supplementary figure).
* `scripts/s7_make_tables.py`, `scripts/s8_make_tables.py` -- readable labels in the supplementary tables; the matched
  table now shows the primary adjustment (given B) beside given B and year. Numbers unchanged.
* `scripts/f1_estimator.py` -- panel titles aligned with the caption.
No MATLAB is used anywhere in the project.

## Stage 12c (third review round, 14 December 2026)
* `scripts/s12c_overdispersion.py` -- extra-Poisson variation of weekly positives around a smooth curve in the
  assessment weeks, in the data and, with the same estimator, in the coupled matched model with Poisson and
  negative-binomial reports (sizes 40, 20, 10, 5). About 5 minutes.
* `scripts/s12c_make_tables.py` -- macros (`papers/tables/s12c_numbers.tex`), the supplementary overdispersion
  table and Table 1 with a heterogeneity row per analysis.
Run order after Stage 12: `s12c_overdispersion.py`, `s12c_make_tables.py`, then rebuild the PDFs.


## Stage 12d (fifth review round, 17 December 2026)
* `scripts/s12d_matched_theta.py` -- the matched simulation with negative-binomial reports at the overdispersion
  measured in the data (size 10, original protocol; 26, main) in all three scenarios, and over sizes 10, 20, 40 for
  the coupled model. About 40 minutes; saves after each run.
* `scripts/s12d_year_dependence.py` -- dependence between countries in the same calendar year: share of residual
  variance from common years, and two-way (country and year) clustered standard errors from delete-one-group
  jackknives; widened comparison with the coupled matched model. About 2 minutes.
* `scripts/s12d_make_tables.py` -- macros (`papers/tables/s12d_numbers.tex`) and the two supplementary tables.
Run order after Stage 12c: `s12d_matched_theta.py`, `s12d_year_dependence.py`, `s12d_make_tables.py`, then rebuild.

## Stage 12g (eighth review round, 17 December 2026)
* `scripts/s12f_protocol_sensitivity.py` -- the published onset smoothing (10-week moving average, trailing and
  centred) and the 5-week-lead reading of the original influenza protocol, in all 30 countries; reproduces the
  earlier 'dyn' and 'RS' seasons exactly. About 3 minutes.
* `scripts/s12g_make_tables.py` -- macros (`papers/tables/s12g_numbers.tex`) and the protocol-variant table.
* `scripts/fs2_causal_diagram.py` -- causal diagram redrawn as an acyclic graph (check G1).
* `scripts/s12d_make_tables.py` -- Monte Carlo p of zero exceedances now printed as <0.005.
Run order: `s12f_protocol_sensitivity.py`, `s12g_make_tables.py`, `s12d_make_tables.py`, `fs2_causal_diagram.py`, then rebuild.

### Final checks (18 December 2026)
* `scripts/s12h_onset_equality.py` -- no smoothed multiplier equals exactly 1, so the onset rule's crossing convention changes no onset.
* `scripts/s12l_joint_stress.py` -- overdispersion and shared-year dependence together (tables S30, S31).
* `scripts/s12l_flow.py` -- the selection flow of countries and seasons (table S6).
* `scripts/s12m_review_numbers.py` -- numbers added in answer to the final audit: the pre-specified held-out
  test of the growth term in the nine countries of the nominal result, the reasons countries fail the
  selection rules, the strength of the strong testing response, and the growth term given the previous
  season's size (`papers/tables/s12m_numbers.tex`).
* `scripts/set_zenodo_doi.py` -- writes the Zenodo DOI into the manuscript and `LICENSE-DATA.md`.
Run order: `s12h_onset_equality.py`, `s12l_joint_stress.py`, `s12l_flow.py`, `s12m_review_numbers.py`,
`s8_make_tables.py`, `s12_make_tables.py`, then rebuild with `build_all.ps1`.
