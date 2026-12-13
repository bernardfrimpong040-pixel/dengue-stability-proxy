# Dengue stability proxy (working title) -- disease-modelling project 2

Stage 1 (research only). Nothing here models or simulates anything yet.

* `papers/ds_stage1_research_report.pdf` -- survey, gate review, data audit, questions.
* `papers/ds_master_all_in_one.pdf` -- combined PDF of all stages so far.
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
