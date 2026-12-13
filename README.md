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
