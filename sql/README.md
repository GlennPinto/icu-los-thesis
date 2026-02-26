# SQL (MIMIC-IV) — placeholder scripts

This folder is intentionally **template-only**.

Because valve-replacement cohort definitions vary (ICD-9 vs ICD-10-PCS, code lists, timeframe, first ICU stay rules),
paste your verified cohort logic here.

Suggested pattern:
1) `01_cohort.sql`  → defines the cohort (valve replacement stays)
2) `02_features.sql` → aggregates first X hours vitals/labs
3) Export to `data/raw/icu_tabular.parquet` (or csv) and run `python -m icu_los.make_dataset`

Never upload the exported patient-level dataset to GitHub.
