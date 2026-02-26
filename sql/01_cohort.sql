-- TEMPLATE ONLY (edit for your cohort definition)
-- Goal: produce a list of ICU stay_ids (or hadm_ids) for valve replacement patients.

-- Example pseudo-steps:
-- 1) Identify procedures_icd codes for valve replacement
-- 2) Join to admissions + icustays
-- 3) Keep first ICU stay per admission/patient as needed

-- Replace schema/table names to match your MIMIC-IV setup.
