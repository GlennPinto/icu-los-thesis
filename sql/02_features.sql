-- TEMPLATE ONLY (edit for your feature extraction)
-- Goal: create a single tabular dataset with one row per stay_id and feature columns,
-- including LOS in hours/days.

-- Typical sources:
-- * mimiciv_icu.icustays (LOS)
-- * mimiciv_icu.chartevents / derived vitals
-- * mimiciv_hosp.labevents
-- * mimiciv_hosp.patients / admissions

-- Aggregate features for the first X hours from ICU intime:
-- avg/min/max heart rate, resp rate, temperature, WBC, etc.
