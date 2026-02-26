# ICU Length of Stay (LOS) Prediction — GitHub Template

This repository is a **reproducible, GitHub-safe** codebase for predicting **prolonged ICU length of stay** from early ICU data (MIMIC-IV style workflows).

✅ Includes: preprocessing, interaction features, model training (LogReg / XGBoost / LightGBM), evaluation (Accuracy/Precision/Recall/F1/AUC), and SHAP explainability.  
🚫 Does **not** include any patient-level data (do not upload MIMIC extracts to GitHub).

## Quick start

### 1) Create a virtual environment & install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Put your extracted tabular dataset in `data/raw/`
Expected input is a **single table** (csv/parquet) with one row per ICU stay (or per admission), e.g.:
- `subject_id`, `hadm_id`, `stay_id`
- `icu_los_hours` (or `icu_los_days`) for target creation
- numeric vitals/labs (avg/min/max in first X hours)
- categorical columns (e.g., `gender`, `icu_unit`)

> If you only have SQL outputs, use the scripts in `sql/` to generate this table first.

### 3) Configure paths & settings
Edit `configs/base.yaml`

### 4) Build splits + features
```bash
python -m icu_los.make_dataset --config configs/base.yaml
```

### 5) Train a model
```bash
python -m icu_los.train --config configs/base.yaml --model xgb
# models: logreg | xgb | lgbm
```

### 6) SHAP explainability
```bash
python -m icu_los.shap_analysis --config configs/base.yaml --model xgb
```

## Outputs
Runs write to `outputs/<run_id>/`:
- `model.joblib`
- `metrics_val.json`, `metrics_test.json`
- plots: confusion matrix, ROC curve, PR curve
- SHAP summary plot + top features table

## GitHub safety
Already ignored:
- `data/` (any patient-level extracts)
- `outputs/`
- `.env`

## License
MIT (see LICENSE)
