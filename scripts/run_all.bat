@echo off
REM Windows helper (edit configs/base.yaml first)
python -m icu_los.make_dataset --config configs\base.yaml
python -m icu_los.train --config configs\base.yaml --model logreg --use_test
python -m icu_los.train --config configs\base.yaml --model xgb --use_test
python -m icu_los.train --config configs\base.yaml --model lgbm --use_test
python -m icu_los.shap_analysis --config configs\base.yaml --model xgb
