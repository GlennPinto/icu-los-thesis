from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None


@dataclass(frozen=True)
class BuiltModel:
    name: str
    pipeline: Pipeline


def build_preprocessor(num_cols: List[str], cat_cols: List[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_cols),
            ("cat", Pipeline(steps=cat_steps), cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )


def build_model(model_name: str, model_cfg: Dict) -> object:
    model_name = model_name.lower()

    if model_name == "logreg":
        return LogisticRegression(
            C=float(model_cfg.get("C", 1.0)),
            max_iter=int(model_cfg.get("max_iter", 2000)),
            class_weight="balanced",
        )

    if model_name == "xgb":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed. pip install xgboost")
        return XGBClassifier(
            n_estimators=int(model_cfg.get("n_estimators", 600)),
            learning_rate=float(model_cfg.get("learning_rate", 0.05)),
            max_depth=int(model_cfg.get("max_depth", 4)),
            subsample=float(model_cfg.get("subsample", 0.9)),
            colsample_bytree=float(model_cfg.get("colsample_bytree", 0.9)),
            reg_lambda=float(model_cfg.get("reg_lambda", 1.0)),
            min_child_weight=float(model_cfg.get("min_child_weight", 1.0)),
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
        )

    if model_name == "lgbm":
        if LGBMClassifier is None:
            raise ImportError("lightgbm is not installed. pip install lightgbm")
        return LGBMClassifier(
            n_estimators=int(model_cfg.get("n_estimators", 1200)),
            learning_rate=float(model_cfg.get("learning_rate", 0.03)),
            num_leaves=int(model_cfg.get("num_leaves", 31)),
            subsample=float(model_cfg.get("subsample", 0.9)),
            colsample_bytree=float(model_cfg.get("colsample_bytree", 0.9)),
            n_jobs=-1,
            class_weight="balanced",
        )

    raise ValueError(f"Unknown model: {model_name} (use logreg|xgb|lgbm)")


def build_pipeline(model_name: str, num_cols: List[str], cat_cols: List[str], model_cfg: Dict) -> BuiltModel:
    scale_numeric = (model_name.lower() == "logreg")
    pre = build_preprocessor(num_cols=num_cols, cat_cols=cat_cols, scale_numeric=scale_numeric)
    clf = build_model(model_name, model_cfg)
    pipe = Pipeline(steps=[("preprocess", pre), ("model", clf)])
    return BuiltModel(name=model_name.lower(), pipeline=pipe)
