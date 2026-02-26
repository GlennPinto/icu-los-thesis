from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from icu_los.config import Config
from icu_los.data import read_table
from icu_los.evaluation import compute_metrics, plot_confusion, plot_pr, plot_roc
from icu_los.features import infer_feature_columns
from icu_los.models import build_pipeline
from icu_los.utils import RunPaths, ensure_dir, now_run_id, save_json, set_seed


def _proba(pipeline, X):
    p = pipeline.predict_proba(X)
    return p[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, choices=["logreg", "xgb", "lgbm"])
    ap.add_argument("--use_test", action="store_true")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    seed = int(cfg.project.get("seed", 42))
    set_seed(seed)

    label_col = cfg.target.get("label_name", "y_prolonged")
    id_cols = cfg.raw.get("id_columns", []) or []
    drop_cols = cfg.features.get("drop_columns", []) or []

    train_df = read_table("data/processed/train.parquet")
    val_df = read_table("data/processed/val.parquet")
    test_df = read_table("data/processed/test.parquet")

    num_cols, cat_cols = infer_feature_columns(train_df, label_col=label_col, id_columns=id_cols, drop_columns=drop_cols)

    model_cfg = (cfg.models.get(args.model) or {})
    built = build_pipeline(args.model, num_cols=num_cols, cat_cols=cat_cols, model_cfg=model_cfg)

    X_train = train_df.drop(columns=[label_col], errors="ignore")
    y_train = train_df[label_col].astype(int).to_numpy()

    X_val = val_df.drop(columns=[label_col], errors="ignore")
    y_val = val_df[label_col].astype(int).to_numpy()

    built.pipeline.fit(X_train, y_train)

    out_root = Path(cfg.output.get("root_dir", "outputs"))
    run_id = now_run_id(prefix=f"{args.model}_{cfg.project.get('run_name','run')}")
    run_dir = ensure_dir(out_root / run_id)
    plots_dir = ensure_dir(run_dir / "plots")
    shap_dir = ensure_dir(run_dir / "shap")

    paths = RunPaths(
        run_dir=run_dir,
        model_path=run_dir / "model.joblib",
        metrics_val_path=run_dir / "metrics_val.json",
        metrics_test_path=run_dir / "metrics_test.json",
        plots_dir=plots_dir,
        shap_dir=shap_dir,
    )

    joblib.dump(
        {"pipeline": built.pipeline, "num_cols": num_cols, "cat_cols": cat_cols, "label_col": label_col},
        paths.model_path,
    )

    # Validation metrics + plots
    val_proba = _proba(built.pipeline, X_val)
    m_val = compute_metrics(y_true=y_val, y_proba=val_proba, threshold=0.5)
    save_json(paths.metrics_val_path, m_val)

    val_pred = (val_proba >= 0.5).astype(int)
    plot_confusion(y_val, val_pred, plots_dir / "confusion_val.png")
    plot_roc(y_val, val_proba, plots_dir / "roc_val.png")
    plot_pr(y_val, val_proba, plots_dir / "pr_val.png")

    print(f"Saved model: {paths.model_path}")
    print(f"VAL metrics: {m_val}")

    if args.use_test:
        X_test = test_df.drop(columns=[label_col], errors="ignore")
        y_test = test_df[label_col].astype(int).to_numpy()
        test_proba = _proba(built.pipeline, X_test)
        m_test = compute_metrics(y_true=y_test, y_proba=test_proba, threshold=0.5)
        save_json(paths.metrics_test_path, m_test)

        test_pred = (test_proba >= 0.5).astype(int)
        plot_confusion(y_test, test_pred, plots_dir / "confusion_test.png")
        plot_roc(y_test, test_proba, plots_dir / "roc_test.png")
        plot_pr(y_test, test_proba, plots_dir / "pr_test.png")

        print(f"TEST metrics: {m_test}")


if __name__ == "__main__":
    main()
