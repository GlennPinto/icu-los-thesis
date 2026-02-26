from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from icu_los.config import Config
from icu_los.data import read_table


def _pick_latest_run(outputs_root: Path, model_prefix: str) -> Path:
    runs = sorted([p for p in outputs_root.glob(f"{model_prefix}_*") if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No runs found in {outputs_root} for prefix '{model_prefix}_'")
    return runs[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, choices=["logreg", "xgb", "lgbm"])
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--max_rows", type=int, default=2000)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    outputs_root = Path(cfg.output.get("root_dir", "outputs"))

    run_dir = Path(args.run_dir) if args.run_dir else _pick_latest_run(outputs_root, args.model)
    model_blob = joblib.load(run_dir / "model.joblib")
    pipe = model_blob["pipeline"]
    label_col = model_blob["label_col"]

    df_val = read_table("data/processed/val.parquet")
    X = df_val.drop(columns=[label_col], errors="ignore")

    if len(X) > args.max_rows:
        X = X.sample(args.max_rows, random_state=int(cfg.project.get("seed", 42)))

    pre = pipe.named_steps["preprocess"]
    model = pipe.named_steps["model"]
    Xt = pre.transform(X)

    try:
        feat_names = pre.get_feature_names_out()
    except Exception:
        feat_names = None

    # Explainer choice
    if args.model in ("xgb", "lgbm"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(Xt)
    elif args.model == "logreg":
        explainer = shap.LinearExplainer(model, Xt, feature_perturbation="interventional")
        shap_values = explainer.shap_values(Xt)
    else:
        explainer = shap.Explainer(model, Xt)
        shap_values = explainer(Xt).values

    shap_dir = run_dir / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, Xt, feature_names=feat_names, show=False, max_display=25)
    plt.tight_layout()
    plt.savefig(shap_dir / "shap_summary.png", dpi=200)
    plt.close()

    # Top features CSV
    sv = shap_values
    if isinstance(sv, list):  # sometimes list for binary
        sv = sv[0]

    mean_abs = np.mean(np.abs(sv), axis=0)
    idx = np.argsort(mean_abs)[::-1]

    rows = []
    for i in idx[:30]:
        name = str(feat_names[i]) if feat_names is not None else f"f_{i}"
        rows.append({"feature": name, "mean_abs_shap": float(mean_abs[i])})

    pd.DataFrame(rows).to_csv(shap_dir / "top_features.csv", index=False)

    print(f"Saved SHAP outputs to: {shap_dir}")


if __name__ == "__main__":
    main()
