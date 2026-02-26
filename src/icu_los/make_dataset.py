from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from icu_los.config import Config
from icu_los.data import read_table, write_parquet
from icu_los.features import add_interaction_features, make_binary_target
from icu_los.utils import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    seed = int(cfg.project.get("seed", 42))
    set_seed(seed)

    raw_path = cfg.raw.get("raw_path")
    if not raw_path:
        raise ValueError("configs/base.yaml: data.raw_path is required")

    df = read_table(raw_path)

    # target
    t = cfg.target
    df = make_binary_target(
        df=df,
        los_column=t.get("los_column", "icu_los_hours"),
        los_unit=t.get("los_unit", "hours"),
        threshold=float(t.get("prolonged_threshold", 72)),
        label_name=t.get("label_name", "y_prolonged"),
    )

    # drops + interactions
    drop_cols = cfg.features.get("drop_columns", []) or []
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    if bool(cfg.features.get("add_interactions", True)):
        pairs = cfg.features.get("interaction_pairs", []) or []
        df = add_interaction_features(df, pairs)

    label_col = t.get("label_name", "y_prolonged")
    y = df[label_col].astype(int)

    # split
    split_cfg = cfg.split
    test_size = float(split_cfg.get("test_size", 0.2))
    val_size = float(split_cfg.get("val_size", 0.2))
    stratify = bool(split_cfg.get("stratify", True))
    strat = y if stratify else None

    df_trainval, df_test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    y_trainval = df_trainval[label_col].astype(int)
    strat2 = y_trainval if stratify else None
    df_train, df_val = train_test_split(df_trainval, test_size=val_size, random_state=seed, stratify=strat2)

    out_root = Path("data/processed")
    out_root.mkdir(parents=True, exist_ok=True)

    write_parquet(df_train, out_root / "train.parquet")
    write_parquet(df_val, out_root / "val.parquet")
    write_parquet(df_test, out_root / "test.parquet")

    print("Saved splits to data/processed/: train.parquet, val.parquet, test.parquet")
    print(f"Rows: train={len(df_train)} val={len(df_val)} test={len(df_test)}")
    print(f"Positive rate: train={df_train[label_col].mean():.3f} val={df_val[label_col].mean():.3f} test={df_test[label_col].mean():.3f}")


if __name__ == "__main__":
    main()
