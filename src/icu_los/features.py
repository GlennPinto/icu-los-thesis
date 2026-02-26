from __future__ import annotations

from typing import List, Tuple
import pandas as pd


def infer_feature_columns(
    df: pd.DataFrame,
    label_col: str,
    id_columns: List[str],
    drop_columns: List[str],
) -> Tuple[List[str], List[str]]:
    drop_set = set([label_col] + (id_columns or []) + (drop_columns or []))
    feature_df = df.drop(columns=[c for c in df.columns if c in drop_set], errors="ignore")

    cat_cols = [c for c in feature_df.columns if str(feature_df[c].dtype) in ("object", "category", "bool")]
    num_cols = [c for c in feature_df.columns if c not in cat_cols]
    return num_cols, cat_cols


def add_interaction_features(df: pd.DataFrame, pairs: List[List[str]]) -> pd.DataFrame:
    out = df.copy()
    for pair in pairs or []:
        if len(pair) != 2:
            continue
        a, b = pair
        if a not in out.columns or b not in out.columns:
            continue
        try:
            out[f"{a}__x__{b}"] = pd.to_numeric(out[a], errors="coerce") * pd.to_numeric(out[b], errors="coerce")
        except Exception:
            continue
    return out


def make_binary_target(df: pd.DataFrame, los_column: str, los_unit: str, threshold: float, label_name: str) -> pd.DataFrame:
    out = df.copy()
    if los_column not in out.columns:
        raise KeyError(f"LOS column '{los_column}' not found in dataset.")
    los = pd.to_numeric(out[los_column], errors="coerce")
    if los_unit.lower() == "days":
        los = los * 24.0
    out[label_name] = (los >= float(threshold)).astype(int)
    return out
