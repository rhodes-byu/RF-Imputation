"""Shared helpers for RF-Imputation result audit and aggregation scripts."""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


LOWER_IS_BETTER = {
    "rmse",
    "mae",
    "mape",
    "wasserstein",
    "sliced_wasserstein",
    "kl",
    "loss",
    "error",
}


METHOD_DISPLAY = {
    "rfgap_knn": "RF-GAP (KNN)",
    "rfgap_mean": "RF-GAP (Mean)",
    "rfgap_median": "RF-GAP (Median)",
    "rfgap": "RF-GAP",
    "rfgap_knn_global": "RF-GAP (KNN Global)",
    "rfgap_mean_global": "RF-GAP (Mean Global)",
    "rfgap_median_global": "RF-GAP (Median Global)",
    "knn_unsupervised": "KNN",
    "knn_class_cond": "KNN (Cond.)",
    "knn_y_feat": "KNN (Y-Feat.)",
    "mice_unsupervised": "MICE",
    "mice_class_cond": "MICE (Cond.)",
    "mice_y_feat": "MICE (Y-Feat.)",
    "missforest_unsupervised": "MissForest",
    "missforest_class_cond": "MissForest (Cond.)",
    "missforest_y_feat": "MissForest (Y-Feat.)",
    "mean_impute": "Mean (Cond.)",
    "mean_impute_global": "Mean (Global)",
    "median_impute": "Median (Cond.)",
    "median_impute_global": "Median (Global)",
    "kmeans_unsupervised": "KMeans",
    "kmeans_class_cond": "KMeans (Cond.)",
    "kmeans_y_feat": "KMeans (Y-Feat.)",
}


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def iter_pickle_records(directory: Path) -> Iterable[dict[str, Any]]:
    for path in sorted(directory.glob("*.pkl")):
        try:
            obj = load_pickle(path)
        except Exception as exc:  # pragma: no cover - audit script path
            yield {"file": path.name, "load_error": repr(exc)}
            continue
        if isinstance(obj, dict):
            obj = dict(obj)
            obj["file"] = path.name
            yield obj
        else:
            yield {"file": path.name, "load_error": f"not a dict: {type(obj)!r}"}


def flatten_dict(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries while leaving arrays/lists as scalar values."""
    if not isinstance(value, dict):
        return {prefix.rstrip("_"): value}
    out: dict[str, Any] = {}
    for key, val in value.items():
        new_key = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(val, dict):
            out.update(flatten_dict(val, new_key))
        else:
            out[new_key] = val
    return out


def records_to_frame(records: Iterable[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(flatten_dict(record) for record in records)


def canonical_rfgap_method(name: str) -> str:
    text = str(name)
    if "rfgap" not in text:
        return text
    if "knn" in text:
        return "rfgap_knn"
    if "mean" in text:
        return "rfgap_mean"
    if "median" in text:
        return "rfgap_median"
    return "rfgap"


def add_collapsed_rfgap_rows(
    df: pd.DataFrame,
    group_cols: list[str],
    score_cols: list[str],
) -> pd.DataFrame:
    """Append best-per-group RF-GAP variant rows named rfgap_knn/mean/median/rfgap.

    This mirrors the notebook convention: several RF-GAP implementation variants are
    collapsed into paper-facing method names by selecting the best score within each
    dataset/missingness/random-state group. The returned rows are synthetic summary
    rows and should be treated as aggregation artifacts, not new experiments.
    """
    if df.empty or "method_name" not in df.columns:
        return df

    rfgap_df = df[df["method_name"].astype(str).str.contains("rfgap", na=False)].copy()
    if rfgap_df.empty:
        return df

    rows: list[pd.Series] = []
    for _, group in rfgap_df.groupby([c for c in group_cols if c in rfgap_df.columns]):
        for variant in ("knn", "mean", "median"):
            variant_group = group[
                group["method_name"].astype(str).str.contains(variant, na=False)
            ]
            if variant_group.empty:
                continue
            for score_col in score_cols:
                if score_col not in variant_group.columns:
                    continue
                scores = variant_group[score_col].astype(float)
                if scores.notna().sum() == 0:
                    continue
                idx = scores.idxmin() if metric_direction(score_col) else scores.idxmax()
                row = variant_group.loc[idx].copy()
                row["method_name"] = f"rfgap_{variant}"
                row["aggregation_note"] = f"best {variant} RF-GAP by {score_col}"
                rows.append(row)

        for score_col in score_cols:
            if score_col not in group.columns:
                continue
            scores = group[score_col].astype(float)
            if scores.notna().sum() == 0:
                continue
            idx = scores.idxmin() if metric_direction(score_col) else scores.idxmax()
            row = group.loc[idx].copy()
            row["method_name"] = "rfgap"
            row["aggregation_note"] = f"best RF-GAP variant by {score_col}"
            rows.append(row)

    if not rows:
        return df
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def metric_direction(metric_name: str) -> bool:
    """Return True if the metric should be ranked ascending."""
    metric = metric_name.lower()
    return any(token in metric for token in LOWER_IS_BETTER)


def format_mean_sd(mean: float, sd: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return ""
    if pd.isna(sd):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} +/- {sd:.{digits}f}"


def find_numeric_score_columns(df: pd.DataFrame) -> list[str]:
    blocked = {"pct", "random_state"}
    cols = []
    for col in df.columns:
        if col in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def parse_latex_inputs(main_tex: Path) -> pd.DataFrame:
    lines = main_tex.read_text().splitlines()
    records = []
    for kind, pattern in [
        ("table", r"\\input\{([^}]+)\}"),
        ("figure", r"\\includegraphics(?:\[[^\]]+\])?\{([^}]+)\}"),
    ]:
        for line_no, line in enumerate(lines, start=1):
            command_pos = line.find("\\")
            comment_pos = line.find("%")
            if comment_pos != -1 and (command_pos == -1 or comment_pos < command_pos):
                continue
            for match in re.finditer(pattern, line):
                rel = match.group(1)
                if kind == "table" and not rel.endswith(".tex"):
                    rel = f"{rel}.tex"
                records.append(
                    {
                        "kind": kind,
                        "path": rel,
                        "line": line_no,
                        "exists": (main_tex.parent / rel).exists(),
                    }
                )
    return pd.DataFrame(records)
