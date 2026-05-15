"""Compile direct imputation result pickles into CSV summaries.

Expected inputs are produced by experiments/runner.py and
experiments/runner_reg.py under results/imputation/{classification,regression}.
The script is intentionally conservative: it writes flat source rows and ranking
summaries, but it does not overwrite paper tables automatically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from result_utils import (
    PROJECT_ROOT,
    add_collapsed_rfgap_rows,
    ensure_parent,
    find_numeric_score_columns,
    iter_pickle_records,
    metric_direction,
    records_to_frame,
)


ID_COLS = ["dataset_name", "method_name", "missing_type", "pct", "random_state"]
DEFAULT_GROUPS = {
    "instance": [
        "train_metrics_instance_global_scores_numeric_Average R2",
        "train_metrics_instance_global_scores_numeric_Average RMSE",
        "train_metrics_instance_global_scores_numeric_Average MAE",
        "train_metrics_instance_global_scores_categorical_Average Accuracy",
        "train_metrics_instance_global_scores_categorical_Average F1",
        "test_metrics_instance_global_scores_numeric_Average R2",
        "test_metrics_instance_global_scores_numeric_Average RMSE",
        "test_metrics_instance_global_scores_numeric_Average MAE",
        "test_metrics_instance_global_scores_categorical_Average Accuracy",
        "test_metrics_instance_global_scores_categorical_Average F1",
    ],
    "feature": [
        "train_metrics_feature_global_scores_numeric_Average Wasserstein Distance",
        "train_metrics_feature_global_scores_numeric_Average KL Divergence",
        "train_metrics_feature_global_scores_categorical_Average KL Divergence",
        "test_metrics_feature_global_scores_numeric_Average Wasserstein Distance",
        "test_metrics_feature_global_scores_numeric_Average KL Divergence",
        "test_metrics_feature_global_scores_categorical_Average KL Divergence",
    ],
    "global": ["train_metrics_joint", "test_metrics_joint"],
}


def load_results(input_dir: Path) -> pd.DataFrame:
    if not input_dir.exists():
        return pd.DataFrame()
    return records_to_frame(iter_pickle_records(input_dir))


def iter_rank_frames(df: pd.DataFrame):
    if df.empty:
        return

    score_cols = [c for c in find_numeric_score_columns(df) if c not in {"pct", "random_state"}]
    for metric in score_cols:
        group_name = "other"
        for candidate, cols in DEFAULT_GROUPS.items():
            if metric in cols:
                group_name = candidate
                break

        cols = [c for c in ID_COLS if c in df.columns] + [metric]
        metric_df = df[cols].dropna(subset=[metric]).copy()
        if metric_df.empty:
            continue
        ascending = metric_direction(metric)
        group_cols = [c for c in ["dataset_name", "missing_type", "pct", "random_state"] if c in metric_df.columns]
        metric_df["rank"] = metric_df.groupby(group_cols)[metric].rank(method="average", ascending=ascending)
        metric_df["metric"] = metric
        metric_df["metric_group"] = group_name
        metric_df["lower_is_better"] = ascending
        yield metric_df


def compute_rankings(df: pd.DataFrame) -> pd.DataFrame:
    rows = list(iter_rank_frames(df))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize_rankings(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rank summaries without materializing every metric-rank row."""
    if df.empty:
        return df

    parts = []
    for ranks in iter_rank_frames(df):
        group_cols = ["metric_group", "pct", "missing_type", "method_name"]
        available = [c for c in group_cols if c in ranks.columns]
        if not available:
            continue
        grouped = (
            ranks.assign(rank_sumsq=ranks["rank"] ** 2)
            .groupby(available)
            .agg(rank_sum=("rank", "sum"), rank_sumsq=("rank_sumsq", "sum"), n=("rank", "count"))
            .reset_index()
        )
        parts.append(grouped)

    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    available = [c for c in ["metric_group", "pct", "missing_type", "method_name"] if c in combined.columns]
    out = (
        combined.groupby(available)[["rank_sum", "rank_sumsq", "n"]]
        .sum()
        .reset_index()
    )
    out["mean_rank"] = out["rank_sum"] / out["n"]
    variance = (out["rank_sumsq"] - out["n"] * out["mean_rank"] ** 2) / (out["n"] - 1)
    out["sd_rank"] = np.sqrt(variance.where(out["n"] > 1, np.nan).clip(lower=0))
    return out[available + ["mean_rank", "sd_rank", "n"]].sort_values(available)


def write_rankings(df: pd.DataFrame, path: Path) -> None:
    first = True
    for ranks in iter_rank_frames(df):
        ranks.to_csv(path, mode="w" if first else "a", header=first, index=False)
        first = False
    if first:
        pd.DataFrame().to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "compiled_results")
    parser.add_argument("--collapse-rfgap", action="store_true")
    parser.add_argument(
        "--flat-only",
        action="store_true",
        help="Only write flattened source rows; skip memory-heavy ranking tables.",
    )
    parser.add_argument(
        "--ranking-detail",
        action="store_true",
        help="Also write the detailed per-metric ranking CSV. Rank summaries are always streamed.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir or PROJECT_ROOT / "results" / "imputation" / args.task
    df = load_results(input_dir)
    if df.empty:
        print(f"No imputation result pickles found in {input_dir}")
        return

    if args.collapse_rfgap:
        score_cols = [c for c in find_numeric_score_columns(df) if c not in {"pct", "random_state"}]
        df = add_collapsed_rfgap_rows(
            df,
            group_cols=["dataset_name", "pct", "missing_type", "random_state"],
            score_cols=score_cols,
        )

    source_out = args.output_dir / f"{args.task}_imputation_flat.csv"
    rankings_out = args.output_dir / f"{args.task}_imputation_rankings.csv"
    summary_out = args.output_dir / f"{args.task}_imputation_rank_summary.csv"
    ensure_parent(source_out)
    df.to_csv(source_out, index=False)
    print(f"Wrote {source_out}")

    if args.flat_only:
        print("Skipped ranking outputs because --flat-only was set")
        return

    ensure_parent(summary_out)

    summary = summarize_rankings(df)
    summary.to_csv(summary_out, index=False)
    print(f"Wrote {summary_out}")

    if args.ranking_detail:
        ensure_parent(rankings_out)
        write_rankings(df, rankings_out)
        print(f"Wrote {rankings_out}")
    else:
        print("Skipped detailed rankings; pass --ranking-detail to write them")


if __name__ == "__main__":
    main()
