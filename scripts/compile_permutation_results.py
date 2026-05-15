"""Compile permutation-importance result pickles for important-feature analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from result_utils import (
    PROJECT_ROOT,
    METHOD_DISPLAY,
    add_collapsed_rfgap_rows,
    ensure_parent,
    find_numeric_score_columns,
    iter_pickle_records,
    metric_direction,
    records_to_frame,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "compiled_results")
    parser.add_argument("--collapse-rfgap", action="store_true")
    args = parser.parse_args()

    input_dir = args.input_dir or PROJECT_ROOT / "results" / "permutation_importance" / args.task
    if not input_dir.exists():
        print(f"No permutation result directory found at {input_dir}")
        return

    df = records_to_frame(iter_pickle_records(input_dir))
    if df.empty:
        print(f"No permutation result pickles found in {input_dir}")
        return

    if args.collapse_rfgap:
        score_cols = [c for c in find_numeric_score_columns(df) if "Average" in c]
        df = add_collapsed_rfgap_rows(
            df,
            group_cols=["dataset_name", "pct", "missing_type", "random_state"],
            score_cols=score_cols,
        )

    flat_out = args.output_dir / f"{args.task}_permutation_flat.csv"
    ranks_out = args.output_dir / f"{args.task}_permutation_rank_summary.csv"
    ensure_parent(flat_out)
    df.to_csv(flat_out, index=False)

    rank_rows = []
    score_cols = [c for c in find_numeric_score_columns(df) if "Average" in c]
    for metric in score_cols:
        cols = ["dataset_name", "method_name", "missing_type", "pct", "random_state", metric]
        cols = [c for c in cols if c in df.columns]
        metric_df = df[cols].dropna(subset=[metric]).copy()
        if metric_df.empty:
            continue
        group_cols = [c for c in ["dataset_name", "missing_type", "pct", "random_state"] if c in metric_df.columns]
        metric_df["rank"] = metric_df.groupby(group_cols)[metric].rank(
            method="average", ascending=metric_direction(metric)
        )
        metric_df["metric"] = metric
        rank_rows.append(metric_df)

    if rank_rows:
        ranks = pd.concat(rank_rows, ignore_index=True)
        summary = (
            ranks.groupby(["metric", "pct", "missing_type", "method_name"])["rank"]
            .agg(mean_rank="mean", sd_rank="std", n="count")
            .reset_index()
        )
        summary["method_display"] = summary["method_name"].map(METHOD_DISPLAY).fillna(summary["method_name"])
    else:
        summary = pd.DataFrame()

    summary.to_csv(ranks_out, index=False)
    print(f"Wrote {flat_out}")
    print(f"Wrote {ranks_out}")


if __name__ == "__main__":
    main()
