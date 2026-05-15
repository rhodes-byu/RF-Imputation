"""Compile downstream prediction result pickles into aggregate CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from result_utils import (
    PROJECT_ROOT,
    METHOD_DISPLAY,
    add_collapsed_rfgap_rows,
    ensure_parent,
    format_mean_sd,
    iter_pickle_records,
    records_to_frame,
)


def load_results(input_dir: Path) -> pd.DataFrame:
    if not input_dir.exists():
        return pd.DataFrame()
    return records_to_frame(iter_pickle_records(input_dir))


def summarize(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    if df.empty or score_col not in df.columns:
        return pd.DataFrame()
    group_cols = ["method_name", "missing_type", "pct"]
    available = [c for c in group_cols if c in df.columns]
    out = (
        df.dropna(subset=[score_col])
        .groupby(available)[score_col]
        .agg(score_mean="mean", score_sd="std", n="count")
        .reset_index()
    )
    out["method_display"] = out["method_name"].map(METHOD_DISPLAY).fillna(out["method_name"])
    out["score_text"] = [format_mean_sd(m, s) for m, s in zip(out["score_mean"], out["score_sd"])]
    return out.sort_values(available)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "compiled_results")
    parser.add_argument("--collapse-rfgap", action="store_true")
    args = parser.parse_args()

    input_dir = args.input_dir or PROJECT_ROOT / "results" / "post_prediction" / args.task
    df = load_results(input_dir)
    if df.empty:
        print(f"No downstream prediction pickles found in {input_dir}")
        return

    if args.collapse_rfgap:
        df = add_collapsed_rfgap_rows(
            df,
            group_cols=["dataset_name", "pct", "missing_type", "random_state"],
            score_cols=[c for c in ["score_imp", "score_on_original_test"] if c in df.columns],
        )

    flat_out = args.output_dir / f"{args.task}_post_prediction_flat.csv"
    imp_out = args.output_dir / f"{args.task}_post_prediction_imputed_test_summary.csv"
    full_out = args.output_dir / f"{args.task}_post_prediction_full_test_summary.csv"
    for path in (flat_out, imp_out, full_out):
        ensure_parent(path)

    df.to_csv(flat_out, index=False)
    summarize(df, "score_imp").to_csv(imp_out, index=False)
    summarize(df, "score_on_original_test").to_csv(full_out, index=False)
    print(f"Wrote {flat_out}")
    print(f"Wrote {imp_out}")
    print(f"Wrote {full_out}")


if __name__ == "__main__":
    main()
