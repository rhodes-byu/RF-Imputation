"""Create paired downstream comparison summaries from compiled result CSVs.

The input should contain one row per dataset/missingness/percentage/random-state
and method, such as the flat CSV produced by compile_post_prediction_results.py.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from result_utils import PROJECT_ROOT, ensure_parent


def paired_tests(df: pd.DataFrame, score_col: str, reference: str | None = None) -> pd.DataFrame:
    keys = [c for c in ["dataset_name", "missing_type", "pct", "random_state"] if c in df.columns]
    if not keys:
        raise ValueError("Input needs at least one paired key column.")
    methods = sorted(df["method_name"].dropna().unique())
    pairs = [(reference, m) for m in methods if reference and m != reference]
    if not reference:
        pairs = list(combinations(methods, 2))

    rows = []
    for miss_type, pct in df[["missing_type", "pct"]].drop_duplicates().itertuples(index=False):
        subset = df[(df["missing_type"] == miss_type) & (df["pct"] == pct)]
        wide = subset.pivot_table(index=keys, columns="method_name", values=score_col, aggfunc="mean")
        for left, right in pairs:
            if left not in wide.columns or right not in wide.columns:
                continue
            pair = wide[[left, right]].dropna()
            if pair.empty:
                continue
            diff = pair[left] - pair[right]
            try:
                stat, p_value = wilcoxon(pair[left], pair[right], zero_method="wilcox")
            except ValueError:
                stat, p_value = np.nan, np.nan
            rows.append(
                {
                    "missing_type": miss_type,
                    "pct": pct,
                    "method_left": left,
                    "method_right": right,
                    "n_pairs": len(pair),
                    "mean_diff_left_minus_right": diff.mean(),
                    "median_diff_left_minus_right": diff.median(),
                    "wins_left": int((diff > 0).sum()),
                    "ties": int((diff == 0).sum()),
                    "wins_right": int((diff < 0).sum()),
                    "wilcoxon_stat": stat,
                    "wilcoxon_p": p_value,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--score-col", default="score_imp")
    parser.add_argument("--reference-method")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "compiled_results" / "paired_tests.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.score_col not in df.columns:
        raise ValueError(f"{args.score_col!r} not found in {args.input}")
    out = paired_tests(df, args.score_col, args.reference_method)
    ensure_parent(args.output)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
