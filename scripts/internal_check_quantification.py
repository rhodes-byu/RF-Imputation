"""Quantify internal-check score files produced by experiments/internal_check.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from result_utils import PROJECT_ROOT, ensure_parent


def summarize_file(path: Path) -> dict[str, object]:
    df = pd.read_csv(path)
    row: dict[str, object] = {"file": path.name, "n_iterations": len(df)}
    for metric in ("r2", "f1"):
        train_col = f"train_{metric}"
        test_col = f"test_{metric}"
        if train_col not in df.columns or test_col not in df.columns:
            continue
        pair = df[[train_col, test_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if pair.empty:
            row[f"{metric}_pearson"] = np.nan
            row[f"{metric}_best_train_idx"] = np.nan
            row[f"{metric}_best_test_idx"] = np.nan
            row[f"{metric}_best_idx_gap"] = np.nan
            continue
        row[f"{metric}_pearson"] = pair[train_col].corr(pair[test_col])
        train_idx = int(pair[train_col].idxmax())
        test_idx = int(pair[test_col].idxmax())
        row[f"{metric}_best_train_idx"] = train_idx
        row[f"{metric}_best_test_idx"] = test_idx
        row[f"{metric}_best_idx_gap"] = abs(train_idx - test_idx)
        row[f"{metric}_test_at_train_best"] = df.loc[train_idx, test_col]
        row[f"{metric}_test_best"] = df[test_col].max()
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "results" / "internal_checks" / "scores")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "compiled_results" / "internal_check_summary.csv")
    args = parser.parse_args()

    if not args.input_dir.exists():
        print(f"No internal-check score directory found at {args.input_dir}")
        return
    rows = [summarize_file(path) for path in sorted(args.input_dir.glob("*.csv"))]
    if not rows:
        print(f"No internal-check score CSVs found in {args.input_dir}")
        return
    out = pd.DataFrame(rows)
    ensure_parent(args.output)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
