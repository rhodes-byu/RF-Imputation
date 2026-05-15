"""Summarize local benchmark CSV files shipped with the repository."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from result_utils import PROJECT_ROOT, ensure_parent


def summarize_csv(path: Path, task: str) -> dict[str, object]:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return {"task": task, "dataset": path.stem, "path": str(path), "load_error": repr(exc)}
    return {
        "task": task,
        "dataset": path.stem,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "n_rows": df.shape[0],
        "n_columns": df.shape[1],
        "n_missing_cells": int(df.isna().sum().sum()),
        "pct_missing_cells": float(df.isna().sum().sum() / max(df.size, 1)),
        "n_numeric_columns": int(len(df.select_dtypes(include="number").columns)),
        "n_non_numeric_columns": int(df.shape[1] - len(df.select_dtypes(include="number").columns)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-dir", type=Path, default=PROJECT_ROOT / "rfimputation" / "datasets")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "benchmark_inventory.csv")
    args = parser.parse_args()

    rows = []
    for task in ("classification", "regression"):
        for path in sorted((args.datasets_dir / task).glob("*.csv")):
            rows.append(summarize_csv(path, task))
    out = pd.DataFrame(rows)
    ensure_parent(args.output)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} dataset rows to {args.output}")


if __name__ == "__main__":
    main()
