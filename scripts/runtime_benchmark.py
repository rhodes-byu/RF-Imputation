"""Benchmark imputation method runtime and peak traced memory."""

from __future__ import annotations

import argparse
import time
import tracemalloc
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from result_utils import PROJECT_ROOT, ensure_parent
from rfimputation.datasets import load_class_data, load_reg_data
from rfimputation.methods import all_methods, regression_methods
from rfimputation.utils.missing import remove_mcar


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--max-datasets", type=int, default=1)
    parser.add_argument("--methods", nargs="+", default=["rfgap_knn", "knn_unsupervised", "mice_unsupervised"])
    parser.add_argument("--pct", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "compiled_results" / "runtime_benchmark.csv")
    args = parser.parse_args()

    datasets = load_class_data() if args.task == "classification" else load_reg_data()
    methods = all_methods if args.task == "classification" else regression_methods
    methods = [m for m in methods if m.__name__ in set(args.methods)]
    rows = []
    for dataset_key, info in list(datasets.items())[: args.max_datasets]:
        X = info["X"]
        y = pd.Series(pd.Categorical(info["y"]).codes) if args.task == "classification" else pd.Series(info["y"]).astype(float)
        X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=args.random_state)
        X_train_miss = remove_mcar(X_train, pct=args.pct, random_state=args.random_state)
        X_test_miss = remove_mcar(X_test, pct=args.pct, random_state=args.random_state)
        for method in methods:
            tracemalloc.start()
            start = time.perf_counter()
            error = ""
            try:
                method(X_train_miss, y_train, X_test_miss, args.random_state)
            except Exception as exc:
                error = repr(exc)
            seconds = time.perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append(
                {
                    "task": args.task,
                    "dataset_key": dataset_key,
                    "dataset_name": info["name"],
                    "n_train": len(X_train),
                    "n_features": X_train.shape[1],
                    "method_name": method.__name__,
                    "pct": args.pct,
                    "random_state": args.random_state,
                    "seconds": seconds,
                    "peak_tracemalloc_mb": peak / (1024 * 1024),
                    "error": error,
                }
            )
            print(rows[-1])

    out = pd.DataFrame(rows)
    ensure_parent(args.output)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
