"""Run missingness-aware downstream baselines.

This covers two reviewer-requested baseline families:
- simple imputation plus missingness indicator masks;
- native-missing tree models where scikit-learn supports them.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from result_utils import PROJECT_ROOT, ensure_parent
from rfimputation.datasets import load_class_data, load_reg_data
from rfimputation.utils.missing import remove_mar, remove_mcar, remove_mnar


def make_missing(X: pd.DataFrame, mechanism: str, pct: float, random_state: int) -> pd.DataFrame:
    if mechanism == "mcar":
        return remove_mcar(X, pct=pct, random_state=random_state)
    if mechanism == "mar":
        return remove_mar(X, q=0.8, p=pct, random_state=random_state)
    if mechanism == "mnar":
        return remove_mnar(X, q=0.8, p=pct, random_state=random_state)
    raise ValueError(mechanism)


def score(task: str, y_true, y_pred) -> float:
    if task == "classification":
        return float(f1_score(y_true, y_pred, average="weighted"))
    return float(r2_score(y_true, y_pred))


def baseline_models(task: str, random_state: int) -> dict[str, object]:
    if task == "classification":
        native = HistGradientBoostingClassifier(random_state=random_state)
    else:
        native = HistGradientBoostingRegressor(random_state=random_state)
    return {
        "mean_plus_indicator_hgb": make_pipeline(SimpleImputer(strategy="mean", add_indicator=True), native),
        "native_missing_hgb": native,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "missingness_aware_baselines")
    parser.add_argument("--max-datasets", type=int, default=1)
    parser.add_argument("--pcts", nargs="+", type=float, default=[0.1])
    parser.add_argument("--missing-types", nargs="+", default=["mcar"])
    parser.add_argument("--random-states", nargs="+", type=int, default=[42])
    args = parser.parse_args()

    datasets = load_class_data() if args.task == "classification" else load_reg_data()
    for dataset_key, info in list(datasets.items())[: args.max_datasets]:
        X = info["X"]
        y = pd.Series(pd.Categorical(info["y"]).codes) if args.task == "classification" else pd.Series(info["y"]).astype(float)
        for random_state in args.random_states:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
            for pct in args.pcts:
                for mechanism in args.missing_types:
                    X_train_miss = make_missing(X_train, mechanism, pct, random_state)
                    X_test_miss = make_missing(X_test, mechanism, pct, random_state)
                    for model_name, model in baseline_models(args.task, random_state).items():
                        start = time.perf_counter()
                        try:
                            model.fit(X_train_miss, y_train)
                            pred = model.predict(X_test_miss)
                            record = {
                                "task": args.task,
                                "dataset_name": info["name"],
                                "dataset_key": dataset_key,
                                "baseline_name": model_name,
                                "missing_type": mechanism,
                                "pct": pct,
                                "random_state": random_state,
                                "score_imp": score(args.task, y_test, pred),
                                "seconds": time.perf_counter() - start,
                            }
                            path = args.output_dir / args.task / (
                                f"{info['name']}_{mechanism}_{model_name}_pct{pct}_rs{random_state}.pkl"
                            )
                            ensure_parent(path)
                            with path.open("wb") as handle:
                                pickle.dump(record, handle)
                        except Exception as exc:
                            print(f"Baseline failed for {info['name']} {model_name}: {exc}")


if __name__ == "__main__":
    main()
