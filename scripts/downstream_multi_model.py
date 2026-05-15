"""Run downstream evaluation with multiple predictors.

This is a scaffolded experiment entrypoint for the revision item asking whether
RF-GAP gains persist beyond the current k-NN downstream protocol. It runs actual
experiments when invoked, but defaults are intentionally small through CLI
limits so users can smoke-test before launching full reruns.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from result_utils import PROJECT_ROOT, ensure_parent
from rfimputation.datasets import load_class_data, load_reg_data
from rfimputation.methods import all_methods, regression_methods
from rfimputation.utils.missing import remove_mar, remove_mcar, remove_mnar


def make_missing(X: pd.DataFrame, mechanism: str, pct: float, random_state: int) -> pd.DataFrame:
    if mechanism == "mcar":
        return remove_mcar(X, pct=pct, random_state=random_state)
    if mechanism == "mar":
        return remove_mar(X, q=0.8, p=pct, random_state=random_state)
    if mechanism == "mnar":
        return remove_mnar(X, q=0.8, p=pct, random_state=random_state)
    raise ValueError(f"Unknown missingness mechanism: {mechanism}")


def model_registry(task: str, random_state: int) -> dict[str, object]:
    if task == "classification":
        return {
            "knn": KNeighborsClassifier(),
            "random_forest": RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
            "extra_trees": ExtraTreesClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
            "linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "svm_rbf": make_pipeline(StandardScaler(), SVC()),
        }
    return {
        "knn": KNeighborsRegressor(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
        "extra_trees": ExtraTreesRegressor(n_estimators=200, random_state=random_state, n_jobs=-1),
        "linear": make_pipeline(StandardScaler(), Ridge()),
        "svm_rbf": make_pipeline(StandardScaler(), SVR()),
    }


def score(task: str, y_true, y_pred) -> float:
    if task == "classification":
        return float(f1_score(y_true, y_pred, average="weighted"))
    return float(r2_score(y_true, y_pred))


def save_record(record: dict, output_dir: Path) -> None:
    fname = (
        f"{record['dataset_name']}_{record['missing_type']}_{record['method_name']}_"
        f"{record['downstream_model']}_pct{record['pct']}_rs{record['random_state']}.pkl"
    )
    path = output_dir / record["task"] / fname
    ensure_parent(path)
    with path.open("wb") as handle:
        pickle.dump(record, handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "downstream_multi_model")
    parser.add_argument("--max-datasets", type=int, default=1)
    parser.add_argument("--pcts", nargs="+", type=float, default=[0.1])
    parser.add_argument("--missing-types", nargs="+", default=["mcar"])
    parser.add_argument("--random-states", nargs="+", type=int, default=[42])
    parser.add_argument("--models", nargs="+", default=["knn", "random_forest", "linear"])
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()

    datasets = load_class_data() if args.task == "classification" else load_reg_data()
    methods = all_methods if args.task == "classification" else regression_methods
    if args.methods:
        methods = [m for m in methods if m.__name__ in set(args.methods)]

    for dataset_key, info in list(datasets.items())[: args.max_datasets]:
        X = info["X"]
        y = pd.Series(pd.Categorical(info["y"]).codes) if args.task == "classification" else pd.Series(info["y"]).astype(float)
        for random_state in args.random_states:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)
            models = model_registry(args.task, random_state)
            selected_models = {k: v for k, v in models.items() if k in args.models}
            for pct in args.pcts:
                for mechanism in args.missing_types:
                    X_train_miss = make_missing(X_train, mechanism, pct, random_state)
                    X_test_miss = make_missing(X_test, mechanism, pct, random_state)
                    for method in methods:
                        method_name = method.__name__
                        start_impute = time.perf_counter()
                        try:
                            imputed = method(X_train_miss, y_train, X_test_miss, random_state)
                            if not isinstance(imputed, tuple) or len(imputed) < 2:
                                continue
                            X_train_imp, X_test_imp = imputed[0], imputed[1]
                            impute_seconds = time.perf_counter() - start_impute
                        except Exception as exc:
                            print(f"Imputation failed for {info['name']} {method_name}: {exc}")
                            continue

                        for model_name, model in selected_models.items():
                            start_model = time.perf_counter()
                            try:
                                model.fit(X_train_imp, y_train)
                                pred_imp = model.predict(X_test_imp)
                                pred_full = model.predict(X_test)
                                record = {
                                    "task": args.task,
                                    "dataset_name": info["name"],
                                    "dataset_key": dataset_key,
                                    "method_name": method_name,
                                    "downstream_model": model_name,
                                    "missing_type": mechanism,
                                    "pct": pct,
                                    "random_state": random_state,
                                    "score_imp": score(args.task, y_test, pred_imp),
                                    "score_on_original_test": score(args.task, y_test, pred_full),
                                    "impute_seconds": impute_seconds,
                                    "model_seconds": time.perf_counter() - start_model,
                                }
                                save_record(record, args.output_dir)
                            except Exception as exc:
                                print(f"Model failed for {info['name']} {method_name} {model_name}: {exc}")


if __name__ == "__main__":
    main()
