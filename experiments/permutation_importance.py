"""Run permutation-importance analysis on imputed datasets."""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments._common import (
    DEFAULT_MISSING_PERCENTAGES,
    DEFAULT_MISSING_TYPES,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RANDOM_STATE_COUNT,
    DEFAULT_TEST_SIZE,
    build_random_states,
    classification_target,
    ensure_directory,
    make_missing_patterns,
    regression_target,
)
from rfimputation.datasets import load_class_data, load_reg_data
from rfimputation.methods import all_methods, regression_methods
from rfimputation.utils.data import save_to_pkl
from rfimputation.utils.metrics import instance_metrics


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="R\\^2 score is not well-defined.*")
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["classification", "regression", "both"], default="classification")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "permutation_importance",
    )
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--random-state-count", type=int, default=DEFAULT_RANDOM_STATE_COUNT)
    parser.add_argument("--pcts", nargs="+", type=float, default=DEFAULT_MISSING_PERCENTAGES)
    parser.add_argument("--missing-types", nargs="+", default=list(DEFAULT_MISSING_TYPES))
    parser.add_argument("--max-datasets", type=int)
    parser.add_argument("--n-jobs", type=int, default=-2)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--methods", nargs="+", help="Optional subset of method names to run.")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--top-k-features", type=int, default=2)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s %(levelname)s %(message)s")


def select_methods(task: str, requested: list[str] | None) -> list:
    available = list(all_methods) if task == "classification" else list(regression_methods)
    if not requested:
        return available
    requested_names = set(requested)
    selected = [method for method in available if method.__name__ in requested_names]
    missing = sorted(requested_names - {method.__name__ for method in selected})
    if missing:
        raise ValueError(f"Unknown method names for task={task}: {', '.join(missing)}")
    return selected


def make_model(task: str):
    return KNeighborsClassifier() if task == "classification" else KNeighborsRegressor()


def importance_scoring(task: str) -> str | None:
    return "f1_weighted" if task == "classification" else "r2"


def load_task_datasets(task: str, use_cache: bool, max_datasets: int | None) -> list[dict]:
    datasets = load_class_data(use_cache=use_cache) if task == "classification" else load_reg_data(use_cache=use_cache)
    values = list(datasets.values())
    if max_datasets is not None:
        values = values[:max_datasets]
    return values


def process_dataset(
    task: str,
    dataset_info: dict,
    pct: float,
    random_state: int,
    methods: list,
    output_base: Path,
    test_size: float,
    missing_types: list[str],
    n_repeats: int,
    top_k_features: int,
) -> None:
    name = dataset_info["name"]
    LOGGER.info("Processing task=%s dataset=%s pct=%s rs=%s", task, name, pct, random_state)

    X = dataset_info["X"]
    y = classification_target(dataset_info["y"]) if task == "classification" else regression_target(dataset_info["y"])
    if X.empty or y.empty or X.shape[0] != len(y):
        LOGGER.warning("Skipping %s because the dataset is empty or malformed", name)
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    train_missing = make_missing_patterns(X_train, pct, random_state, missing_types)
    test_missing = make_missing_patterns(X_test, pct, random_state, missing_types)
    model = make_model(task)
    scoring = importance_scoring(task)
    task_output_dir = ensure_directory(output_base / task)

    for method in methods:
        method_name = method.__name__
        for mechanism, X_train_missing in train_missing.items():
            output_path = task_output_dir / f"{name}_{mechanism}_{method_name}_pct{pct}_rs{random_state}.pkl"
            if output_path.exists():
                continue
            try:
                X_test_missing = test_missing[mechanism]
                X_train_imputed, X_test_imputed = method(
                    X_train_missing,
                    y_train,
                    X_test_missing,
                    random_state,
                )
                model.fit(X_train_imputed, y_train)
                importance = permutation_importance(
                    model,
                    X_test_imputed,
                    y_test,
                    n_repeats=n_repeats,
                    random_state=random_state,
                    scoring=scoring,
                )

                top_k = min(top_k_features, X_test_imputed.shape[1])
                ranked_indices = importance.importances_mean.argsort()[-top_k:]
                feature_names = list(X_test_imputed.columns[ranked_indices])

                train_reference = X_train.loc[:, feature_names]
                test_reference = X_test.loc[:, feature_names]
                train_imputed_selected = X_train_imputed.loc[:, feature_names]
                test_imputed_selected = X_test_imputed.loc[:, feature_names]
                train_mask = X_train_missing.loc[:, feature_names].isnull()
                test_mask = X_test_missing.loc[:, feature_names].isnull()

                record = {
                    "task": task,
                    "dataset_name": name,
                    "method_name": method_name,
                    "missing_type": mechanism,
                    "pct": pct,
                    "random_state": random_state,
                    "score_train": instance_metrics(train_reference, train_imputed_selected, train_mask),
                    "score_test": instance_metrics(test_reference, test_imputed_selected, test_mask),
                    "permutation_importance": {
                        "importances_mean": importance.importances_mean.tolist(),
                        "importances_std": importance.importances_std.tolist(),
                        "important_feature_names": feature_names,
                    },
                }
                save_to_pkl(record, output_path)
            except Exception:  # pragma: no cover - exercise via smoke runs
                LOGGER.exception(
                    "Failed task=%s dataset=%s method=%s mechanism=%s pct=%s rs=%s",
                    task,
                    name,
                    method_name,
                    mechanism,
                    pct,
                    random_state,
                )


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    ensure_directory(args.output_dir)

    tasks = ["classification", "regression"] if args.task == "both" else [args.task]
    random_states = build_random_states(args.random_seed, args.random_state_count)
    jobs = []

    for task in tasks:
        datasets = load_task_datasets(task, args.use_cache, args.max_datasets)
        if not datasets:
            raise ValueError(f"No datasets were loaded for task={task}")
        methods = select_methods(task, args.methods)
        LOGGER.info(
            "Loaded %s %s datasets, %s methods, %s percentages, %s seeds",
            len(datasets),
            task,
            len(methods),
            len(args.pcts),
            len(random_states),
        )
        for dataset_info in datasets:
            for pct in args.pcts:
                for random_state in random_states:
                    jobs.append(
                        delayed(process_dataset)(
                            task,
                            dataset_info,
                            pct,
                            random_state,
                            methods,
                            args.output_dir,
                            args.test_size,
                            args.missing_types,
                            args.n_repeats,
                            args.top_k_features,
                        )
                    )

    Parallel(n_jobs=args.n_jobs)(jobs)


if __name__ == "__main__":
    main()
