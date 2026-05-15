"""Run classification imputation experiments."""

from __future__ import annotations

import argparse
import logging
import sys
import traceback
import warnings
from pathlib import Path

from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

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
)
from rfimputation.datasets import load_class_data
from rfimputation.methods import all_methods
from rfimputation.utils.data import save_to_pkl
from rfimputation.utils.metrics import feature_metrics, instance_metrics, joint_metrics


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="R\\^2 score is not well-defined.*")
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "imputation" / "classification",
    )
    parser.add_argument(
        "--error-log",
        type=Path,
        default=PROJECT_ROOT / "results" / "logs" / "runner_class_errors.txt",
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
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s %(levelname)s %(message)s")


def select_methods(method_names: list[str] | None) -> list:
    if not method_names:
        return list(all_methods)
    requested = set(method_names)
    selected = [method for method in all_methods if method.__name__ in requested]
    missing = sorted(requested - {method.__name__ for method in selected})
    if missing:
        raise ValueError(f"Unknown method names: {', '.join(missing)}")
    return selected


def process_dataset(
    dataset_info: dict,
    pct: float,
    random_state: int,
    methods: list,
    output_dir: Path,
    error_log: Path,
    test_size: float,
    missing_types: list[str],
) -> None:
    name = dataset_info["name"]
    LOGGER.info("Processing dataset=%s pct=%s rs=%s", name, pct, random_state)

    X = dataset_info["X"]
    y = classification_target(dataset_info["y"])
    if X.empty or y.empty or X.shape[0] != len(y):
        LOGGER.warning("Skipping %s because the dataset is empty or malformed", name)
        return

    X_train, X_test, y_train, _ = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    train_missing = make_missing_patterns(X_train, pct, random_state, missing_types)
    test_missing = make_missing_patterns(X_test, pct, random_state, missing_types)

    for method in methods:
        method_name = method.__name__
        for mechanism, X_train_missing in train_missing.items():
            output_path = output_dir / f"{name}_{mechanism}_{method_name}_pct{pct}_rs{random_state}.pkl"
            if output_path.exists():
                continue
            try:
                X_test_missing = test_missing[mechanism]
                train_mask = X_train_missing.isnull()
                test_mask = X_test_missing.isnull()
                X_train_imputed, X_test_imputed = method(
                    X_train_missing,
                    y_train,
                    X_test_missing,
                    random_state,
                )
                record = {
                    "dataset_name": name,
                    "method_name": method_name,
                    "missing_type": mechanism,
                    "pct": pct,
                    "random_state": random_state,
                    "train_metrics": {
                        "instance": instance_metrics(X_train, X_train_imputed, train_mask),
                        "feature": feature_metrics(X_train, X_train_imputed, train_mask),
                        "joint": joint_metrics(X_train, X_train_imputed),
                    },
                    "test_metrics": {
                        "instance": instance_metrics(X_test, X_test_imputed, test_mask),
                        "feature": feature_metrics(X_test, X_test_imputed, test_mask),
                        "joint": joint_metrics(X_test, X_test_imputed),
                    },
                }
                save_to_pkl(record, output_path)
            except Exception as exc:  # pragma: no cover - exercise via smoke runs
                with error_log.open("a", encoding="utf-8") as handle:
                    handle.write(
                        "Error processing "
                        f"dataset={name} method={method_name} mechanism={mechanism} "
                        f"pct={pct} rs={random_state}: {exc}\n"
                    )
                    traceback.print_exc(file=handle)
                LOGGER.exception(
                    "Failed dataset=%s method=%s mechanism=%s pct=%s rs=%s",
                    name,
                    method_name,
                    mechanism,
                    pct,
                    random_state,
                )


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    output_dir = ensure_directory(args.output_dir)
    error_log = args.error_log
    ensure_directory(error_log.parent)

    datasets = list(load_class_data(use_cache=args.use_cache).values())
    if args.max_datasets is not None:
        datasets = datasets[: args.max_datasets]
    if not datasets:
        raise ValueError("No classification datasets were loaded")

    methods = select_methods(args.methods)
    random_states = build_random_states(args.random_seed, args.random_state_count)

    LOGGER.info(
        "Loaded %s classification datasets, %s methods, %s percentages, %s seeds",
        len(datasets),
        len(methods),
        len(args.pcts),
        len(random_states),
    )

    Parallel(n_jobs=args.n_jobs)(
        delayed(process_dataset)(
            dataset_info,
            pct,
            random_state,
            methods,
            output_dir,
            error_log,
            args.test_size,
            args.missing_types,
        )
        for dataset_info in datasets
        for pct in args.pcts
        for random_state in random_states
    )


if __name__ == "__main__":
    main()
