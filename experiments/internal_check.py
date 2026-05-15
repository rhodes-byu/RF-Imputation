"""Run RF-GAP internal-check analysis for classification datasets."""

from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments._common import (
    DEFAULT_RANDOM_SEED,
    classification_target,
    ensure_directory,
    make_missing_frame,
)
from rfimputation import rfgap_impute
from rfimputation.datasets import load_class_data
from rfimputation.utils.metrics import instance_metrics


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="R\\^2 score is not well-defined.*")
warnings.filterwarnings("ignore", message=".*Early stopping criterion not reached.*")

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pct", type=float, default=0.5)
    parser.add_argument("--n-iters", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--mechanisms", nargs="+", default=["mcar", "mar", "mnar"])
    parser.add_argument("--max-datasets", type=int)
    parser.add_argument("--n-jobs", type=int, default=-2)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "internal_checks" / "figures",
    )
    parser.add_argument(
        "--score-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "internal_checks" / "scores",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s %(levelname)s %(message)s")


def safe_name(name: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in str(name)).strip("_")


def compute_test_metrics(
    reference: pd.DataFrame,
    imputations: list[pd.DataFrame],
    missing_mask: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    test_r2 = []
    test_f1 = []
    for imputed in imputations:
        try:
            metrics = instance_metrics(reference, imputed, missing_mask)
            test_r2.append(metrics["global_scores"]["numeric"].get("Average R2", np.nan))
            test_f1.append(metrics["global_scores"]["categorical"].get("Average F1", np.nan))
        except Exception as exc:  # pragma: no cover - exercise via smoke runs
            LOGGER.warning("instance_metrics failed for one imputation: %s", exc)
            test_r2.append(np.nan)
            test_f1.append(np.nan)
    return np.asarray(test_r2, dtype=float), np.asarray(test_f1, dtype=float)


def save_plot(
    scores: dict,
    test_r2: np.ndarray,
    test_f1: np.ndarray,
    dataset_name: str,
    dataset_key: int,
    n_iters: int,
    random_state: int,
    mechanism: str,
    figure_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    train_r2 = np.asarray(scores.get("continuous", []), dtype=float)
    train_f1 = np.asarray(scores.get("categorical", []), dtype=float)
    series = {
        "Train R2": train_r2,
        "Test R2": test_r2,
        "Train F1": train_f1,
        "Test F1": test_f1,
    }
    existing = {label: values for label, values in series.items() if values.size}
    if not existing:
        LOGGER.warning("No score data available for %s", dataset_name)
        return

    min_len = min(values.size for values in existing.values())
    existing = {label: values[:min_len] for label, values in existing.items()}
    stacked = np.vstack(list(existing.values()))
    with np.errstate(invalid="ignore"):
        overall = np.nanmean(stacked, axis=0)
    best_idx = int(np.nanargmax(overall)) if np.isfinite(overall).any() else None

    fig, ax = plt.subplots(figsize=(10, 5))
    styles = {
        "Train R2": {"color": "tab:blue", "linestyle": "-"},
        "Test R2": {"color": "tab:orange", "linestyle": "-"},
        "Train F1": {"color": "tab:blue", "linestyle": "--"},
        "Test F1": {"color": "tab:orange", "linestyle": "--"},
    }
    for label, values in existing.items():
        ax.plot(values, label=label, **styles[label])
    if best_idx is not None:
        ax.axvline(best_idx, color="black", linestyle="--", alpha=0.8, label="Best mean train score")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Score")
    ax.set_title(f"RF-GAP internal check: {dataset_name} (key={dataset_key})")
    ax.legend()

    output_path = figure_dir / (
        f"{safe_name(dataset_name)}_{dataset_key}_iters{n_iters}_rs{random_state}_{mechanism}.pdf"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def process_dataset(
    dataset_key: int,
    dataset_info: dict,
    mechanism: str,
    pct: float,
    n_iters: int,
    random_state: int,
    figure_dir: Path,
    score_dir: Path,
) -> None:
    name = dataset_info["name"]
    LOGGER.info("Processing dataset=%s mechanism=%s", name, mechanism)
    X = dataset_info["X"]
    y = classification_target(dataset_info["y"])
    if X.empty or y.empty or X.shape[0] != len(y):
        LOGGER.warning("Skipping %s because the dataset is empty or malformed", name)
        return

    X_missing = make_missing_frame(X, mechanism, pct=pct, random_state=random_state)
    result = rfgap_impute(
        X_missing,
        y,
        n_iters=n_iters,
        return_multi_impute=True,
        internal_check=True,
        return_scores=True,
        random_state=random_state,
    )
    if not (isinstance(result, tuple) and len(result) >= 3):
        raise RuntimeError("Expected rfgap_impute to return (best_imputation, imputations, scores)")

    _, imputations, scores = result[:3]
    test_r2, test_f1 = compute_test_metrics(X, imputations, X_missing.isnull())
    train_r2 = np.asarray(scores.get("continuous", []), dtype=float)
    train_f1 = np.asarray(scores.get("categorical", []), dtype=float)
    oob_scores = np.asarray(scores.get("oob_scores", []), dtype=float)

    max_len = max(train_r2.size, train_f1.size, oob_scores.size, test_r2.size, test_f1.size)
    scores_df = pd.DataFrame(
        {
            "train_r2": pd.Series(train_r2, dtype=float),
            "train_f1": pd.Series(train_f1, dtype=float),
            "oob_score": pd.Series(oob_scores, dtype=float),
            "test_r2": pd.Series(test_r2, dtype=float),
            "test_f1": pd.Series(test_f1, dtype=float),
        },
        index=range(max_len),
    )
    score_path = score_dir / f"{safe_name(name)}_{dataset_key}_iters{n_iters}_rs{random_state}_{mechanism}.csv"
    scores_df.to_csv(score_path, index=False)
    save_plot(scores, test_r2, test_f1, name, dataset_key, n_iters, random_state, mechanism, figure_dir)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    figure_dir = ensure_directory(args.figure_dir)
    score_dir = ensure_directory(args.score_dir)

    datasets = load_class_data(use_cache=args.use_cache)
    items = list(datasets.items())
    if args.max_datasets is not None:
        items = items[: args.max_datasets]
    if not items:
        raise ValueError("No classification datasets were loaded")

    jobs = []
    for mechanism in args.mechanisms:
        for dataset_key, dataset_info in items:
            jobs.append(
                delayed(process_dataset)(
                    dataset_key,
                    dataset_info,
                    mechanism,
                    args.pct,
                    args.n_iters,
                    args.random_state,
                    figure_dir,
                    score_dir,
                )
            )
    Parallel(n_jobs=args.n_jobs)(jobs)


if __name__ == "__main__":
    main()
