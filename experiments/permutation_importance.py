"""Runner to compute permutation importance for imputed datasets.

This module iterates datasets and imputation methods, fits a simple
model on the imputed training data and computes permutation importance
on the imputed test data. Results are saved to ``results/permutation_importance``.

The script is safe to import (doesn't run computation on import). Run
directly as a script to execute the work.
"""

from pathlib import Path
import logging
from typing import Any, Dict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.utils.multiclass import type_of_target

from methods import all_methods
from rfimputation.datasets import load_class_data
from makemissing import remove_mcar, remove_mnar, remove_mar
from missingmetrics import instance_metrics
from utils import save_to_pkl


# === Defaults / Configuration (ALL CAPS) ===
# Base output directory for all generated results
OUTPUT_BASE_DIR = Path("results/permutation_importance")

# Logging
LOG_DIR = OUTPUT_BASE_DIR.parent / "logs"
LOG_FILE_NAME = "perm_importance.log"

# Randomness
RANDOM_SEED = 42
RANDOM_STATE_COUNT = 10
RANDOM_STATE_MAX = 1_000_000

# Missingness percentages to try
PCTS = [0.10, 0.30, 0.50, 0.70]

# Train/test split
TEST_SIZE = 0.2

# Permutation importance / analysis defaults
N_REPEATS = 10
N_TOP_FEATURES = 2

# Parallelism default
N_JOBS = -2


# Configure logging
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / LOG_FILE_NAME)],
)
logger = logging.getLogger(__name__)


# Load datasets (classification datasets for now)
all_datasets = load_class_data()
data_idx = list(all_datasets.keys())


# Seed and random states
np.random.seed(RANDOM_SEED)
RANDOM_STATES = np.random.randint(1, RANDOM_STATE_MAX, RANDOM_STATE_COUNT)


def _is_classification_target(y) -> bool:
    """Return True if the target y should be treated as classification.

    Uses sklearn's type_of_target to distinguish continuous targets.
    """
    try:
        t = type_of_target(y)
        return t != "continuous"
    except Exception:
        # Fallback: if dtype is float, treat as regression
        return not np.issubdtype(np.asarray(y).dtype, np.floating)


def _to_dataframe_like(X, reference: pd.DataFrame) -> pd.DataFrame:
    """Ensure X is a DataFrame with columns matching reference when possible."""
    if isinstance(X, pd.DataFrame):
        return X.copy()
    try:
        return pd.DataFrame(X, columns=reference.columns).copy()
    except Exception:
        return pd.DataFrame(X).copy()


def process_dataset(idx: Any, pct: float, random_state: int, n_repeats: int = 10, n_top_features: int = 2) -> None:
    """Process one dataset (by key) for a single missingness pct and random seed.

    Saves results to a pickle file in results/permutation_importance.
    """
    dataset = all_datasets[idx]
    name = dataset.get("name", str(idx))
    logger.info("Processing dataset %s (pct=%s, rs=%s)", name, pct, random_state)

    X_full = dataset["X"]
    y_full = dataset["y"]

    is_classification = _is_classification_target(y_full)
    model = KNeighborsClassifier() if is_classification else KNeighborsRegressor()

    # split once per dataset/seed
    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X_full, y_full, test_size=TEST_SIZE, random_state=random_state
    )

    # Generate missingness patterns on train and test
    missing_train = {
        "mcar": remove_mcar(X_train_full, pct, random_state=random_state),
        "mnar": remove_mnar(X_train_full, q=0.8, p=pct, random_state=random_state),
        "mar": remove_mar(X_train_full, q=0.8, p=pct, random_state=random_state),
    }
    missing_test = {
        k: (remove_mcar(X_test_full, pct, random_state=random_state)
            if k == "mcar"
            else remove_mnar(X_test_full, q=0.8, p=pct, random_state=random_state)
            if k == "mnar"
            else remove_mar(X_test_full, q=0.8, p=pct, random_state=random_state))
        for k in missing_train.keys()
    }

    out_dir = OUTPUT_BASE_DIR / ("classification" if is_classification else "regression")
    out_dir.mkdir(parents=True, exist_ok=True)

    for method in all_methods:
        method_name = getattr(method, "__name__", str(method))

        for miss_type, X_miss_train in missing_train.items():
            fname = out_dir / f"{name}_{miss_type}_{method_name}_pct{int(pct*100)}_rs{random_state}.pkl"
            if fname.exists():
                logger.debug("Skipping existing file %s", fname)
                continue

            logger.info("  Method: %s, missing: %s", method_name, miss_type)
            try:
                X_miss_test = missing_test[miss_type]

                # Run imputation method: expected to return (X_imputed_train, X_imputed_test)
                X_imp_raw, X_test_imp_raw = method(X_miss_train, y_train, X_miss_test, random_state)

                # Ensure we are working with DataFrames with matching columns
                X_imp = _to_dataframe_like(X_imp_raw, X_train_full)
                X_test_imp = _to_dataframe_like(X_test_imp_raw, X_test_full)

                # Fit on imputed training data, evaluate on imputed test data
                model.fit(X_imp, y_train)
                scoring = "f1_weighted" if is_classification else None

                r = permutation_importance(
                    model,
                    X_test_imp,
                    y_test,
                    n_repeats=N_REPEATS if n_repeats is None else n_repeats,
                    random_state=random_state,
                    scoring=scoring,
                )

                # Select top features safely
                n_feats = len(r.importances_mean)
                top_k = min(N_TOP_FEATURES if n_top_features is None else n_top_features, n_feats)
                sorted_idx = np.argsort(r.importances_mean)[-top_k:]
                try:
                    # If X_test_imp has columns, map indices to names
                    imp_feature_names = list(X_test_imp.columns[sorted_idx])
                except Exception:
                    imp_feature_names = [int(i) for i in sorted_idx]

                # Compute instance-level metrics using only the important features
                X_train_imp_sel = X_imp.loc[:, imp_feature_names] if hasattr(X_imp, "loc") else X_imp
                X_test_imp_sel = X_test_imp.loc[:, imp_feature_names] if hasattr(X_test_imp, "loc") else X_test_imp
                X_train_miss_mask = X_miss_train.loc[:, imp_feature_names].isnull() if hasattr(X_miss_train, "loc") else None
                X_test_miss_mask = X_miss_test.loc[:, imp_feature_names].isnull() if hasattr(X_miss_test, "loc") else None

                score_train = instance_metrics(X_train_imp_sel, X_train_imp_sel, X_train_miss_mask)
                score_test = instance_metrics(X_test_imp_sel, X_test_imp_sel, X_test_miss_mask)

                results: Dict[str, Any] = {
                    "dataset_name": name,
                    "method_name": method_name,
                    "missing_type": miss_type,
                    "pct": pct,
                    "random_state": random_state,
                    "score_train": score_train,
                    "score_test": score_test,
                    "permutation_importance": {
                        "importances_mean": r.importances_mean.tolist(),
                        "importances_std": r.importances_std.tolist(),
                        "important_feature_names": imp_feature_names,
                    },
                }

                save_to_pkl(results, fname)

            except Exception:
                logger.exception("Error processing %s with method %s (miss_type=%s)", name, method_name, miss_type)


def main(n_jobs: int = N_JOBS) -> None:
    """Run processing in parallel over dataset keys, percentages and random states."""
    Parallel(n_jobs=n_jobs)(
        delayed(process_dataset)(idx, pct, rs)
        for idx in data_idx
        for pct in PCTS
        for rs in RANDOM_STATES
    )


if __name__ == "__main__":
    main()

