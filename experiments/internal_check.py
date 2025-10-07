# %%
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import sys

# Ensure local package is preferred over any installed rfimputation
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfimputation import rfgap_impute
from rfimputation.datasets import loaders
from rfimputation.utils.missing import remove_mcar, remove_mar, remove_mnar
from rfimputation.utils.metrics import instance_metrics
from sklearn.ensemble import RandomForestClassifier

classification_datasets = loaders.load_classification_data()

# 
"""experiments/internal_check.py

Cleaned and runnable version of the notebook-ported internal check.

This script loops through all classification datasets available from
`rfimputation.datasets.loaders.load_classification_data()`, injects missing
values (MCAR), runs RF-GAP with internal checks enabled, computes instance
metrics for each imputation, plots training and test scores over iterations,
and saves the figure to `results/figures/internal/checks`.

Notes:
- The RF-GAP run can be time consuming. Parameters at the top control
  number of iterations and percent missing.
- Each dataset is processed independently; failures for one dataset do not
  stop the loop.
"""

from pathlib import Path
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from rfimputation import rfgap_impute
from rfimputation.datasets import loaders
from rfimputation.utils.missing import remove_mcar, remove_mar, remove_mnar
from rfimputation.utils.metrics import instance_metrics
from sklearn.ensemble import RandomForestClassifier
from typing import Dict, Any
from joblib import Parallel, delayed


# Configuration - tweak these as needed
RANDOM_STATE = 42
PCT = 0.5
N_ITERS = 100  # lowered default for faster runs; increase as needed
MECHANISM = 'mcar'  # one of: 'mcar', 'mar', 'mnar'
OUTPUT_DIR = Path("results/internal_checks/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_SCORES_DIR = Path("results/internal_checks/scores")
OUTPUT_SCORES_DIR.mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    """Make a filesystem-safe name from dataset name."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name)).strip("_")


def plot_and_save(scores: Dict[str, Any], test_r2: np.ndarray, test_f1: np.ndarray, dataset_name: str, key: Any,
                  n_iters: int = N_ITERS, random_state: int = RANDOM_STATE, mechanism: str = MECHANISM):
    """Create plot of train/test scores and save to disk."""
    sns.set(style="whitegrid")

    # Ensure arrays are numpy and align lengths
    train_r2 = np.asarray(scores.get("continuous", []), dtype=float)
    train_f1 = np.asarray(scores.get("categorical", []), dtype=float)
    # Ensure test arrays are numpy
    test_r2 = np.asarray(test_r2, dtype=float)
    test_f1 = np.asarray(test_f1, dtype=float)

    # Build candidate series and keep only those with length > 0
    series = {
        'Train R2': train_r2,
        'Test R2': test_r2,
        'Train F1': train_f1,
        'Test F1': test_f1,
    }

    # Filter out empty series
    existing = {k: np.asarray(v, dtype=float) for k, v in series.items() if np.asarray(v).size > 0}
    if not existing:
        print(f"No score data to plot for {dataset_name} ({key}).")
        return

    # Align lengths to the minimum available series among existing
    min_len = min(v.size for v in existing.values())
    # Slice and drop series that are all NaN after slicing
    for k in list(existing.keys()):
        arr = existing[k][:min_len]
        if not np.any(np.isfinite(arr)):
            # nothing meaningful to plot for this series
            del existing[k]
        else:
            existing[k] = arr

    if not existing:
        print(f"No finite score data to plot for {dataset_name} ({key}).")
        return

    # Compute a combined score to highlight the best iteration (where applicable)
    with np.errstate(invalid="ignore"):
        stacked = np.vstack(list(existing.values()))
        overall = np.nanmean(stacked, axis=0)

    best_idx = int(np.nanargmax(overall)) if np.any(np.isfinite(overall)) else None

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot only existing series. Keep color/style mapping consistent.
    plot_specs = {
        'Train R2': {'color': 'tab:blue', 'linestyle': '-'},
        'Test R2': {'color': 'tab:orange', 'linestyle': '-'},
        'Train F1': {'color': 'tab:blue', 'linestyle': '--'},
        'Test F1': {'color': 'tab:orange', 'linestyle': '--'},
    }

    for label in ['Train R2', 'Test R2', 'Train F1', 'Test F1']:
        if label in existing:
            spec = plot_specs.get(label, {})
            color = spec.get('color', None)
            linestyle = spec.get('linestyle', None)
            if color is not None and linestyle is not None:
                ax.plot(existing[label], label=label, color=color, linestyle=linestyle)
            elif color is not None:
                ax.plot(existing[label], label=label, color=color)
            elif linestyle is not None:
                ax.plot(existing[label], label=label, linestyle=linestyle)
            else:
                ax.plot(existing[label], label=label)

    if best_idx is not None:
        ax.axvline(best_idx, color='black', linestyle='--', alpha=0.8, label='Best (train mean)')

    ax.legend()
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Score')
    ax.set_title(f'Imputation Scores Over Iterations — {dataset_name} (key={key})')

    fname = OUTPUT_DIR / f"{safe_name(dataset_name)}_{key}_iters{n_iters}_rs{random_state}_{mechanism}.pdf"
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {fname}")


def compute_test_metrics(X: pd.DataFrame, X_imputed_list: list, missing_mask: pd.DataFrame):
    """Compute instance_metrics for each imputed DataFrame and return arrays of test r2 and f1.

    Returns arrays aligned to imputations list length.
    """
    test_r2 = []
    test_f1 = []
    for X_imp in X_imputed_list:
        try:
            m = instance_metrics(X, X_imp, missing_mask)
            # Use keys used in notebook: Average R2 and Average F1
            r2 = m.get('global_scores', {}).get('numeric', {}).get('Average R2', np.nan)
            f1 = m.get('global_scores', {}).get('categorical', {}).get('Average F1', np.nan)
        except Exception as e:
            print(f"Warning: instance_metrics failed for one imputation: {e}")
            r2 = np.nan
            f1 = np.nan
        test_r2.append(r2)
        test_f1.append(f1)
    return np.array(test_r2), np.array(test_f1)


def process_all_classification_datasets(pct: float = PCT, n_iters: int = N_ITERS, random_state: int = RANDOM_STATE,
                                        mechanism: str = MECHANISM, n_jobs: int = 1):
    """Process all classification datasets.

    If n_jobs != 1, datasets will be processed in parallel using joblib.
    """
    datasets = loaders.load_classification_data()
    print(f"Found {len(datasets)} classification datasets. Processing each dataset (n_jobs={n_jobs})...")

    def _dispatch():
        # Build iterable of tasks
        items = list(datasets.items())
        if n_jobs == 1:
            # Run sequentially for easier debugging
            for key, info in items:
                _process_single_classification_dataset(key, info, pct, n_iters, random_state, mechanism)
        else:
            Parallel(n_jobs=n_jobs)(
                delayed(_process_single_classification_dataset)(key, info, pct, n_iters, random_state, mechanism)
                for key, info in items
            )

    _dispatch()


def _process_single_classification_dataset(key, info, pct, n_iters, random_state, mechanism):
    """Top-level helper that processes a single classification dataset. Picklable for joblib."""
    name = info.get('name', f'dataset_{key}')
    print(f"\nProcessing {name} (key={key})")
    X, y = info['X'], info['y']

    try:
        mech = mechanism.lower()
        if mech == 'mcar':
            X_miss = remove_mcar(X, pct=pct, random_state=random_state)
        elif mech == 'mar':
            X_miss = remove_mar(X, q=0.8, p=pct, random_state=random_state)
        elif mech == 'mnar':
            X_miss = remove_mnar(X, q=0.8, p=pct, random_state=random_state)
        else:
            raise ValueError(f"Unknown missingness mechanism: {mechanism}")
    except Exception as e:
        print(f"Failed to create missingness for {name}: {e}")
        return

    try:
        # Run RF-GAP with internal_check and request multiple imputations + scores
        result = rfgap_impute(X_miss, y, n_iters=n_iters, return_multi_impute=True,
                              internal_check=True, return_scores=True, random_state=random_state)

        if isinstance(result, tuple) and len(result) >= 3:
            best_imp, imputations, scores = result[0], result[1], result[2]
        else:
            raise RuntimeError("Unexpected return from rfgap_impute: expected (best, imputations, scores)")

        # compute test metrics for all imputations
        test_r2, test_f1 = compute_test_metrics(X, imputations, X_miss.isnull())

        # Build scores dataframe including OOB scores and save
        train_r2 = np.asarray(scores.get('continuous', []), dtype=float)
        train_f1 = np.asarray(scores.get('categorical', []), dtype=float)
        oob_scores = np.asarray(scores.get('oob_scores', []), dtype=float)

        lengths = [len(arr) for arr in (train_r2, train_f1, test_r2, test_f1, oob_scores)]
        min_len = min([l for l in lengths if l > 0], default=0)

        if min_len > 0:
            scores_df = pd.DataFrame({
                'train_r2': pd.Series(train_r2).iloc[:min_len].reset_index(drop=True),
                'train_f1': pd.Series(train_f1).iloc[:min_len].reset_index(drop=True),
                'oob_score': pd.Series(oob_scores).iloc[:min_len].reset_index(drop=True),
                'test_r2': pd.Series(test_r2).iloc[:min_len].reset_index(drop=True),
                'test_f1': pd.Series(test_f1).iloc[:min_len].reset_index(drop=True),
            })
        else:
            scores_df = pd.DataFrame({
                'train_r2': pd.Series(train_r2),
                'train_f1': pd.Series(train_f1),
                'oob_score': pd.Series(oob_scores),
                'test_r2': pd.Series(test_r2),
                'test_f1': pd.Series(test_f1),
            })

        scores_fname = OUTPUT_SCORES_DIR / f"{safe_name(name)}_{key}_iters{n_iters}_rs{random_state}_{mechanism}.csv"
        try:
            scores_df.to_csv(scores_fname, index=False)
            print(f"Saved scores CSV: {scores_fname}")
        except Exception as e:
            print(f"Warning: failed to save scores CSV for {name} (key={key}): {e}")

        # Plot and save
        plot_and_save(scores, test_r2, test_f1, name, key, n_iters=n_iters, random_state=random_state, mechanism=mechanism)

    except Exception as e:
        print(f"Error processing {name} (key={key}): {e}")
        return


if __name__ == '__main__':
    # Run processing across all missingness mechanisms sequentially
    # and parallelize across datasets within each mechanism (n_jobs set here)
    mechanisms = ['mcar', 'mar', 'mnar']
    default_n_jobs = -2  # negative leaves some cores free
    for mech in mechanisms:
        print(f"\n=== Running mechanism: {mech} ===")
        process_all_classification_datasets(mechanism=mech, n_jobs=default_n_jobs)



