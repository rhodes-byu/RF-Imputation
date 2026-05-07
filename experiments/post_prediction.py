from methods import all_methods
from rfimputation.datasets import load_reg_data, load_class_data
from rfimputation.utils.metrics import instance_metrics, feature_metrics, joint_metrics
from joblib import Parallel, delayed
from makemissing import missing_prep_transform
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from makemissing import remove_mcar, remove_mnar, remove_mar
import os
import pickle
from pathlib import Path
import traceback
from utils import save_to_pkl, load_from_pkl
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import f1_score, r2_score
from typing import Tuple, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# Load datasets
class_datasets = load_class_data()
reg_datasets = load_reg_data()

# Keep datasets separate and also expose a merged dict for iteration convenience
all_datasets = {**reg_datasets, **class_datasets}
data_idx = list(all_datasets.keys())

# Map dataset key -> type for reliable detection
dataset_types = {k: 'regression' for k in reg_datasets.keys()}
dataset_types.update({k: 'classification' for k in class_datasets.keys()})

# Random seeds and missing percentages

np.random.seed(42)
random_states = np.random.randint(1, 1000000, 10)
pcts = [0.10, 0.30, 0.50, 0.70]

# Output directories organized by problem type
output_base = Path("results/post_prediction")
classification_out = output_base / "classification"
regression_out = output_base / "regression"
classification_out.mkdir(parents=True, exist_ok=True)
regression_out.mkdir(parents=True, exist_ok=True)

# Error log directory
error_log_file = output_base.parent / "logs" / "post_pred_errors.txt"
error_log_file.parent.mkdir(parents=True, exist_ok=True)


# Main processing function
def _choose_model_and_prepare_y(dataset_key: Any, y) -> Tuple[Any, pd.Series, bool]:
    """Choose model based on dataset type and ensure y is a pandas Series.

    Returns: (model, y_series, is_classification)
    """
    dtype = dataset_types.get(dataset_key)
    if dtype == 'regression':
        model = KNeighborsRegressor()
        # Ensure numeric
        y_ser = pd.Series(y).astype(float).reset_index(drop=True)
        is_classification = False
    else:
        model = KNeighborsClassifier()
        # Ensure categorical labels remain as-is
        y_ser = pd.Series(y).reset_index(drop=True)
        is_classification = True
    return model, y_ser, is_classification


def process_dataset(idx, pct, random_state):
    name = all_datasets[idx].get('name', idx)
    logging.info('Processing dataset: %s (pct=%s rs=%s)', name, pct, random_state)

    X = all_datasets[idx].get('X')
    y = all_datasets[idx].get('y')

    # Basic safety checks
    if X is None or y is None:
        logging.warning('Skipping %s: X or y is None', name)
        return
    if len(X) == 0 or len(y) == 0:
        logging.warning('Skipping %s: empty X or y', name)
        return

    model, y_series, is_classification = _choose_model_and_prepare_y(idx, y)

    # Split
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y_series, test_size=0.2, random_state=random_state)
    except Exception:
        logging.exception('Train/test split failed for %s', name)
        return

    # Baseline complete-data model
    try:
        model.fit(X_train, y_train)
        y_pred_complete = model.predict(X_test)
        complete_score = f1_score(y_test, y_pred_complete, average='weighted') if is_classification else r2_score(y_test, y_pred_complete)
    except Exception:
        logging.exception('Baseline model fit/predict failed for %s', name)
        complete_score = None

    # Create missing patterns for train and test
    missing_patterns = {
        "mcar": remove_mcar(X_train, pct, random_state=random_state),
        "mnar": remove_mnar(X_train, q=0.8, p=pct, random_state=random_state),
        "mar": remove_mar(X_train, q=0.8, p=pct, random_state=random_state),
    }
    missing_test_patterns = {
        "mcar": remove_mcar(X_test, pct, random_state=random_state),
        "mnar": remove_mnar(X_test, q=0.8, p=pct, random_state=random_state),
        "mar": remove_mar(X_test, q=0.8, p=pct, random_state=random_state),
    }

    # Select output directory based on problem type
    out_dir = classification_out if is_classification else regression_out

    for method in all_methods:
        method_name = getattr(method, '__name__', str(method))

        for miss_type, X_miss in missing_patterns.items():
            fname = out_dir / f"{name}_{miss_type}_{method_name}_pct{pct}_rs{random_state}.pkl"
            if fname.exists():
                logging.debug('Skipping existing file %s', fname)
                continue
            logging.info('  Method: %s, missing: %s', method_name, miss_type)
            try:
                X_miss_test = missing_test_patterns[miss_type]

                # Some methods may return (X_imp, X_test_imp) or similar; validate
                out = method(X_miss, y_train, X_miss_test, random_state)
                if not (isinstance(out, (list, tuple)) and len(out) >= 2):
                    raise ValueError(f'Method {method_name} did not return (X_imp, X_test_imp)')
                X_imp, X_test_imp = out[0], out[1]

                # Fit on imputed train, predict on imputed test
                model.fit(X_imp, y_train)
                y_pred_imp = model.predict(X_test_imp)

                # For comparison, also predict with model trained on imputed train but using original X_test if shapes allow
                try:
                    y_pred_on_original_test = model.predict(X_test)
                except Exception:
                    y_pred_on_original_test = None

                # Compute scores
                if is_classification:
                    score_imp = f1_score(y_test, y_pred_imp, average='weighted')
                    score_on_original = f1_score(y_test, y_pred_on_original_test, average='weighted') if y_pred_on_original_test is not None else None
                else:
                    score_imp = r2_score(y_test, y_pred_imp)
                    score_on_original = r2_score(y_test, y_pred_on_original_test) if y_pred_on_original_test is not None else None

                results = {
                    "dataset_name": name,
                    "method_name": method_name,
                    "missing_type": miss_type,
                    "pct": pct,
                    "random_state": random_state,
                    "is_classification": is_classification,
                    "complete_score": complete_score,
                    "score_imp": score_imp,
                    "score_on_original_test": score_on_original,
                }

                save_to_pkl(results, fname)

            except Exception:
                error_message = f"Error processing dataset={name}, method={method_name}, miss_type={miss_type}, pct={pct}, rs={random_state}\n"
                with open(error_log_file, "a") as error_file:
                    error_file.write(error_message)
                    traceback.print_exc(file=error_file)
                logging.exception(error_message)

# Parallel execution
Parallel(n_jobs=20)(
    delayed(process_dataset)(idx, pct, random_state)
    for idx in data_idx
    for pct in pcts
    for random_state in random_states
)
