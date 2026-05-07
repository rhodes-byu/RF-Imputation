"""
Classification Dataset Imputation Runner

This script processes classification datasets through various imputation methods
and missing data mechanisms. It evaluates imputation quality using multiple
metrics and saves results for further analysis.

Features:
- Parallel processing of multiple datasets and parameter combinations
- Support for MCAR, MNAR, and MAR missing data mechanisms
- Comprehensive error handling and logging
- Automatic file existence checking to avoid redundant processing

Author: Anonymous - Cleaned up and refactored for improved maintainability
"""
print('Starting imports...')
import os
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from rfimputation.datasets import load_class_data
from rfimputation.utils.missing import remove_mcar, remove_mnar, remove_mar
from rfimputation.methods import all_methods
from rfimputation.utils.metrics import instance_metrics, feature_metrics, joint_metrics
from rfimputation.utils.data import save_to_pkl, load_from_pkl

print('Setting defaults...')
# Configuration constants
TEST_SIZE = 0.2
N_RANDOM_STATES = 10
MISSING_PERCENTAGES = [0.10, 0.30, 0.50, 0.70]
N_JOBS = -2  # Use all cores except 2
OUTPUT_DIR_NAME = "results/imputation/classification"
ERROR_LOG_FILE = "results/logs/runner_class_errors.txt"

print('Loading datasets...')
# Load datasets
try:
    class_datasets = load_class_data()
    if not class_datasets:
        raise ValueError("No classification datasets were loaded")
    data_idx = [key for key in class_datasets.keys()]
    print(f"Successfully loaded {len(class_datasets)} classification datasets")
except Exception as e:
    print(f"Error loading datasets: {e}")
    exit(1)

# Random seeds and missing percentages
np.random.seed(42)
random_states = np.random.randint(1, 1000000, N_RANDOM_STATES)
pcts = MISSING_PERCENTAGES

# Output directory
output_dir = Path(OUTPUT_DIR_NAME)
output_dir.mkdir(parents=True, exist_ok=True)

# Ensure error log directory exists
error_log_dir = Path(ERROR_LOG_FILE).parent
error_log_dir.mkdir(parents=True, exist_ok=True)


def process_dataset(idx, pct, random_state):
    """Process a single dataset with given parameters.
    
    Args:
        idx: Dataset index/key
        pct: Percentage of missing data to introduce
        random_state: Random state for reproducibility
    
    Returns:
        None: Saves results to pickle files
    """
    try:
        name = class_datasets[idx]['name']
        print(f"Processing dataset: {name}")

        X = class_datasets[idx]['X']
        y = pd.Series(pd.Categorical(class_datasets[idx]['y']).codes, name='class')

        # Validate data integrity
        if X.empty or y.empty:
            print(f"Warning: Dataset {name} has empty features or targets")
            return
        
        if X.shape[0] != len(y):
            print(f"Warning: Feature and target dimensions don't match for {name}")
            return

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=random_state
        )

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

        for method in all_methods:
            method_name = method.__name__

            for miss_type, X_miss in missing_patterns.items():
                fname = output_dir / f"{name}_{miss_type}_{method_name}_pct{pct}_rs{random_state}.pkl"
                if fname.exists():
                    continue  # Skip processing if file already exists
                
                print(f'    Processing {method_name} with {miss_type} missingness')
                try:
                    X_miss_test = missing_test_patterns[miss_type]
                    miss_mask = X_miss.isnull()
                    miss_test_mask = X_miss_test.isnull()

                    X_imp, X_test_imp = method(X_miss, y_train, X_miss_test, random_state)

                    results = {
                        "dataset_name": name,
                        "method_name": method_name,
                        "missing_type": miss_type,
                        "pct": pct,
                        "random_state": random_state,
                        "train_metrics": {
                            "instance": instance_metrics(X_train, X_imp, miss_mask),
                            "feature": feature_metrics(X_train, X_imp, miss_mask),
                            "joint": joint_metrics(X_train, X_imp)
                        },
                        "test_metrics": {
                            "instance": instance_metrics(X_test, X_test_imp, miss_test_mask),
                            "feature": feature_metrics(X_test, X_test_imp, miss_test_mask),
                            "joint": joint_metrics(X_test, X_test_imp)
                        }
                    }

                    save_to_pkl(results, fname)

                except Exception as e:
                    error_message = f"Error processing {fname} with method {method_name} on {miss_type} data: {str(e)}\n"
                    with open(ERROR_LOG_FILE, "a") as error_file:
                        error_file.write(error_message)
                        traceback.print_exc(file=error_file)
                    print(f"Error: {error_message.strip()}")
                    continue
                    
    except Exception as e:
        print(f"Fatal error processing dataset {idx}: {str(e)}")
        traceback.print_exc()

print('Beginning main execuation...')
# Parallel execution
if __name__ == "__main__":
    print(f"Starting parallel processing with {len(data_idx)} datasets, "
          f"{len(pcts)} missing percentages, and {len(random_states)} random states")
    print(f"Total jobs: {len(data_idx) * len(pcts) * len(random_states)}")
    
    Parallel(n_jobs=N_JOBS)(
        delayed(process_dataset)(idx, pct, random_state)
        for idx in data_idx
        for pct in pcts
        for random_state in random_states
    )
    
    print("Processing completed successfully!")
