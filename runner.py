from runners import all_methods
from datasets import load_reg_data, load_class_data
from missingmetrics import instance_metrics, feature_metrics, joint_metrics
from joblib import Parallel, delayed
from preprocessing import missing_prep_transform
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from makemissing import remove_mcar, remove_mnar, remove_mar
import os
import pickle
from pathlib import Path
import traceback

# Load datasets
class_datasets = load_class_data()
reg_datasets = load_reg_data()
class_idx = [key for key in class_datasets.keys()]

# Random seeds and missing percentages
np.random.seed(42)
random_states = np.random.randint(1, 1000000, 10)
pcts = [.10, .30, .50, .70]

# Output directory
output_dir = Path("imputation_results")
output_dir.mkdir(parents=True, exist_ok=True)

# Save/load helpers
def save_results_to_disk(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)

def load_results_if_exists(filename):
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return pickle.load(f)
    return None

# Main processing function
def process_dataset(idx, pct, random_state):
    name = class_datasets[idx]['name']
    print(name)

    X = class_datasets[idx]['X']
    y = pd.Series(pd.Categorical(class_datasets[idx]['y']).codes, name='class')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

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
            print('    ', method_name)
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

                save_results_to_disk(results, fname)

            except Exception as e:
                error_message = f"Error processing {fname} with method {method_name} on {miss_type} data:\n"
                with open("runner_errors.txt", "a") as error_file:
                    error_file.write(error_message)
                    traceback.print_exc(file=error_file)
                print(error_message)

# Parallel execution
Parallel(n_jobs=-2)(
    delayed(process_dataset)(idx, pct, random_state)
    for idx in class_idx
    for pct in pcts
    for random_state in random_states
)
