from methods import all_methods
from datasets import load_reg_data, load_class_data
from missingmetrics import instance_metrics, feature_metrics, joint_metrics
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
# from sklearn.utils.multiclass import type_of_target
from sklearn.metrics import f1_score
from sklearn.metrics import r2_score
from missingmetrics import instance_metrics
from sklearn.inspection import permutation_importance

# Load datasets
class_datasets = load_class_data()
# reg_datasets = load_reg_data()
# all_datasets = {**reg_datasets, **class_datasets}

all_datasets = class_datasets

data_idx = [key for key in all_datasets.keys()]

# Random seeds and missing percentages
np.random.seed(42)
random_states = np.random.randint(1, 1000000, 10)
pcts = [.10, .30, .50, .70]

# Output directory - since this only handles classification datasets currently
output_dir = Path("results/permutation_importance/classification")
output_dir.mkdir(parents=True, exist_ok=True)

# Error log directory
error_log_file = "results/logs/perm_importance_errors.txt"
error_log_dir = Path(error_log_file).parent
error_log_dir.mkdir(parents=True, exist_ok=True)


# Main processing function
def process_dataset(idx, pct, random_state):
    name = all_datasets[idx]['name']
    print(name)

    X = all_datasets[idx]['X']
    y = all_datasets[idx]['y']

    y_dtype = np.asarray(y).dtype

    if np.issubdtype(y_dtype, np.floating):
        model = KNeighborsRegressor()
        y = pd.Series(pd.Categorical(all_datasets[idx]['y']).codes, name='class')
        is_classification = False
    else:
        model = KNeighborsClassifier()
        is_classification = True

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state)


    # model.fit(X_train, y_train)
    # y_pred = model.predict(X_test)
    # complete_score = f1_score(y_test, y_pred, average='weighted') if is_classification else r2_score(y_test, y_pred)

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
                X_imp, X_test_imp = method(X_miss, y_train, X_miss_test, random_state)

                # model.fit(X_imp, y_train)
                model.fit(X_train, y_train)
                r = permutation_importance(model, X_test, y_test,
                                        n_repeats = 10,
                                        random_state = random_state)
                

                # Run permutation importance on the imputed test data, not raw
                model.fit(X_train, y_train)
                r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=random_state)

                # Get column names for top 2 features
                sorted_idx = np.argsort(r.importances_mean)[-2:]
                imp_feature_names = X_test.columns[sorted_idx]


                # Safer filtering using column names (not positions)
                X_imp = X_imp[imp_feature_names]
                X_test_imp = X_test_imp[imp_feature_names]
                X = X[imp_feature_names]
                X_test = X_test[imp_feature_names]
                X_train = X_train[imp_feature_names]
                X_miss = X_miss[imp_feature_names]
                X_miss_test = X_miss_test[imp_feature_names]

                score_train = instance_metrics(X_train, X_imp, X_miss.isnull())
                score_test = instance_metrics(X_test, X_test_imp, X_miss_test.isnull())

                results = {
                    "dataset_name": name,
                    "method_name": method_name,
                    "missing_type": miss_type,
                    "pct": pct,
                    "random_state": random_state,
                    # "complete_score": complete_score,
                    "score_train": score_train,
                    "score_test": score_test,
                    "permutation_importance": {
                        "importances_mean": r.importances_mean,
                        "importances_std": r.importances_std,
                        "important_feature_names": imp_feature_names
                    }
                }

                save_to_pkl(results, fname)

            except Exception as e:
                error_message = f"Error processing {fname} with method {method_name} on {miss_type} data:\n"
                with open(error_log_file, "a") as error_file:
                    error_file.write(error_message)
                    traceback.print_exc(file=error_file)
                print(error_message)

# Parallel execution
Parallel(n_jobs=-2)(
    delayed(process_dataset)(idx, pct, random_state)
    for idx in data_idx
    for pct in pcts
    for random_state in random_states
)
