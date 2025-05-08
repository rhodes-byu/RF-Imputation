import numpy as np
import pandas as pd
from rfgap import RFGAP
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score
from scipy.stats import pearsonr
from sklearn.inspection import permutation_importance

from missingmetrics import missing_metrics, instance_metrics, feature_metrics, joint_metrics
from rfgapimpute import mean_impute, knn_impute, rfgap_impute
from kmeansimpute import kmeans_impute
from emimpute import impute_em
from preprocessing import missing_prep_transform, train_test, remove_mcar, get_missing_df
from methods import run_median, run_missforest, run_knn, run_mice

import sklearn.neighbors._base 
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest 
from joblib import Parallel, delayed
from multiprocessing import Manager
import json

# Function to evaluate KNN classifier
def evaluate_knn(x_train, y_train, x_test, y_test):
    knn = KNeighborsRegressor(n_neighbors=5)
    knn.fit(x_train, y_train)
    y_pred = knn.predict(x_test)
    knn_metrics = {

        # 'accuracy': accuracy_score(y_test, y_pred),
        # 'f1': f1_score(y_test, y_pred, average='weighted'),
        'mse': mean_squared_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred)

    }
    return knn, knn_metrics

# Function to run MissForest with y as a feature
def run_missforest_with_y_as_feature(df_missing, y_train):
    df_with_y = pd.concat([df_missing, y_train], axis=1)
    missforest_y_as_feature_df = run_missforest(df_with_y)
    missforest_y_as_feature_df = missforest_y_as_feature_df.drop(columns=y_train.name)
    return missforest_y_as_feature_df

# Function to run KNN with y as a feature
def run_knn_with_y_as_feature(df_missing, y_train, k=5):
    df_with_y = pd.concat([df_missing, y_train], axis=1)
    knn_y_as_feature_df = run_knn(df_with_y, k=k)
    knn_y_as_feature_df = knn_y_as_feature_df.drop(columns=y_train.name)
    return knn_y_as_feature_df

# Function to run MICE with y as a feature
def run_mice_with_y_as_feature(df_missing, y_train):
    df_with_y = pd.concat([df_missing, y_train], axis=1)
    mice_y_as_feature_df = run_mice(df_with_y)
    mice_y_as_feature_df = mice_y_as_feature_df.drop(columns=y_train.name)
    return mice_y_as_feature_df

# List of methods that require test labels
methods_requiring_test_labels = ['class_median', 'missforest_class', 'missforest_y_as_feature', 'knn_class', 'knn_y_as_feature', 'mice_class', 'mice_y_as_feature']

# Function to create a feature importance dictionary
def create_feature_importance_dict(method, name, seed, pct, feature, importance_score, metric_value, metric_type, importance_scores_list, features, all_instance_metrics):
    feature_metrics_dict = {
        'method': method,
        'dataset': name,
        'random_state': seed,
        'pct_removed': pct,
        'feature': feature,
        'Importance Score': importance_score,
        'RMSE': float('nan'),
        'F1': float('nan')
    }

    # Set the appropriate metric value
    if metric_type == 'RMSE':
        feature_metrics_dict['RMSE'] = metric_value
    elif metric_type == 'F1':
        feature_metrics_dict['F1'] = metric_value

    return feature_metrics_dict

# Function to load imputed datasets and evaluate predictive performance
def evaluate_predictive_performance(pct, seed, name):
    results = []
    # feature_metrics_list = []

    try:
        # Load the original dataset
        dataset = pd.read_csv(f'/yunity/sballs9/RF-Imputation/datasets/regression/{name}.csv')
        print(f"Loaded dataset {name} with shape {dataset.shape}")

        df_missing, x_train, x_test, x_test_missing, y_train, y_test = get_missing_df(dataset, pct, seed)
        print(f"Generated missing data with {pct*100}% missing values")
        print(f"Shapes - df_missing: {df_missing.shape}, x_train: {x_train.shape}, x_test: {x_test.shape}, x_test_missing: {x_test_missing.shape}, y_train: {y_train.shape}, y_test: {y_test.shape}")

        missing = df_missing.isnull()

        test_missing = x_test_missing.isnull()

        # Impute the datasets using different methods
        imputed_datasets = {}
        try:
            print("Running global_median imputation")
            imputed_datasets['global_median'] = run_median(df_missing)
            print("Completed global_median imputation")
        except Exception as e:
            print(f"Error in global_median imputation: {e}")

        # try:
        #     print("Running class_median imputation")
        #     imputed_datasets['class_median'] = run_median(df_missing, y_train)
        #     print("Completed class_median imputation")
        # except Exception as e:
        #     print(f"Error in class_median imputation: {e}")

        try:
            print("Running missforest imputation")
            imputed_datasets['missforest'] = run_missforest(df_missing)
            print("Completed missforest imputation")
        except Exception as e:
            print(f"Error in missforest imputation: {e}")

        # try:
        #     print("Running missforest_class imputation")
        #     imputed_datasets['missforest_class'] = run_missforest(df_missing, y_train)
        #     print("Completed missforest_class imputation")
        # except Exception as e:
        #     print(f"Error in missforest_class imputation: {e}")

        # try:
        #     print("Running missforest_y_as_feature imputation")
        #     imputed_datasets['missforest_y_as_feature'] = run_missforest_with_y_as_feature(df_missing, y_train)
        #     print("Completed missforest_y_as_feature imputation")
        # except Exception as e:
        #     print(f"Error in missforest_y_as_feature imputation: {e}")

        try:
            print("Running knn imputation")
            imputed_datasets['knn'] = run_knn(df_missing, k=5)
            print("Completed knn imputation")
        except Exception as e:
            print(f"Error in knn imputation: {e}")

        # try:
        #     print("Running knn_class imputation")
        #     imputed_datasets['knn_class'] = run_knn(df_missing, y_train, k=5)
        #     print("Completed knn_class imputation")
        # except Exception as e:
        #     print(f"Error in knn_class imputation: {e}")

        # try:
        #     print("Running knn_y_as_feature imputation")
        #     imputed_datasets['knn_y_as_feature'] = run_knn_with_y_as_feature(df_missing, y_train, k=5)
        #     print("Completed knn_y_as_feature imputation")
        # except Exception as e:
        #     print(f"Error in knn_y_as_feature imputation: {e}")

        try:
            print("Running mice imputation")
            imputed_datasets['mice'] = run_mice(df_missing)
            print("Completed mice imputation")
        except Exception as e:
            print(f"Error in mice imputation: {e}")

        # try:
        #     print("Running mice_class imputation")
        #     imputed_datasets['mice_class'] = run_mice(df_missing, y_train)
        #     print("Completed mice_class imputation")
        # except Exception as e:
        #     print(f"Error in mice_class imputation: {e}")

        # try:
        #     print("Running mice_y_as_feature imputation")
        #     imputed_datasets['mice_y_as_feature'] = run_mice_with_y_as_feature(df_missing, y_train)
        #     print("Completed mice_y_as_feature imputation")
        # except Exception as e:
        #     print(f"Error in mice_y_as_feature imputation: {e}")

        try:
            print("Running rfgap_mean imputation")
            imputed_datasets['rfgap_mean'] = rfgap_impute(x=df_missing, y=y_train, global_initialization=False, internal_check=True)
            print("Completed rfgap_mean imputation")
        except Exception as e:
            print(f"Error in rfgap_mean imputation: {e}")

        try:
            print("Running rfgap_median imputation")
            imputed_datasets['rfgap_median'] = rfgap_impute(x=df_missing, y=y_train, initialization='median', global_initialization=False, internal_check=True)
            print("Completed rfgap_median imputation")
        except Exception as e:
            print(f"Error in rfgap_median imputation: {e}")

        try:
            print("Running rfgap_knn imputation")
            imputed_datasets['rfgap_knn'] = rfgap_impute(x=df_missing, y=y_train, initialization='knn', global_initialization=False, internal_check=True)
            print("Completed rfgap_knn imputation")
        except Exception as e:
            print(f"Error in rfgap_knn imputation: {e}")

        # try:
        #     print("Running k_means imputation")
        #     imputed_datasets['k_means'] = kmeans_impute(df_missing, k=3, random_state=seed)
        #     print("Completed k_means imputation")
        # except Exception as e:
        #     print(f"Error in k_means imputation: {e}")

        for method, imputed_df in imputed_datasets.items():
            try:
                imputed_test_df = None
                
                print(f"Evaluating method: {method} with {pct*100}% data removed and seed {seed}")
                print(f"Imputed dataset shape: {imputed_df.shape}")
                # Evaluate on the full test set
                knn, knn_metrics_full = evaluate_knn(imputed_df, y_train, x_test, y_test)
                
                # Store the results for the full test set
                knn_metrics = {
                    'method': method,
                    'dataset': name,
                    'random_state': seed,
                    'pct_removed': pct,
                    # 'KNN Accuracy (Full Test Set)': knn_metrics_full['accuracy'],
                    # 'KNN F1 (Full Test Set)': knn_metrics_full['f1'],
                    # 'KNN Accuracy (Imputed Test Set)': float('nan'),
                    # 'KNN F1 (Imputed Test Set)': float('nan'),
                    'KNN MSE (Full Test Set)': knn_metrics_full['mse'],
                    'KNN R2 (Full Test Set)': knn_metrics_full['r2'],
                    'KNN MSE (Imputed Test Set)': float('nan'),
                    'KNN R2 (Imputed Test Set)': float('nan'),
                }
                
                # Skip evaluation on the imputed test set for methods that require test labels
                if method in methods_requiring_test_labels:
                    results.append(knn_metrics)
                else:
                    # Impute the test set using the same method
                    if method == 'global_median':
                        imputed_test_df = run_median(x_test_missing)
                    elif method == 'missforest':
                        imputed_test_df = run_missforest(x_test_missing)
                    elif method == 'knn':
                        imputed_test_df = run_knn(x_test_missing, k=5)
                    elif method == 'mice':
                        imputed_test_df = run_mice(x_test_missing)
                    elif method == 'rfgap_mean':
                        imputed_train_df, imputed_test_df = rfgap_impute(x=df_missing, y=y_train, x_test=x_test_missing, global_initialization=False, internal_check=True)
                    elif method == 'rfgap_median':
                        imputed_train_df, imputed_test_df = rfgap_impute(x=df_missing, y=y_train, x_test=x_test_missing, initialization='median', global_initialization=False, internal_check=True)
                    elif method == 'rfgap_knn':
                        imputed_train_df, imputed_test_df = rfgap_impute(x=df_missing, y=y_train, x_test=x_test_missing, initialization='knn', global_initialization=False, internal_check=True)            
                    # elif method == 'k_means':
                    #     imputed_test_df = kmeans_impute(x_test_missing, k=3, random_state=seed)
                    
                    # Evaluate on the imputed test set
                    knn, knn_metrics_imputed = evaluate_knn(imputed_df, y_train, imputed_test_df, y_test)
                    
                    # Add the imputed test set metrics to the results
                    knn_metrics.update({
                        'KNN MSE (Imputed Test Set)': knn_metrics_imputed['mse'],
                        'KNN R2 (Imputed Test Set)': knn_metrics_imputed['r2'],
                    })
                    
                    results.append(knn_metrics)

                # if imputed_test_df is not None:
                #     # Calculate permutation importance
                #     perm_importance = permutation_importance(knn, imputed_test_df, y_test, n_repeats=10, random_state=42)
                #     # try to use y_test instead of y_train
                #     importance_scores = perm_importance['importances_mean']

                #     # Ensure the order of features is consistent
                #     features = x_test.columns
                #     importance_scores_list = [importance_scores[features.get_loc(feature)] for feature in features]

                #     # Calculate instance metrics
                #     inst_metrics = instance_metrics(x_test, imputed_test_df, test_missing)

                #     # Create a dictionary to store feature-specific metrics
                #     for feature in features:
                #         try:

                #             if feature in inst_metrics['feature_scores']['numeric']:
                #                 metric_value = inst_metrics['feature_scores']['numeric'][feature]['RMSE']
                #                 feature_metrics_dict = create_feature_importance_dict(
                #                     method, name, seed, pct, feature, importance_scores[features.get_loc(feature)],
                #                     metric_value, 'RMSE',
                #                     importance_scores_list, features,
                #                     inst_metrics['feature_scores']['numeric']
                #                 )                            
                #             else:
                #                 metric_value = inst_metrics['feature_scores']['categorical'][feature]['F1']
                #                 feature_metrics_dict = create_feature_importance_dict(
                #                     method, name, seed, pct, feature, importance_scores[features.get_loc(feature)],
                #                     metric_value, 'F1',
                #                     importance_scores_list, features,
                #                     inst_metrics['feature_scores']['categorical']
                #                 )

                #             feature_metrics_list.append(feature_metrics_dict)
                #         except Exception as e:
                #             print(f"Error in creating feature importance dictionary for feature {feature}: {e}")
                        
                # else: 
                #     pass

            except Exception as method_exception:
                print(f"Error in evaluating predictive performance for method {method} with random seed {seed} and {pct*100}% missing data for dataset {name}: {method_exception}")

    except Exception as e:
        print(f"Error in evaluating predictive performance with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

    return results

if __name__ == '__main__':
    datasets = ['abalone', 'auction_verification', 'cars', 'ConcreteSlumpTest', 'forest_fires', 'QSAR_fish_toxicity', 'red_wine', 'socmob', 'solar_flare', 'space_ga', 'student_performance_por', 'white_wine', 'AirfoilSelfNoise', 'Automobile', 'AutoMPG', 'CommunityCrime', 'ConcreteCompressiveStrength', 'EnergyEfficiency', 'Hydrodynamics', 'IstanbulStock', 'OpticalNetwork', 'Parkinsons', 'SML2010']     
    random_seeds = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606] 
    percents_removed = [0.1, 0.3, 0.5, 0.7] 

    # Create a list of tuples containing all possible combinations of parameters
    params = [(pct, seed, name) for name in datasets for seed in random_seeds for pct in percents_removed]

    # Initialize a list to store all metrics
    all_metrics_list = []
    # all_feature_metrics_list = []

    # Run the evaluation function in parallel
    # feature_metrics_list = Parallel(n_jobs=-1)(delayed(evaluate_predictive_performance)(pct, seed, name) for pct, seed, name in params)
    results = Parallel(n_jobs=-1)(delayed(evaluate_predictive_performance)(pct, seed, name) for pct, seed, name in params)

    # Unpack the results into separate lists
    # for feature_metrics_set in feature_metrics_list:
    #     all_feature_metrics_list.extend(feature_metrics_set)
    
    for result in results:
        all_metrics_list.append(result)

    # Save the all_metrics_list to a file
    with open('predictive_performance_metrics_reg.json', 'w') as f:
        json.dump(all_metrics_list, f)

    # # Save the all_feature_metrics_list to a file
    # with open('feature_metrics.json', 'w') as f:
    #     json.dump(all_feature_metrics_list, f)