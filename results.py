import numpy as np
import pandas as pd
from rfgap import RFGAP
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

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



def loop(pct, seed, name):
    results = []

    try:
        # dataset = pd.read_csv(f'/Users/samballs/Documents/STAT_RESEARCH/RF-Imputation/datasets/classification/{name}.csv')
        dataset = pd.read_csv(f'/Users/samballs/Documents/STAT_RESEARCH/RF-Imputation/datasets/regression/{name}.csv')

        df_missing, x_train, x_test, x_test_missing, y_train, y_test = get_missing_df(dataset, pct, seed)

        missing = df_missing.isnull()

        test_missing = x_test_missing.isnull()

        # Function to create a metrics dictionary
        def create_metrics_dict(method_name, inst_metrics, feat_metrics, joint_metrics):
            metrics_dict = {
                'dataset': name,
                'random_state': seed,
                'pct_removed': pct,
                'method': method_name,
                'R2': inst_metrics['global_scores']['numeric']['Average R2'],
                'RMSE': inst_metrics['global_scores']['numeric']['Average RMSE'],
                'MAE': inst_metrics['global_scores']['numeric']['Average MAE'],
                'MAPE': inst_metrics['global_scores']['numeric']['Average MAPE'],
                'Pearson': inst_metrics['global_scores']['numeric']['Average Pearson'],
                'Spearman': inst_metrics['global_scores']['numeric']['Average Spearman'],
                'Accuracy': inst_metrics['global_scores']['categorical']['Average Accuracy'],
                'F1': inst_metrics['global_scores']['categorical']['Average F1'],
                'Sensitivity': inst_metrics['global_scores']['categorical']['Average Sensitivity'],
                'Mutual Info': inst_metrics['global_scores']['categorical']['Average Mutual Info'],
                'Joint Metrics': joint_metrics,
                'Wasserstein Distance': np.nan if feat_metrics is None else feat_metrics['global_scores']['numeric']['Average Wasserstein Distance'],
                'KL Divergence': np.nan if feat_metrics is None else feat_metrics['global_scores']['numeric']['Average KL Divergence']
            }
            return metrics_dict

        # Median
        try:
            median_df = run_median(df_missing)
            median_inst_metrics = instance_metrics(x_train, median_df, missing)
            median_joint_metrics = joint_metrics(x_train, median_df)
            median_metrics = create_metrics_dict('median', median_inst_metrics, None, median_joint_metrics)
            results.append(median_metrics)
        except Exception as e:
            print(f"Error in Median with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # Median (Test)
        try:
            median_test_df = run_median(x_test_missing)
            median_test_inst_metrics = instance_metrics(x_test, median_test_df, test_missing)
            median_test_joint_metrics = joint_metrics(x_test, median_test_df)
            median_test_metrics = create_metrics_dict('median_test', median_test_inst_metrics, None, median_test_joint_metrics)
            results.append(median_test_metrics)
        except Exception as e:
            print(f"Error in Median (Test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # Median (Class)
        try:
            median_class_df = run_median(df_missing, y_train)
            median_class_inst_metrics = instance_metrics(x_train, median_class_df, missing)
            median_class_feat_metrics = feature_metrics(x_train, median_class_df, missing)
            median_class_joint_metrics = joint_metrics(x_train, median_class_df)
            median_class_metrics = create_metrics_dict('median_class', median_class_inst_metrics, median_class_feat_metrics, median_class_joint_metrics)
            results.append(median_class_metrics)
        except Exception as e:
            print(f"Error in Median (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest
        try:
            missforest_df = run_missforest(df_missing)
            missforest_inst_metrics = instance_metrics(x_train, missforest_df, missing)
            missforest_feat_metrics = feature_metrics(x_train, missforest_df, missing)
            missforest_joint_metrics = joint_metrics(x_train, missforest_df)
            missforest_metrics = create_metrics_dict('missforest', missforest_inst_metrics, missforest_feat_metrics, missforest_joint_metrics)
            results.append(missforest_metrics)
        except Exception as e:
            print(f"Error in MissForest with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest (Class)
        try:
            missforest_class_df = run_missforest(df_missing, y_train)
            missforest_class_inst_metrics = instance_metrics(x_train, missforest_class_df, missing)
            missforest_class_feat_metrics = feature_metrics(x_train, missforest_class_df, missing)
            missforest_class_joint_metrics = joint_metrics(x_train, missforest_class_df)
            missforest_class_metrics = create_metrics_dict('missforest_class', missforest_class_inst_metrics, missforest_class_feat_metrics, missforest_class_joint_metrics)
            results.append(missforest_class_metrics)
        except Exception as e:
            print(f"Error in MissForest (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest (y_train as feature)
        try:
            df_with_y = pd.concat([df_missing, y_train], axis=1)
            missforest_y_as_feature_df = run_missforest(df_with_y)
            missforest_y_as_feature_df = missforest_y_as_feature_df.drop(columns=y_train.name)
            missforest_y_as_feature_inst_metrics = instance_metrics(x_train, missforest_y_as_feature_df, missing)
            missforest_y_as_feature_feat_metrics = feature_metrics(x_train, missforest_y_as_feature_df, missing)
            missforest_y_as_feature_joint_metrics = joint_metrics(x_train, missforest_y_as_feature_df)
            missforest_y_as_feature_metrics = create_metrics_dict('missforest_y_as_feature', missforest_y_as_feature_inst_metrics, missforest_y_as_feature_feat_metrics, missforest_y_as_feature_joint_metrics)
            results.append(missforest_y_as_feature_metrics)
        except Exception as e:
            print(f"Error in MissForest (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest (test)
        try:
            missforest_test_df = run_missforest(x_test_missing)
            missforest_test_inst_metrics = instance_metrics(x_test, missforest_test_df, test_missing)
            missforest_test_feat_metrics = feature_metrics(x_test, missforest_test_df, test_missing)
            missforest_test_joint_metrics = joint_metrics(x_test, missforest_test_df)
            missforest_test_metrics = create_metrics_dict('missforest_test', missforest_test_inst_metrics, missforest_test_feat_metrics, missforest_test_joint_metrics)
            results.append(missforest_test_metrics)
        except Exception as e:
            print(f"Error in MissForest (test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN
        try:
            knn_df = run_knn(df_missing, k=5)
            knn_inst_metrics = instance_metrics(x_train, knn_df, missing)
            knn_feat_metrics = feature_metrics(x_train, knn_df, missing)
            knn_joint_metrics = joint_metrics(x_train, knn_df)
            knn_metrics = create_metrics_dict('knn', knn_inst_metrics, knn_feat_metrics, knn_joint_metrics)
            results.append(knn_metrics)
        except Exception as e:
            print(f"Error in KNN with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN (Class)
        try:
            knn_class_df = run_knn(df_missing, y_train, k=5)
            knn_class_inst_metrics = instance_metrics(x_train, knn_class_df, missing)
            knn_class_feat_metrics = feature_metrics(x_train, knn_class_df, missing)
            knn_class_joint_metrics = joint_metrics(x_train, knn_class_df)
            knn_class_metrics = create_metrics_dict('knn_class', knn_class_inst_metrics, knn_class_feat_metrics, knn_class_joint_metrics)
            results.append(knn_class_metrics)
        except Exception as e:
            print(f"Error in KNN (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN (y_train as feature)
        try:
            df_with_y = pd.concat([df_missing, y_train], axis=1)
            knn_y_as_feature_df = run_knn(df_with_y, k=5)
            knn_y_as_feature_df = knn_y_as_feature_df.drop(columns=y_train.name)
            knn_y_as_feature_inst_metrics = instance_metrics(x_train, knn_y_as_feature_df, missing)
            knn_y_as_feature_feat_metrics = feature_metrics(x_train, knn_y_as_feature_df, missing)
            knn_y_as_feature_joint_metrics = joint_metrics(x_train, knn_y_as_feature_df)
            knn_y_as_feature_metrics = create_metrics_dict('knn_y_as_feature', knn_y_as_feature_inst_metrics, knn_y_as_feature_feat_metrics, knn_y_as_feature_joint_metrics)
            results.append(knn_y_as_feature_metrics)
        except Exception as e:
            print(f"Error in KNN (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN (test)
        try:
            knn_test_df = run_knn(x_test_missing, k=5)
            knn_test_inst_metrics = instance_metrics(x_test, knn_test_df, test_missing)
            knn_test_feat_metrics = feature_metrics(x_test, knn_test_df, test_missing)
            knn_test_joint_metrics = joint_metrics(x_test, knn_test_df)
            knn_test_metrics = create_metrics_dict('knn_test', knn_test_inst_metrics, knn_test_feat_metrics, knn_test_joint_metrics)
            results.append(knn_test_metrics)
        except Exception as e:
            print(f"Error in KNN (test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE
        try:
            mice_df = run_mice(df_missing)
            mice_inst_metrics = instance_metrics(x_train, mice_df, missing)
            mice_feat_metrics = feature_metrics(x_train, mice_df, missing)
            mice_joint_metrics = joint_metrics(x_train, mice_df)
            mice_metrics = create_metrics_dict('mice', mice_inst_metrics, mice_feat_metrics, mice_joint_metrics)
            results.append(mice_metrics)
        except Exception as e:
            print(f"Error in MICE with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE (Class)
        try:
            mice_class_df = run_mice(df_missing, y_train)
            mice_class_inst_metrics = instance_metrics(x_train, mice_class_df, missing)
            mice_class_feat_metrics = feature_metrics(x_train, mice_class_df, missing)
            mice_class_joint_metrics = joint_metrics(x_train, mice_class_df)
            mice_class_metrics = create_metrics_dict('mice_class', mice_class_inst_metrics, mice_class_feat_metrics, mice_class_joint_metrics)
            results.append(mice_class_metrics)
        except Exception as e:
            print(f"Error in MICE (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE (y_train as feature)
        try:
            df_with_y = pd.concat([df_missing, y_train], axis=1)
            mice_y_as_feature_df = run_mice(df_with_y)
            mice_y_as_feature_df = mice_y_as_feature_df.drop(columns=y_train.name)
            mice_y_as_feature_inst_metrics = instance_metrics(x_train, mice_y_as_feature_df, missing)
            mice_y_as_feature_feat_metrics = feature_metrics(x_train, mice_y_as_feature_df, missing)
            mice_y_as_feature_joint_metrics = joint_metrics(x_train, mice_y_as_feature_df)
            mice_y_as_feature_metrics = create_metrics_dict('mice_y_as_feature', mice_y_as_feature_inst_metrics, mice_y_as_feature_feat_metrics, mice_y_as_feature_joint_metrics)
            results.append(mice_y_as_feature_metrics)
        except Exception as e:
            print(f"Error in MICE (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE (test)
        try:
            mice_test_df = run_mice(x_test_missing)
            mice_test_inst_metrics = instance_metrics(x_test, mice_test_df, test_missing)
            mice_test_feat_metrics = feature_metrics(x_test, mice_test_df, test_missing)
            mice_test_joint_metrics = joint_metrics(x_test, mice_test_df)
            mice_test_metrics = create_metrics_dict('mice_test', mice_test_inst_metrics, mice_test_feat_metrics, mice_test_joint_metrics)
            results.append(mice_test_metrics)
        except Exception as e:
            print(f"Error in MICE (test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # RFGAP (Mean)
        try:
            rfgap_mean_train_df, rfgap_mean_test_df = rfgap_impute(x=df_missing, y=y_train, global_initialization=False, internal_check=True, x_test=x_test_missing)
            
            # Training set metrics
            rfgap_mean_train_inst_metrics = instance_metrics(x_train, rfgap_mean_train_df, missing)
            rfgap_mean_train_feat_metrics = feature_metrics(x_train, rfgap_mean_train_df, missing)
            rfgap_mean_train_joint_metrics = joint_metrics(x_train, rfgap_mean_train_df)
            rfgap_mean_train_metrics = create_metrics_dict('rfgap_mean_train', rfgap_mean_train_inst_metrics, rfgap_mean_train_feat_metrics, rfgap_mean_train_joint_metrics)
            results.append(rfgap_mean_train_metrics)
            
            # Test set metrics
            rfgap_mean_test_inst_metrics = instance_metrics(x_test, rfgap_mean_test_df, test_missing)
            rfgap_mean_test_feat_metrics = feature_metrics(x_test, rfgap_mean_test_df, test_missing)
            rfgap_mean_test_joint_metrics = joint_metrics(x_test, rfgap_mean_test_df)
            rfgap_mean_test_metrics = create_metrics_dict('rfgap_mean_test', rfgap_mean_test_inst_metrics, rfgap_mean_test_feat_metrics, rfgap_mean_test_joint_metrics)
            results.append(rfgap_mean_test_metrics)
        except Exception as e:
            print(f"Error in RFGAP (Mean) Test with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # RFGAP (Median)
        try:
            rfgap_median_train_df, rfgap_median_test_df = rfgap_impute(x=df_missing, y=y_train, initialization='median', global_initialization=False, internal_check=True, x_test=x_test_missing)

            # Training set metrics
            rfgap_median_train_inst_metrics = instance_metrics(x_train, rfgap_median_train_df, missing)
            rfgap_median_train_feat_metrics = feature_metrics(x_train, rfgap_median_train_df, missing)
            rfgap_median_train_joint_metrics = joint_metrics(x_train, rfgap_median_train_df)
            rfgap_median_train_metrics = create_metrics_dict('rfgap_median_train', rfgap_median_train_inst_metrics, rfgap_median_train_feat_metrics, rfgap_median_train_joint_metrics)
            results.append(rfgap_median_train_metrics)
            
            # Test set metrics
            rfgap_median_test_inst_metrics = instance_metrics(x_test, rfgap_median_test_df, test_missing)
            rfgap_median_test_feat_metrics = feature_metrics(x_test, rfgap_median_test_df, test_missing)
            rfgap_median_test_joint_metrics = joint_metrics(x_test, rfgap_median_test_df)
            rfgap_median_test_metrics = create_metrics_dict('rfgap_median_test', rfgap_median_test_inst_metrics, rfgap_median_test_feat_metrics, rfgap_median_test_joint_metrics)
            results.append(rfgap_median_test_metrics)
        except Exception as e:
            print(f"Error in RFGAP (Median) Test with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # RFGAP (KNN)
        try:
            rfgap_knn_train_df, rfgap_knn_test_df = rfgap_impute(x=df_missing, y=y_train, initialization='knn', global_initialization=False, internal_check=True, x_test=x_test_missing)

            # Training set metrics
            rfgap_knn_train_inst_metrics = instance_metrics(x_train, rfgap_knn_train_df, missing)
            rfgap_knn_train_feat_metrics = feature_metrics(x_train, rfgap_knn_train_df, missing)
            rfgap_knn_train_joint_metrics = joint_metrics(x_train, rfgap_knn_train_df)
            rfgap_knn_train_metrics = create_metrics_dict('rfgap_knn_train', rfgap_knn_train_inst_metrics, rfgap_knn_train_feat_metrics, rfgap_knn_train_joint_metrics)
            results.append(rfgap_knn_train_metrics)
            
            # Test set metrics
            rfgap_knn_test_inst_metrics = instance_metrics(x_test, rfgap_knn_test_df, test_missing)
            rfgap_knn_test_feat_metrics = feature_metrics(x_test, rfgap_knn_test_df, test_missing)
            rfgap_knn_test_joint_metrics = joint_metrics(x_test, rfgap_knn_test_df)
            rfgap_knn_test_metrics = create_metrics_dict('rfgap_knn_test', rfgap_knn_test_inst_metrics, rfgap_knn_test_feat_metrics, rfgap_knn_test_joint_metrics)
            results.append(rfgap_knn_test_metrics)
        except Exception as e:
            print(f"Error in RFGAP (KNN) Test with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")
        
        # K-Means
        try:
            k_means_df = kmeans_impute(df_missing, k=3, random_state=seed)  
            k_means_inst_metrics = instance_metrics(x_train, k_means_df, missing)
            k_means_feat_metrics = feature_metrics(x_train, k_means_df, missing)
            k_means_joint_metrics = joint_metrics(x_train, k_means_df)
            k_means_metrics = create_metrics_dict('k_means', k_means_inst_metrics, k_means_feat_metrics, k_means_joint_metrics)
            results.append(k_means_metrics)
        except Exception as e:
            print(f"Error in K-Means with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # K-Means (Test)
        try:
            k_means_test_df = kmeans_impute(x_test_missing, k=3, random_state=seed)  
            k_means_test_inst_metrics = instance_metrics(x_test, k_means_test_df, test_missing)
            k_means_test_feat_metrics = feature_metrics(x_test, k_means_test_df, test_missing)
            k_means_test_joint_metrics = joint_metrics(x_test, k_means_test_df)
            k_means_test_metrics = create_metrics_dict('k_means_test', k_means_test_inst_metrics, k_means_test_feat_metrics, k_means_test_joint_metrics)
            results.append(k_means_test_metrics)
        except Exception as e:
            print(f"Error in K-Means (Test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # EM
        # try:
        #     em_df = impute_em(df_missing)
        #     em_inst_metrics = instance_metrics(x_train, em_df, missing)
        #     em_feat_metrics = feature_metrics(x_train, em_df, missing)
        #     em_joint_metrics = joint_metrics(x_train, em_df)
        #     em_metrics = create_metrics_dict('em', em_inst_metrics, em_feat_metrics, em_joint_metrics)
        #     results.append(em_metrics)
        # except Exception as e:
        #     print(f"Error in EM with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # EM (Test)
        # try:
        #     em_test_df = impute_em(x_test_missing)
        #     em_test_inst_metrics = instance_metrics(x_test, em_test_df, test_missing)
        #     em_test_feat_metrics = feature_metrics(x_test, em_test_df, test_missing)
        #     em_test_joint_metrics = joint_metrics(x_test, em_test_df)
        #     em_test_metrics = create_metrics_dict('em_test', em_test_inst_metrics, em_test_feat_metrics, em_test_joint_metrics)
        #     results.append(em_test_metrics)
        # except Exception as e:
        #     print(f"Error in EM (Test) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")


    except Exception as e:
        print(f"Error with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

    return results


if __name__ == '__main__':
    # datasets = ['heart_disease', 'hepatitis', 'hill_valley', 'ionosphere', 'parkinsons', 'segmentation', 'iris', 'glass', 'wine', 'diabetes', 'seeds', 'treeData', 'waveform', 'titanic', 'crx', 'heart_failure']
    datasets = ['AirfoilSelfNoise', 'Automobile', 'AutoMPG', 'CommunityCrime', 'ConcreteCompressiveStrength', 'EnergyEfficiency', 'Hydrodynamics', 'IstanbulStock', 'OpticalNetwork', 'Parkinsons', 'SML2010']  
    random_seeds = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606] 
    percents_removed = [0.1, 0.3, 0.5, 0.7] 

    # Create a list of tuples containing all possible combinations of parameters
    params = [(pct, seed, name) for name in datasets for seed in random_seeds for pct in percents_removed]

    # Initialize a dictionary to store all metrics
    all_metrics_list = []

    # Run the loop function in parallel
    results = Parallel(n_jobs=-1)(delayed(loop)(pct, seed, name) for pct, seed, name in params)

   # Compile the results into a single list
    for result in results:
        all_metrics_list.extend(result)

    # Optionally, save the all_metrics_dict to a file
    with open('all_metrics_list.json', 'w') as f:
        json.dump(all_metrics_list, f)
    #----------------------------------------------------------------------------------#