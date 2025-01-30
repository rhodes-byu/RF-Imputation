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
from emimpute import em_impute
from preprocessing import missing_prep_transform, train_test, remove_mcar, get_missing_df, get_missing_df_test_set
from methods import run_median, run_missforest, run_mice#, run_knn

import sklearn.neighbors._base 
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest 
from joblib import Parallel, delayed
from multiprocessing import Manager
import json



REGRESSION = True

def loop(pct, seed, name):
    try:

        if REGRESSION:
            dataset = pd.read_csv(f'datasets/regression/{name}.csv')
        else:
            dataset = pd.read_csv(f'datasets/classification/{name}.csv')


        df_missing, df_missing_test, x_train, x_test, y_train, y_test = get_missing_df_test_set(dataset, pct, seed)

        missing = df_missing_test.isnull()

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
                'Wasserstein Distance': feat_metrics['global_scores']['numeric']['Average Wasserstein Distance'],
                'KL Divergence': feat_metrics['global_scores']['numeric']['Average KL Divergence']}
                
            return metrics_dict

        results = []

        # # Global Median
        try:
            median_df = run_median(df_missing_test)
            median_df = median_df + np.random.normal(0, 0.01, median_df.shape) # To prevent singularity errors
            median_inst_metrics = instance_metrics(x_test, median_df, missing)
            median_feat_metrics = feature_metrics(x_test, median_df, missing)
            median_joint_metrics = joint_metrics(x_test, median_df)
            median_metrics = create_metrics_dict('global_median', median_inst_metrics, median_feat_metrics, median_joint_metrics)
            results.append(median_metrics)
        except Exception as e:
            print(f"Error in Median with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # Class Median
        # try:
        #     median_class_df = run_median(df_missing, y_train)
        #     median_class_inst_metrics = instance_metrics(x_train, median_class_df, missing)
        #     median_class_feat_metrics = feature_metrics(x_train, median_class_df, missing)
        #     median_class_joint_metrics = joint_metrics(x_train, median_class_df)
        #     median_class_metrics = create_metrics_dict('class_median', median_class_inst_metrics, median_class_feat_metrics, median_class_joint_metrics)
        #     results.append(median_class_metrics)
        # except Exception as e:
        #     print(f"Error in Class Median with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest
        try:
            missforest_df = run_missforest(df_missing_test)
            missforest_inst_metrics = instance_metrics(x_test, missforest_df, missing)
            missforest_feat_metrics = feature_metrics(x_test, missforest_df, missing)
            missforest_joint_metrics = joint_metrics(x_test, missforest_df)
            missforest_metrics = create_metrics_dict('missforest', missforest_inst_metrics, missforest_feat_metrics, missforest_joint_metrics)
            results.append(missforest_metrics)
        except Exception as e:
            print(f"Error in MissForest with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MissForest (Class)
        # try:
        #     missforest_class_df = run_missforest(df_missing, y_train)
        #     missforest_class_inst_metrics = instance_metrics(x_train, missforest_class_df, missing)
        #     missforest_class_feat_metrics = feature_metrics(x_train, missforest_class_df, missing)
        #     missforest_class_joint_metrics = joint_metrics(x_train, missforest_class_df)
        #     missforest_class_metrics = create_metrics_dict('missforest_class', missforest_class_inst_metrics, missforest_class_feat_metrics, missforest_class_joint_metrics)
        #     results.append(missforest_class_metrics)
        # except Exception as e:
        #     print(f"Error in MissForest (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # MissForest (y_train as feature)
        # try:
        #     df_with_y = pd.concat([df_missing, y_train], axis=1)
        #     missforest_y_as_feature_df = run_missforest(df_with_y)
        #     missforest_y_as_feature_df = missforest_y_as_feature_df.drop(columns=y_train.name)
        #     missforest_y_as_feature_inst_metrics = instance_metrics(x_train, missforest_y_as_feature_df, missing)
        #     missforest_y_as_feature_feat_metrics = feature_metrics(x_train, missforest_y_as_feature_df, missing)
        #     missforest_y_as_feature_joint_metrics = joint_metrics(x_train, missforest_y_as_feature_df)
        #     missforest_y_as_feature_metrics = create_metrics_dict('missforest_y_as_feature', missforest_y_as_feature_inst_metrics, missforest_y_as_feature_feat_metrics, missforest_y_as_feature_joint_metrics)
        #     results.append(missforest_y_as_feature_metrics)
        # except Exception as e:
        #     print(f"Error in MissForest (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN
        try:
            # knn_df = run_knn(df_missing, k=5)
            knn_df = knn_impute(df_missing_test, k=5)
            knn_inst_metrics = instance_metrics(x_test, knn_df, missing)
            knn_feat_metrics = feature_metrics(x_test, knn_df, missing)
            knn_joint_metrics = joint_metrics(x_test, knn_df)
            knn_metrics = create_metrics_dict('knn', knn_inst_metrics, knn_feat_metrics, knn_joint_metrics)
            results.append(knn_metrics)
        except Exception as e:
            print(f"Error in KNN with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # KNN (Class)
        # try:
        #     # knn_class_df = run_knn(df_missing, y_train, k=5)
        #     knn_class_df = knn_impute(df_missing, y_train, k=5)
        #     knn_class_inst_metrics = instance_metrics(x_train, knn_class_df, missing)
        #     knn_class_feat_metrics = feature_metrics(x_train, knn_class_df, missing)
        #     knn_class_joint_metrics = joint_metrics(x_train, knn_class_df)
        #     knn_class_metrics = create_metrics_dict('knn_class', knn_class_inst_metrics, knn_class_feat_metrics, knn_class_joint_metrics)
        #     results.append(knn_class_metrics)
        # except Exception as e:
        #     print(f"Error in KNN (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # KNN (y_train as feature)
        # try:
        #     df_with_y = pd.concat([df_missing, y_train], axis=1)
        #     knn_y_as_feature_df = knn_impute(df_with_y, k=5)
        #     knn_y_as_feature_df = knn_y_as_feature_df.drop(columns=y_train.name)
        #     knn_y_as_feature_inst_metrics = instance_metrics(x_train, knn_y_as_feature_df, missing)
        #     knn_y_as_feature_feat_metrics = feature_metrics(x_train, knn_y_as_feature_df, missing)
        #     knn_y_as_feature_joint_metrics = joint_metrics(x_train, knn_y_as_feature_df)
        #     knn_y_as_feature_metrics = create_metrics_dict('knn_y_as_feature', knn_y_as_feature_inst_metrics, knn_y_as_feature_feat_metrics, knn_y_as_feature_joint_metrics)
        #     results.append(knn_y_as_feature_metrics)
        # except Exception as e:
        #     print(f"Error in KNN (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE
        try:
            mice_df = run_mice(df_missing_test)
            mice_inst_metrics = instance_metrics(x_test, mice_df, missing)
            mice_feat_metrics = feature_metrics(x_test, mice_df, missing)
            mice_joint_metrics = joint_metrics(x_test, mice_df)
            mice_metrics = create_metrics_dict('mice', mice_inst_metrics, mice_feat_metrics, mice_joint_metrics)
            results.append(mice_metrics)
        except Exception as e:
            print(f"Error in MICE with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # MICE (Class)
        # try:
        #     mice_class_df = run_mice(df_missing, y_train)
        #     mice_class_inst_metrics = instance_metrics(x_train, mice_class_df, missing)
        #     mice_class_feat_metrics = feature_metrics(x_train, mice_class_df, missing)
        #     mice_class_joint_metrics = joint_metrics(x_train, mice_class_df)
        #     mice_class_metrics = create_metrics_dict('mice_class', mice_class_inst_metrics, mice_class_feat_metrics, mice_class_joint_metrics)
        #     results.append(mice_class_metrics)
        # except Exception as e:
        #     print(f"Error in MICE (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # MICE (y_train as feature)
        # try:
        #     df_with_y = pd.concat([df_missing, y_train], axis=1)
        #     mice_y_as_feature_df = run_mice(df_with_y)
        #     mice_y_as_feature_df = mice_y_as_feature_df.drop(columns=y_train.name)
        #     mice_y_as_feature_inst_metrics = instance_metrics(x_train, mice_y_as_feature_df, missing)
        #     mice_y_as_feature_feat_metrics = feature_metrics(x_train, mice_y_as_feature_df, missing)
        #     mice_y_as_feature_joint_metrics = joint_metrics(x_train, mice_y_as_feature_df)
        #     mice_y_as_feature_metrics = create_metrics_dict('mice_y_as_feature', mice_y_as_feature_inst_metrics, mice_y_as_feature_feat_metrics, mice_y_as_feature_joint_metrics)
        #     results.append(mice_y_as_feature_metrics)
        # except Exception as e:
        #     print(f"Error in MICE (y_train as feature) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # RFGAP (Mean)
        try:
            _, rfgap_mean_df = rfgap_impute(x=df_missing, x_test = df_missing_test, y=y_train, global_initialization=False, internal_check=True)
            rfgap_mean_inst_metrics = instance_metrics(x_test, rfgap_mean_df, missing)
            rfgap_mean_feat_metrics = feature_metrics(x_test, rfgap_mean_df, missing)
            rfgap_mean_joint_metrics = joint_metrics(x_test, rfgap_mean_df)
            rfgap_mean_metrics = create_metrics_dict('rfgap_mean', rfgap_mean_inst_metrics, rfgap_mean_feat_metrics, rfgap_mean_joint_metrics)
            results.append(rfgap_mean_metrics)
        except Exception as e:
            print(f"Error in RFGAP (Mean) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # RFGAP (Median)
        try:
            _, rfgap_median_df = rfgap_impute(x=df_missing, x_test = df_missing_test, y=y_train, initialization='median', global_initialization=False, internal_check=True)
            rfgap_median_inst_metrics = instance_metrics(x_test, rfgap_median_df, missing)
            rfgap_median_feat_metrics = feature_metrics(x_test, rfgap_median_df, missing)
            rfgap_median_joint_metrics = joint_metrics(x_test, rfgap_median_df)
            rfgap_median_metrics = create_metrics_dict('rfgap_median', rfgap_median_inst_metrics, rfgap_median_feat_metrics, rfgap_median_joint_metrics)
            results.append(rfgap_median_metrics)
        except Exception as e:
            print(f"Error in RFGAP (Median) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

       # RFGAP (KNN)
        try:
            _, rfgap_knn_df = rfgap_impute(x=df_missing, y=y_train, x_test = df_missing_test, initialization='knn', global_initialization=False, internal_check=True)
            rfgap_knn_inst_metrics = instance_metrics(x_test, rfgap_knn_df, missing)
            rfgap_knn_feat_metrics = feature_metrics(x_test, rfgap_knn_df, missing)
            rfgap_knn_joint_metrics = joint_metrics(x_test, rfgap_knn_df)
            rfgap_knn_metrics = create_metrics_dict('rfgap_knn', rfgap_knn_inst_metrics, rfgap_knn_feat_metrics, rfgap_knn_joint_metrics)
            results.append(rfgap_knn_metrics)
        except Exception as e:
            print(f"Error in RFGAP (KNN) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")
    
        # # K-Means
        try:
            k_means_df = kmeans_impute(df_missing_test, k=3, random_state=seed)  
            k_means_inst_metrics = instance_metrics(x_test, k_means_df, missing)
            k_means_feat_metrics = feature_metrics(x_test, k_means_df, missing)
            k_means_joint_metrics = joint_metrics(x_test, k_means_df)
            k_means_metrics = create_metrics_dict('k_means', k_means_inst_metrics, k_means_feat_metrics, k_means_joint_metrics)
            results.append(k_means_metrics)
        except Exception as e:
            print(f"Error in K-Means with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")

        # # K-Means (Class)
        # try:
        #     k_means_class_df = kmeans_impute(df_missing, y = y_train, random_state=seed)  
        #     k_means_class_inst_metrics = instance_metrics(x_train, k_means_class_df, missing)
        #     k_means_class_feat_metrics = feature_metrics(x_train, k_means_class_df, missing)
        #     k_means_class_joint_metrics = joint_metrics(x_train, k_means_class_df)
        #     k_means_class_metrics = create_metrics_dict('k_means_class', k_means_class_inst_metrics, k_means_class_feat_metrics, k_means_class_joint_metrics)
        #     results.append(k_means_class_metrics)
        # except Exception as e:
        #     print(f"Error in K-Means (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")
        

        # # # K-Means (y_as_feature)
        # try:
        #     df_with_y = pd.concat([df_missing, y_train], axis=1)
        #     k_means_y_as_feature_df = kmeans_impute(df_with_y, k = 3, random_state=seed)  
        #     k_means_y_as_feature_df = k_means_y_as_feature_df.drop(columns=y_train.name)
        #     k_means_y_as_feature_inst_metrics = instance_metrics(x_train, k_means_y_as_feature_df, missing)
        #     k_means_y_as_feature_feat_metrics = feature_metrics(x_train, k_means_y_as_feature_df, missing)
        #     k_means_y_as_feature_joint_metrics = joint_metrics(x_train, k_means_y_as_feature_df)
        #     k_means_y_as_feature_metrics = create_metrics_dict('k_means_y_as_feature', k_means_y_as_feature_inst_metrics, k_means_y_as_feature_feat_metrics, k_means_y_as_feature_joint_metrics)
        #     results.append(k_means_y_as_feature_metrics)
        # except Exception as e:
        #     print(f"Error in K-Means (Class) with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")
        


        # # EM
        # try:
        #     em_df = em_impute(df_missing)
        #     em_inst_metrics = instance_metrics(x_train, em_df, missing)
        #     em_feat_metrics = feature_metrics(x_train, em_df, missing)
        #     em_joint_metrics = joint_metrics(x_train, em_df)
        #     em_metrics = create_metrics_dict('em', em_inst_metrics, em_feat_metrics, em_joint_metrics)
        #     results.append(em_metrics)
        # except Exception as e:
        #     print(f"Error in EM with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")


        results_df = pd.DataFrame(results)

        if REGRESSION:
            results_df.to_csv(f"results_test_regression/{name}_{seed}_{pct}_test.csv")
        else:
            results_df.to_csv(f"results_test/{name}_{seed}_{pct}_test.csv")
        return results
    

    except Exception as e:
        print(f"Error with random seed {seed} and {pct*100}% missing data for dataset {name}: {e}")
        return []

if __name__ == '__main__':
    # datasets = ['titanic', 'audiology', 'car', 'chess', 'crx', 'heart_failure', 'ecoli_5', 'balance_scale', 'iris',  'glass', 'wine', 'diabetes', 'seeds', 'treeData', 'waveform']
    # datasets = ['iris',  'glass', 'wine', 'diabetes', 'seeds', 'treeData', 'waveform']
    # datasets = ['iris', 'zoo', 'hepatitis', 'lymphography', 'balance_scale', 'flare1', 
    #         'seeds', 'heart_failure', 'glass', 'heart_disease', 'wine', 'ecoli_5', 'breast_cancer',
    #         'titanic', 'diabetes', 'crx', 'tic-tac-toe', 'segmentation', 'audiology',
    #         'parkinsons', 'car', 'ionosphere', 'chess', 'hill_valley',
    #         'waveform']
    
    datasets = ['AirfoilSelfNoise', 'Automobile', 'AutoMPG', 'CommunityCrime', 'ComputerHardware',
                 'ConcreteCompressiveStrength', 'ConcreteSlumpTest', 'EnergyEfficiency', 'FacebookMetrics',
                 'Hydrodynamics', 'IstanbulStock', 'OpticalNetwork', 'Parkinsons', 'SML2010'
    ]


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
    with open('combined_metrics_list_test.json', 'w') as f:
        json.dump(all_metrics_list, f)
    #----------------------------------------------------------------------------------#