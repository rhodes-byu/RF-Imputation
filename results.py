import numpy as np
import pandas as pd
from rfgap import RFGAP
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from missingmetrics import missing_metrics, instance_metrics, feature_metrics, joint_metrics
from rfgapimpute import mean_impute, knn_impute, rfgap_impute
from preprocessing import missing_prep_transform, train_test, remove_mcar, get_missing_df
from methods import median_impute_global, median_impute_class, run_global_median, run_class_median, run_missforest, run_knn, run_mice

import sklearn.neighbors._base 
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest 
from joblib import Parallel, delayed


#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> Load Dataset <><><><><><><><><><><><><><><><><>#
#----------------------------------------------------------------------------------#

# dataset = pd.read_csv('datasets/iris.csv')

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><> Missing Dataframe <><><><><><><><><><><><><><><><#
#----------------------------------------------------------------------------------#

# df_missing, x_train, x_test, y_train, y_test = get_missing_df(dataset)

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><> Define Parameters <><><><><><><><><><><><><><><><#
#----------------------------------------------------------------------------------#

datasets = []
dataset_metrics = []
random_seeds = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606]
percents_removed = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75]

# Create a list of (pct, seed) tuples
params = [(pct, seed) for seed in random_seeds for pct in percents_removed]

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><><> Run Methods <><><><><><><><><><><><><><><><><#
#----------------------------------------------------------------------------------#

for name in datasets:

    # Save a metric dataframe for each dataset
    metric_df{name} = pd.DataFrame(columns=['dataset', 'random_state', 'pct removed', 'method', 'initialization', 'supervision', 'parameters', 'R2', 'F1', 'RMSE', 'divergence'])

    def loop(pct, seed):
        print(f"Running with random seed {seed} and {pct*100}% missing data")

        # dataset = pd.read_csv(f'datasets/{name}.csv')
        dataset = pd.read_csv('datasets/iris.csv')

        df_missing, x_train, x_test, y_train, y_test = get_missing_df(dataset)

        missing = df_missing.isnull()

        global_median_df = run_global_median(df_missing)
        global_median_inst_metrics = instance_metrics(x_train, global_median_df, missing)
        global_median_feat_metrics = feature_metrics(x_train, global_median_df, missing)
        global_median_joint_metrics = joint_metrics(x_train, global_median_df)

        class_median_df = run_class_median(df_missing, y_train)
        class_median_inst_metrics = instance_metrics(x_train, class_median_df, missing)
        class_median_feat_metrics = feature_metrics(x_train, class_median_df, missing)
        class_median_joint_metrics = joint_metrics(x_train, class_median_df)

        missforest_df = run_missforest(df_missing)
        missforest_inst_metrics = instance_metrics(x_train, missforest_df, missing)
        missforest_feat_metrics = feature_metrics(x_train, missforest_df, missing)
        missforest_joint_metrics = joint_metrics(x_train, missforest_df)
        
        knn_df = run_knn(df_missing, k=5)
        knn_inst_metrics = instance_metrics(x_train, knn_df, missing)
        knn_feat_metrics = feature_metrics(x_train, knn_df, missing)
        knn_joint_metrics = joint_metrics(x_train, knn_df)

        mice_df = run_mice(df_missing)
        mice_inst_metrics = instance_metrics(x_train, mice_df, missing)
        mice_feat_metrics = feature_metrics(x_train, mice_df, missing)
        mice_joint_metrics = joint_metrics(x_train, mice_df)

        rfgap_df = rfgap_impute(x=df_missing, y=y_train, global_initialization=False, internal_check=True)
        rfgap_inst_metrics = instance_metrics(x_train, rfgap_df, missing)
        rfgap_feat_metrics = feature_metrics(x_train, rfgap_df, missing)
        rfgap_joint_metrics = joint_metrics(x_train, rfgap_df)

        # Append metrics to a dictionary for each method, put those dictionaries in a list
    
# Run the loop function in parallel
Parallel(n_jobs=-1)(delayed(loop)(pct, seed) for pct, seed in params)

#----------------------------------------------------------------------------------#