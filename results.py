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
random_seeds = [42, 123, 456, 789, 101, 202, 303, 404, 505, 606]
percents_removed = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75]

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><><> Run Methods <><><><><><><><><><><><><><><><><#
#----------------------------------------------------------------------------------#

metric_df = pd.DataFrame(columns=['dataset', 'random_state', 'method', 'parameters', 'R2', 'F1', 'RMSE', 'divergence', 'initialization'])

# for name in datasets:
for pct in percents_removed:
    for seed in random_seeds:
        print(f"Running with random seed {seed} and {pct*100}% missing data")

        # dataset = pd.read_csv(f'datasets/{name}.csv')
        dataset = pd.read_csv('datasets/iris.csv')

        df_missing, x_train, x_test, y_train, y_test = get_missing_df(dataset)

        global_median_df = run_global_median(df_missing)

        class_median_df = run_class_median(df_missing, y_train)

        missforest_df = run_missforest(df_missing)
        
        knn_df = run_knn(df_missing, k=5)

        mice_df = run_mice(df_missing)

        rfgap_df = rfgap_impute(x=df_missing, y=y_train, global_initialization=False, internal_check=True)

        # Optionally, save the results to files
        global_median_df.to_csv(f'global_median_df_seed{seed}_pct{int(pct*100)}.csv', index=False)
        class_median_df.to_csv(f'class_median_df_seed{seed}_pct{int(pct*100)}.csv', index=False)
        missforest_df.to_csv(f'missforest_df_seed{seed}_pct{int(pct*100)}.csv', index=False)
        knn_df.to_csv(f'knn_df_seed{seed}_pct{int(pct*100)}.csv', index=False)
        mice_df.to_csv(f'mice_df_seed{seed}_pct{int(pct*100)}.csv', index=False)
        rfgap_df.to_csv(f'rfgap_df_seed{seed}_pct{int(pct*100)}.csv', index=False)


#----------------------------------------------------------------------------------#

# Where do we want to go from here? 

# We talked about a dataframe that has things like random_state, method, parameters, R2, F1, RMSE, divergence measures, initialization method

# For each dataset, we have 10 random seeds and 6 percentages removed, so 60 dataframes per method. Right now, there are 6 methods, so 360 dataframes. We talked about 
# adding global and class based initialization for all methods, so that would be put us up to 600 dataframes per dataset. Then, if we run 10-15 datasets, we're looking 
# at 6000-9000 dataframes. We could then loop through all of them, calculate the metrics, and each run would become a row in the metric dataframe. Or we could do it
# as we go, and append to the metric dataframe.

# Is there a better way to do this?