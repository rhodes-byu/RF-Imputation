import numpy as np
import pandas as pd
from ..core.rfgap import RFGAP
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from rfimputation.utils.metrics import missing_metrics, instance_metrics, feature_metrics, joint_metrics
from ..core.rfgapimpute import knn_impute, rfgap_impute
from .statimp import mean_impute
from ..utils.missing import get_missing_df

import sklearn.neighbors._base 
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest 

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><> Imputation Methods <><><><><><><><><><><><><><><><>#
#----------------------------------------------------------------------------------#

# Median

def run_median(df_missing, y=None):

    continuous_features = df_missing.select_dtypes(include='float').columns
    other_features = df_missing.select_dtypes(exclude='float').columns

    imputer = SimpleImputer(strategy='median')

    if y is None:
        df_imputed = imputer.fit_transform(df_missing)
        df_imputed = pd.DataFrame(df_imputed, index=df_missing.index, columns=df_missing.columns)
    else:
        groups = df_missing.groupby(y)
        imputed_list = []

        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            df_imputed_group = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(df_imputed_group)

        # Concatenate all imputed groups and preserve the original index
        df_imputed = pd.concat(imputed_list).reindex(df_missing.index)

    # For categorical variables
    df_imputed[other_features] = df_imputed[other_features].round().astype(int)

    return df_imputed

# MissForest

def run_missforest(df_missing, y=None):
    continuous_features = df_missing.select_dtypes(include='float').columns
    other_features = df_missing.select_dtypes(exclude='float').columns

    imputer = MissForest(criterion='squared_error', max_features=1.0)

    if y is None or y.dtype == 'float':
        df_imputed = imputer.fit_transform(df_missing)
        df_imputed = pd.DataFrame(df_imputed, index=df_missing.index, columns=df_missing.columns)
    else:
        # Apply imputation separately for each group in y
        groups = df_missing.groupby(y)
        imputed_list = []

        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            df_imputed_group = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(df_imputed_group)

        # Concatenate all imputed groups and preserve the original index
        df_imputed = pd.concat(imputed_list).reindex(df_missing.index)

    # For categorical variables
    df_imputed[other_features] = df_imputed[other_features].round().astype(int)

    return df_imputed

# KNN

def run_knn(df_missing, y=None, k = 5):

    continuous_features = df_missing.select_dtypes(include='float').columns
    other_features = df_missing.select_dtypes(exclude='float').columns

    imputer = KNNImputer(n_neighbors=k)

    if y is None or y.dtype == 'float':
        df_imputed = imputer.fit_transform(df_missing)
        df_imputed = pd.DataFrame(df_imputed, index=df_missing.index, columns=df_missing.columns)
    else:
        # Apply imputation separately for each group in y
        groups = df_missing.groupby(y)
        imputed_list = []

        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            df_imputed_group = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(df_imputed_group)

        # Concatenate all imputed groups and preserve the original index
        df_imputed = pd.concat(imputed_list).reindex(df_missing.index)

    # For categorical variables
    df_imputed[other_features] = df_imputed[other_features].round().astype(int)

    return df_imputed

# MICE

def run_mice(df_missing, y=None):

    continuous_features = df_missing.select_dtypes(include='float').columns
    other_features = df_missing.select_dtypes(exclude='float').columns

    imputer = IterativeImputer(missing_values=np.nan, max_iter=10, verbose=0, imputation_order='roman')
    
    if y is None or y.dtype == 'float':
        df_imputed = imputer.fit_transform(df_missing)
        df_imputed = pd.DataFrame(df_imputed, index=df_missing.index, columns=df_missing.columns)
    else:
        # Apply imputation separately for each group in y
        groups = df_missing.groupby(y)
        imputed_list = []

        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            df_imputed_group = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(df_imputed_group)

        # Concatenate all imputed groups and preserve the original index
        df_imputed = pd.concat(imputed_list).reindex(df_missing.index)

    # For categorical variables
    df_imputed[other_features] = df_imputed[other_features].round().astype(int)

    return df_imputed