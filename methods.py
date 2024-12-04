import numpy as np
import pandas as pd
from rfgap import RFGAP
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from missingmetrics import missing_metrics, instance_metrics, feature_metrics, joint_metrics
from rfgapimpute import mean_impute, knn_impute, rfgap_impute
from preprocessing import get_missing_df

import sklearn.neighbors._base 
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest 

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><> Imputation Methods <><><><><><><><><><><><><><><><>#
#----------------------------------------------------------------------------------#

# Global Median

def median_impute_global(x):
    x_imp = x.copy(deep=True)
    x_imp = x_imp.fillna(x.median())
    return x_imp

def run_global_median(df_missing):

    df_imputed = df_missing.apply(lambda col: median_impute_global(col) if col.name in df_missing.columns else col)
    
    return df_imputed

# Class Median

def median_impute_class(x, y):
    x_imp = x.copy(deep=True)
    x_imp = x_imp.fillna(x.groupby(y).transform('median'))
    return x_imp

def run_class_median(df_missing, y_train):

    df_imputed = df_missing.apply(lambda col: median_impute_class(col, y_train) if col.name in df_missing.columns else col)
    
    return df_imputed

# MissForest

def run_missforest(df_missing):

    imputer = MissForest(criterion='squared_error', max_features=1.0)

    df_imputed = imputer.fit_transform(df_missing)

    df_imputed = pd.DataFrame(df_imputed, columns=df_missing.columns, index=df_missing.index)

    return df_imputed

# KNN

def run_knn(df_missing, k):

    imputer = KNNImputer(n_neighbors=k)
    AfterImpute = imputer.fit_transform(df_missing)
    df_imputed = pd.DataFrame(AfterImpute, columns=df_missing.columns, index=df_missing.index)

    return df_imputed

# MICE

def run_mice(df_missing):

    imp = IterativeImputer(missing_values=np.nan, max_iter=10, verbose=0, imputation_order='roman')
    
    df_imputed = pd.DataFrame(imp.fit_transform(df_missing), columns=df_missing.columns, index=df_missing.index)

    return df_imputed