import numpy as np
import pandas as pd
import sklearn
import sys
sys.modules['sklearn.neighbors.base'] = sklearn.neighbors._base
from missingpy import MissForest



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


def missforest_unsupervised(x, y = None, x_test = None, random_state = None):

    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return run_missforest(x), run_missforest(x_test)

    else:
        return run_missforest(x)


def missforest_class_cond(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return run_missforest(x, y), run_missforest(x_test)

    else:
        return run_missforest(x, y)


def missforest_y_feat(x, y = None, x_test = None, random_state = None):

    if random_state is not None:
        np.random.seed(random_state)

    x = pd.concat([x, y], axis = 1)

    if x_test is not None:
        return run_missforest(x).drop(columns = y.name), run_missforest(x_test)
    else:
        return run_missforest(x)
