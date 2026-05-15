import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from ._target import append_target_feature



def run_knn(x, y = None, k = 5):

    continuous_features = x.select_dtypes(include='float').columns
    other_features = x.select_dtypes(exclude='float').columns

    imputer = KNNImputer(n_neighbors = k)

    if y is None or y.dtype == 'float':
        df_imputed = imputer.fit_transform(x)
        df_imputed = pd.DataFrame(df_imputed, index=x.index, columns=x.columns)
    else:
        # Apply imputation separately for each group in y
        groups = x.groupby(y)
        imputed_list = []

        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            df_imputed_group = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(df_imputed_group)

        # Concatenate all imputed groups and preserve the original index
        df_imputed = pd.concat(imputed_list).reindex(x.index)

    # For categorical variables
    df_imputed[other_features] = df_imputed[other_features].round().astype(int)

    return df_imputed



def knn_unsupervised(x, y = None, x_test = None, random_state = None, k = 5):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return run_knn(x = x, k = k), run_knn(x = x_test, k = k)

    else:
        return run_knn(x = x, k = k)


def knn_class_cond(x, y = None, x_test = None, random_state = None, k = 5):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return run_knn(x = x, y = y, k = k), run_knn(x = x_test, k = k)

    else:
        return run_knn(x = x, y = y, k = k)


def knn_y_feat(x, y = None, x_test = None, random_state = None, k = 5):
    if random_state is not None:
        np.random.seed(random_state)

    x, target_name = append_target_feature(x, y)

    if x_test is not None:
        return run_knn(x = x, k = k).drop(columns = target_name), run_knn(x = x_test, k = k)

    else:
        return run_knn(x = x, k = k).drop(columns = target_name)
