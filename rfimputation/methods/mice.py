import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

from ._target import append_target_feature


def run_mice(x, y=None):

    continuous_features = x.select_dtypes(include='float').columns
    other_features = x.select_dtypes(exclude='float').columns

    imputer = IterativeImputer(missing_values=np.nan, max_iter=10, verbose=0, imputation_order='roman')
    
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


def mice_unsupervised(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)
    if x_test is not None:
        return run_mice(x), run_mice(x_test)
    else:
        return run_mice(x = x, y = None)


def mice_class_cond(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)
    if x_test is not None:
        return run_mice(x, y), run_mice(x_test)
    else: 
        return run_mice(x, y)


def mice_y_feat(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    x, target_name = append_target_feature(x, y)

    if x_test is not None:
        return run_mice(x).drop(columns = target_name), run_mice(x_test)
    else:
        return run_mice(x).drop(columns = target_name)
        
