import numpy as np

def stat_impute(df, y = None, statistic = 'mean'):

    """
    Perform mean imputation on continuous variables and mode imputation on categorical variables.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame containing missing values to be imputed.
    y : pd.Series or None, optional
        A categorical feature to group the data by before imputation. If None, 
        imputation is performed on the entire DataFrame. Default is None.

    Returns
    -------
    pd.DataFrame
        The DataFrame with missing values imputed. Continuous variables are 
        filled with the mean of the respective column, while categorical variables 
        are filled with the mode.
    """

    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns
    df_imp = df.copy()

    if y is None or y.dtype == 'float': # Maybe a better check for continuous variables?

        if len(continuous_features) > 0:
            if statistic == 'mean':
                df_imp[continuous_features] = df_imp[continuous_features].transform(lambda x: x.fillna(x.mean()))

            elif statistic == 'median':
                df_imp[continuous_features] = df_imp[continuous_features].transform(lambda x: x.fillna(x.median()))

            # Added fix to ignore pandas.core.arrays.floating.FloatingArray
            df_imp[continuous_features] = df_imp[continuous_features].astype('float64')
            
        if len(other_features) > 0:
            df_imp[other_features] = df_imp[other_features].transform(lambda x: x.fillna(x.mode()[0]))

    else:
        if len(continuous_features) > 0:
            if statistic == 'mean':
                df_imp[continuous_features] = df_imp.groupby(y)[continuous_features].transform(lambda x: x.fillna(x.mean()))
            elif statistic == 'median':
                df_imp[continuous_features] = df_imp.groupby(y)[continuous_features].transform(lambda x: x.fillna(x.median()))

            # Added fix to ignore pandas.core.arrays.floating.FloatingArray
            df_imp[continuous_features] = df_imp[continuous_features].astype('float64')
            
        if len(other_features) > 0:
            df_imp[other_features] = df_imp.groupby(y)[other_features].transform(lambda x: x.fillna(x.mode()[0]))

    return df_imp


def mean_impute(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return stat_impute(x, y, statistic = 'mean'), stat_impute(x_test, statistic = 'mean')
    else:
        return stat_impute(x, y, statistic = 'mean')


def mean_impute_global(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return stat_impute(x, statistic = 'mean'), stat_impute(x_test, statistic = 'mean')
    else:
        return stat_impute(x, statistic = 'mean')
    

def median_impute(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return stat_impute(x, y, statistic = 'median'), stat_impute(x_test, statistic = 'median')
    else:
        return stat_impute(x, y, statistic = 'median')


def median_impute_global(x, y = None, x_test = None, random_state = None):
    if random_state is not None:
        np.random.seed(random_state)

    if x_test is not None:
        return stat_impute(x, statistic = 'median'), stat_impute(x_test, statistic = 'median')
    else:
        return stat_impute(x, statistic = 'median')