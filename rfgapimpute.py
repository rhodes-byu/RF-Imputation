from sklearn.impute import KNNImputer
import pandas as pd
import numpy as np
from rfgap import RFGAP
from missingmetrics import missing_metrics


#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> Mean Impute <><><><><><><><><><><><><><><><><>#
#----------------------------------------------------------------------------------#

def mean_impute(df, y = None):

    """
    Perform mean imputation on continuous variables and mode imputation on categorical variables.

    Parameters:
        df (pd.DataFrame): The input DataFrame containing missing values to be imputed.
        y (pd.Series or None, optional): A categorical feature to group the data by before imputation. 
            If None, imputation is performed on the entire DataFrame. Default is None.

    Returns:
        pd.DataFrame: The DataFrame with missing values imputed. 
            Continuous variables are filled with the mean of the respective column, 
            while categorical variables are filled with the mode.

    """
    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns
    df_imp = df.copy()

    if y is None or y.dtype == 'float': # Maybe a better check for continuous variables?

        if len(continuous_features) > 0:
            df_imp[continuous_features] = df_imp[continuous_features].transform(lambda x: x.fillna(x.mean()))

        if len(other_features) > 0:
            df_imp[other_features] = df_imp[other_features].transform(lambda x: x.fillna(x.mode()[0]))

    else:
        if len(continuous_features) > 0:
            df_imp[continuous_features] = df_imp.groupby(y)[continuous_features].transform(lambda x: x.fillna(x.mean()))
            
        if len(other_features) > 0:
            df_imp[other_features] = df_imp.groupby(y)[other_features].transform(lambda x: x.fillna(x.mode()[0]))
       
    return df_imp


#--------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> KNN Impute <><><><><><><><><><><><><><><><><>#
#--------------------------------------------------------------------------------#


def knn_impute(df, y = None, k = 5):

    """
    Perform K-Nearest Neighbors imputation on a DataFrame to fill missing values.

    Parameters:
    df (pd.DataFrame): The input DataFrame containing missing values to be imputed.
    y (pd.Series or None, optional): A categorical feature to group the data by before imputation. If None, imputation is performed on the entire DataFrame. Default is None.
    k (int, optional): The number of nearest neighbors to use for imputation. Default is 5.

    Returns:
    pd.DataFrame: The DataFrame with missing values imputed. The imputed values are filled using KNN, with separate imputation for each group in 'y' if provided.
    """

    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns

    imputer = KNNImputer(n_neighbors = k)

    if y is None or y.dtype == 'float':
        imputed = imputer.fit_transform(df)
        imputed = pd.DataFrame(imputed, index = df.index, columns = df.columns)


    else:
        # Apply imputation separately for each group in y
        groups = df.groupby(y)
        imputed_list = []
        
        for group_name, group_data in groups:
            imputed_group = imputer.fit_transform(group_data)
            imputed_df = pd.DataFrame(imputed_group, index=group_data.index, columns=group_data.columns)
            imputed_list.append(imputed_df)
        
        # Concatenate all imputed groups and preserve the original index
        imputed = pd.concat(imputed_list).sort_index()

    # For categorical variables
    imputed[other_features] = imputed[other_features].round().astype(int)

    # return pd.DataFrame(imputed, columns = df.columns)
    return imputed


#---------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> RF-GAP Iter <><><><><><><><><><><><><><><><><>#
#---------------------------------------------------------------------------------#

# A single iteration of the RF-GAP imputations
def proximity_impute_iteration(x, missing, proximities, return_nonmissing = False):
    """
    Perform a single iteration of imputation using proximity scores,
    filtering by the missing mask and re-normalizing proximities.
    """

    # Separate continuous and categorical features
    continuous_features = x.select_dtypes(include='float').columns
    other_features = x.select_dtypes(exclude='float').columns

    x_imputed = x.copy()

    # Handle continuous variables
    if len(continuous_features) > 0:
        for feature in continuous_features:
            continuous_values = x[feature].values

            # Apply the missing mask to proximities
            nonmissing_proximities = proximities * (~missing[feature]).astype(int).values
            normalized_proximities = normalize_rows(nonmissing_proximities)

            x_imputed[feature] = np.dot(normalized_proximities, continuous_values)

    # Handle categorical variables
    if len(other_features) > 0:
        for feature in other_features:
            other_features_encode = pd.get_dummies(x_imputed[feature])

            # Apply the missing mask to proximities
            nonmissing_proximities = proximities * (~missing[feature]).astype(int).values
            normalized_proximities = normalize_rows(nonmissing_proximities)

            # Impute using normalized proximities
            feature_imputed = np.argmax(np.dot(normalized_proximities, other_features_encode), axis=1)
            x_imputed[feature] = feature_imputed

    if return_nonmissing:
        return x.mask(missing, x_imputed), x.mask(~missing, x_imputed)
        
    # Mask the original missing values with imputed values
    return x.mask(missing, x_imputed)



#-----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> RF-GAP Impute <><><><><><><><><><><><><><><><><>#
#-----------------------------------------------------------------------------------#


def rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization = True, 
                 numeric_metric='rmse', categorical_metric='f1',
                 internal_check = True, return_scores = False, **kwargs):

    missing = get_missing(x)
    rf = RFGAP(y = y, matrix_type='dense', oob_score = True, **kwargs)

    scores = {
        'continuous': [],
        'categorical': [],
        'oob_scores': []
    }


    if initialization == 'mean':
        x_imputed = mean_impute(x) if global_initialization else mean_impute(x, y)


    elif initialization == 'knn':
        x_imputed = knn_impute(x) if global_initialization else knn_impute(x, y)


    imputations = [x_imputed]
    
  
    # Iterative imputation
    for _ in range(n_iters):
        rf.fit(x_imputed, y)
        scores['oob_scores'].append(rf.oob_score_)
        proximities = rf.get_proximities()

        if internal_check:

            x_imputed, x_imputed_nonmissing = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing = True)

            # Evaluate after each iteration
            numeric_score, categorical_score = missing_metrics(
                x, x_imputed_nonmissing, ~missing, numeric_metric = numeric_metric, categorical_metric = categorical_metric
            )

            scores['continuous'].append(numeric_score)
            scores['categorical'].append(categorical_score)

            imputations.append(x_imputed)

        else:
            x_imputed = proximity_impute_iteration(x_imputed, missing, proximities, return_nonmissing = False)
            imputations.append(x_imputed)

    scores['oob_scores'].append(rf.oob_score_)


    if internal_check:
        
        if not scores['continuous'][0]:
            overall_score = np.array(scores['categorical'])
        elif not scores['categorical'][0]:
            overall_score = np.array(scores['continuous'])
        else:
            overall_score = np.mean((scores['continuous'], scores['categorical']), axis=0)

        best_idx = np.argmax(overall_score)

        if return_scores:
            return imputations[best_idx], scores
        
        return imputations[best_idx]

    return x_imputed


#-----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><><> Helpers <><><><><><><><><><><><><><><><><>#
#-----------------------------------------------------------------------------------#

def normalize_rows(matrix):
    row_sums = matrix.sum(axis = 1, keepdims=True)
    return np.where(row_sums != 0, matrix / row_sums, 0)


def get_missing(df):
    return df.isnull()
