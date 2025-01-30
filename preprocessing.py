import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><><> Preprocess Data <><><><><><><><><><><><><><><><> #
#----------------------------------------------------------------------------------#

def missing_prep_transform(data, continuous_transform='standardize', categorical_transform='encode'):

    """
    Preprocesses a DataFrame by handling missing values and applying transformations
    to continuous and categorical features.

    Parameters:
    - data (pd.DataFrame): The input DataFrame to be transformed.
    - continuous_transform (str): The transformation method for continuous features. 
                                  Options are 'standardize' or 'normalize'. Default is 'standardize'.
    - categorical_transform (str): The transformation method for categorical features.
                                    Options are 'encode' (integer encoding) or 'onehot' (one-hot encoding).
                                    Default is 'encode'.

    Returns:
    - pd.DataFrame: The transformed DataFrame with processed continuous and categorical features.

    Raises:
    - ValueError: If `continuous_transform` is not 'standardize' or 'normalize', or if 
                  `categorical_transform` is not 'encode' or 'onehot'.
    """

    # Identify continuous and other features (non-continuous)
    continuous_features = data.select_dtypes(include='float').columns
    other_features = data.select_dtypes(exclude='float').columns

    # Process continuous features
    if len(continuous_features) > 0:
        if continuous_transform == 'standardize':
            # Standardize continuous features (z-score normalization)
            data[continuous_features] = data[continuous_features].transform(lambda x: (x - x.mean()) / x.std())
        elif continuous_transform == 'normalize':
            # Normalize continuous features to the range [0, 1]
            data[continuous_features] = data[continuous_features].transform(lambda x: (x - x.min()) / (x.max() - x.min()))
        else:
            raise ValueError("continuous_transform must be 'standardize' or 'normalize'")

    # Process categorical features
    if len(other_features) > 0:
        if categorical_transform == 'encode':
            # Integer encoding for categorical features
            data[other_features] = data[other_features].transform(lambda x: pd.Categorical(x).codes)
        elif categorical_transform == 'onehot':
            # One-hot encoding for categorical features
            data = pd.get_dummies(data, columns=other_features)
        else:
            raise ValueError("categorical_transform must be 'encode' or 'onehot'")

    return data

def train_test(df, random_state=42):
    """
    Only currently set to work if the df has labels in the first column.
    """

    label_column = df.columns[0]

    y = df.pop(label_column)

    x_train, x_test, y_train, y_test = train_test_split(df, y, test_size=0.2, random_state=random_state)

    return x_train, x_test, y_train, y_test

def remove_mcar(df, pct=0.10, random_state=42):
    
    """
    Removes a specified percentage of values from each column in the DataFrame 
    randomly, simulating a Missing Completely at Random (MCAR) scenario.

    Parameters
    ----------
    df : pd.DataFrame
        The input DataFrame from which to remove values.
    pct : float, optional, default=0.10
        The percentage of values to remove from each column. Should be a value 
        between 0 and 1.
    random_state : int, optional, default=42
        The seed for the random number generator to ensure reproducibility.

    Returns
    -------
    pd.DataFrame
        A DataFrame with the specified percentage of values removed from each column.

    Notes
    -----
    The function masks values in different ways depending on the data type of each column:
    - Integer columns are replaced with `pd.NA` (nullable integer type).
    - Numeric columns (float types) are replaced with `np.nan`.
    - Categorical columns are replaced with `pd.NA`.
    - Object (string) columns are replaced with `None`.
    - DateTime columns are replaced with `pd.NaT`.
    """
    
    np.random.seed(random_state)  # Set the seed for reproducibility
    
    def mask_column(column, pct):
        """Helper function to mask a specified percentage of values in a column."""
        # Create a random mask where a specified percentage is masked
        mask = np.random.rand(len(column)) >= pct
        
        # Mask values based on column type
        if pd.api.types.is_integer_dtype(column):
            return column.astype("Int64").where(mask, pd.NA)  # Convert to nullable Int64
        elif pd.api.types.is_numeric_dtype(column):
            return column.where(mask, np.nan)  # Use np.nan for floats
        elif pd.api.types.is_categorical_dtype(column):
            return column.where(mask, pd.NA)  # Use pd.NA for categorical
        elif pd.api.types.is_object_dtype(column):
            return column.where(mask, None)  # Use None for objects
        elif pd.api.types.is_datetime64_any_dtype(column):
            return column.where(mask, pd.NaT)  # Use pd.NaT for datetime
        else:
            return column.where(mask)  # Fallback for unknown dtypes
    
    # Apply the masking function to each column in the DataFrame
    return df.apply(lambda col: mask_column(col, pct))

#----------------------------------------------------------------------------------#
#<><><><><><><><><><><><><><><> Get Missing Dataframe <><><><><><><><><><><><><><><#
#----------------------------------------------------------------------------------#

def get_missing_df(df, pct=0.10, random_state=42):

    preprocessed_data = missing_prep_transform(df, continuous_transform='standardize', categorical_transform='encode')

    if preprocessed_data.empty:
        print("Preprocessed data is empty.")
        return preprocessed_data, None, None, None, None

    x_train, x_test, y_train, y_test = train_test(preprocessed_data, random_state=random_state)

    df_missing = remove_mcar(x_train, pct=pct, random_state=random_state)

    return df_missing, x_train, x_test, y_train, y_test



def get_missing_df_test_set(df, pct=0.10, random_state=42):

    preprocessed_data = missing_prep_transform(df, continuous_transform='standardize', categorical_transform='encode')

    if preprocessed_data.empty:
        print("Preprocessed data is empty.")
        return preprocessed_data, None, None, None, None

    x_train, x_test, y_train, y_test = train_test(preprocessed_data, random_state=random_state)

    df_missing = remove_mcar(x_train, pct=pct, random_state=random_state)
    df_missing_test = remove_mcar(x_test, pct=pct, random_state=random_state)

    return df_missing, df_missing_test, x_train, x_test, y_train, y_test