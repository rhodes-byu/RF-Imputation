import pandas as pd
import numpy as np

#----------------------------------------------------------------------------#
#<><><><><><><><><><><><><> Missing Data Transform <><><><><><><><><><><><><>#
#----------------------------------------------------------------------------#

import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def missing_prep_transform(train_data, test_data=None, continuous_transform='standardize', categorical_transform='encode'):
    """
    Preprocesses a DataFrame by handling missing values and applying transformations
    to continuous and categorical features.

    Parameters:
    - train_data (pd.DataFrame): The input DataFrame for training to be transformed.
    - test_data (pd.DataFrame): An optional test DataFrame to be transformed using the
                                 scaling model fit on the training data.
    - continuous_transform (str): The transformation method for continuous features. 
                                  Options are 'standardize' or 'normalize'. Default is 'standardize'.
    - categorical_transform (str): The transformation method for categorical features.
                                    Options are 'encode' (integer encoding) or 'onehot' (one-hot encoding).
                                    Default is 'encode'.

    Returns:
    - tuple: A tuple containing:
        - pd.DataFrame: The transformed training DataFrame.
        - pd.DataFrame: The transformed test DataFrame (if provided).
    """
    # Identify continuous and other features (non-continuous)
    continuous_features = train_data.select_dtypes(include='float').columns
    other_features = train_data.select_dtypes(exclude='float').columns

    # Initialize scalers
    scaler = None
    if continuous_transform == 'standardize':
        scaler = StandardScaler()
    elif continuous_transform == 'normalize':
        scaler = MinMaxScaler()
    else:
        raise ValueError("continuous_transform must be 'standardize' or 'normalize'")

    # Process continuous features in training data
    if len(continuous_features) > 0:
        train_data[continuous_features] = scaler.fit_transform(train_data[continuous_features])
        if test_data is not None:
            test_data[continuous_features] = scaler.transform(test_data[continuous_features])

    # Process categorical features
    if len(other_features) > 0:
        if categorical_transform == 'encode':
            # Integer encoding for categorical features
            for feature in other_features:
                train_data[feature] = pd.Categorical(train_data[feature]).codes
                if test_data is not None:
                    # Ensure test data categories align with training data
                    test_data[feature] = pd.Categorical(test_data[feature], 
                                                        categories=train_data[feature].cat.categories).codes
        elif categorical_transform == 'onehot':
            # One-hot encoding for categorical features
            train_data = pd.get_dummies(train_data, columns=other_features)
            if test_data is not None:
                test_data = pd.get_dummies(test_data, columns=other_features)
                # Align test_data columns with train_data columns
                test_data = test_data.reindex(columns=train_data.columns, fill_value=0)
        else:
            raise ValueError("categorical_transform must be 'encode' or 'onehot'")

    return (train_data, test_data) if test_data is not None else train_data




#-----------------------------------------------------------------#
#<><><><><><><><><><><><><> Remove MCAR <><><><><><><><><><><><><>#
#-----------------------------------------------------------------#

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
