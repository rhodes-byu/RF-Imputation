import pandas as pd
import numpy as np


def missing_prep_transform(data):
    
    continuous_features = data.select_dtypes(include = 'float').columns
    other_features = data.select_dtypes(exclude = 'float').columns


    if len(continuous_features) > 0:
        data[continuous_features] = data[continuous_features].transform(lambda x: (x - x.mean()) / x.std())
    
    if len(other_features) > 0:
        data[other_features] = data[other_features].transform(lambda x: pd.Categorical(x).codes)

    return data



def remove_mcar(df, pct = 0.10, random_state=42):
    np.random.seed(random_state)  # Ensure reproducibility
    
    def mask_column(column, pct):
        mask = np.random.rand(len(column)) >= pct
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
    
    return df.apply(lambda col: mask_column(col, pct))