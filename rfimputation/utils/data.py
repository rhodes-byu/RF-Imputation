import pickle
import os
import numpy as np

# Save/load helpers
def save_to_pkl(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f)

def load_from_pkl(filename):
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return pickle.load(f)
    return None


def subset_pivot(df, x_col, y_col, value_col, subset_columns=None, subset_values=None):
    """
    Pivot a DataFrame after subsetting on one or more column-value pairs.

    Parameters:
    - df: input DataFrame
    - x_col: column to use as columns in the pivot table
    - y_col: column to use as index in the pivot table
    - value_col: column to use as values in the pivot table
    - subset_columns: list of columns to subset on (or single column name)
    - subset_values: list of values to match (or single value)

    Returns:
    - Pivoted DataFrame
    """
    df_temp = df.copy()

    # Handle both single values and lists
    if subset_columns is not None and subset_values is not None:
        if not isinstance(subset_columns, list):
            subset_columns = [subset_columns]
        if not isinstance(subset_values, list):
            subset_values = [subset_values]

        if len(subset_columns) != len(subset_values):
            raise ValueError("subset_columns and subset_values must be of the same length.")

        for col, val in zip(subset_columns, subset_values):
            df_temp = df_temp[df_temp[col] == val]

    df_temp = df_temp[[x_col, y_col, value_col]]
    df_pivot = df_temp.pivot_table(index=y_col, columns=x_col, values=value_col)
    df_pivot = df_pivot.reset_index()

    return df_pivot
