"""Small data and serialization helpers used across experiments and scripts."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def save_to_pkl(data: Any, filename: str | Path) -> None:
    """Serialize ``data`` to ``filename`` and create parent directories as needed."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(data, handle)


def load_from_pkl(filename: str | Path) -> Any | None:
    """Load a pickle file if it exists, otherwise return ``None``."""
    path = Path(filename)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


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
