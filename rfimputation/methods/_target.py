"""Helpers for imputation methods that use the response as a feature."""

from __future__ import annotations

import pandas as pd


def append_target_feature(x: pd.DataFrame, y: pd.Series | None) -> tuple[pd.DataFrame, str]:
    """Return ``x`` with ``y`` appended under a safe, droppable column name."""
    if y is None:
        raise ValueError("y-as-feature imputation requires a target series")

    target_name = y.name if y.name is not None else "__target__"
    target_name = str(target_name)
    while target_name in x.columns:
        target_name = f"_{target_name}"

    target = pd.Series(y, index=x.index, name=target_name)
    return pd.concat([x, target], axis=1), target_name
