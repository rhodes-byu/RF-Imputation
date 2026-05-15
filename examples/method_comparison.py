#!/usr/bin/env python3
"""Compare a few imputation methods on a toy regression problem."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_regression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfimputation.methods import knn_unsupervised, mean_impute_global, mice_unsupervised
from rfimputation.utils.metrics import instance_metrics
from rfimputation.utils.missing import remove_mcar


def evaluate(method, reference: pd.DataFrame, X_missing: pd.DataFrame, y: pd.Series) -> float:
    X_imputed = method(X_missing, y, random_state=42)
    if isinstance(X_imputed, tuple):
        X_imputed = X_imputed[0]
    metrics = instance_metrics(reference, X_imputed, X_missing.isnull())
    return metrics["global_scores"]["numeric"]["Average RMSE"]


if __name__ == "__main__":
    X, y = make_regression(
        n_samples=120,
        n_features=8,
        n_informative=6,
        noise=0.2,
        random_state=42,
    )
    X_reference = pd.DataFrame(X, columns=[f"feature_{idx}" for idx in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    X_missing = remove_mcar(X_reference, pct=0.15, random_state=42)

    methods = {
        "mean_impute_global": mean_impute_global,
        "knn_unsupervised": knn_unsupervised,
        "mice_unsupervised": mice_unsupervised,
    }

    for name, method in methods.items():
        rmse = evaluate(method, X_reference, X_missing, y_series)
        print(f"{name}: Average RMSE={rmse:.4f}")
