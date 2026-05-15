#!/usr/bin/env python3
"""Small end-to-end RF-GAP imputation example."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfimputation import rfgap_impute
from rfimputation.utils.metrics import instance_metrics
from rfimputation.utils.missing import remove_mcar


def main() -> None:
    X, y = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )
    features = pd.DataFrame(X, columns=[f"feature_{idx}" for idx in range(X.shape[1])])
    target = pd.Series(y, name="class")

    missing = remove_mcar(features, pct=0.15, random_state=42)
    imputed = rfgap_impute(
        missing,
        target,
        n_iters=3,
        initialization="mean",
        global_initialization=True,
        internal_check=False,
        random_state=42,
        n_estimators=50,
    )

    metrics = instance_metrics(features, imputed, missing.isnull())
    print("Missing cells:", int(missing.isnull().sum().sum()))
    print("Average numeric R2:", metrics["global_scores"]["numeric"]["Average R2"])
    print("Average numeric RMSE:", metrics["global_scores"]["numeric"]["Average RMSE"])


if __name__ == "__main__":
    main()
