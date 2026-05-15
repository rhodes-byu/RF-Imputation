"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rfimputation.utils.metrics import instance_metrics


class TestEvaluationMetrics:
    def test_instance_metrics_returns_numeric_and_categorical_scores(self):
        reference = pd.DataFrame(
            {
                "num": [1.0, 2.0, 3.0, 4.0],
                "cat": [0, 1, 0, 1],
            }
        )
        imputed = pd.DataFrame(
            {
                "num": [1.0, 2.2, 2.8, 4.0],
                "cat": [0, 1, 1, 1],
            }
        )
        missing = pd.DataFrame(
            {
                "num": [False, True, True, False],
                "cat": [False, False, True, False],
            }
        )
        metrics = instance_metrics(reference, imputed, missing)
        assert "Average R2" in metrics["global_scores"]["numeric"]
        assert "Average Accuracy" in metrics["global_scores"]["categorical"]
        assert not np.isnan(metrics["global_scores"]["numeric"]["Average RMSE"])
