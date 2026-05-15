"""Tests for traditional imputation wrappers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rfimputation.methods import knn_unsupervised, mean_impute_global


class TestTraditionalMethods:
    def test_mean_impute_global_fills_missing_values(self, sample_data_with_missing):
        imputed = mean_impute_global(sample_data_with_missing, random_state=42)
        assert imputed.shape == sample_data_with_missing.shape
        assert int(imputed.isnull().sum().sum()) == 0

    def test_knn_unsupervised_fills_missing_values(self, sample_data_with_missing):
        y = pd.Series(np.random.default_rng(42).normal(size=len(sample_data_with_missing)))
        imputed = knn_unsupervised(sample_data_with_missing, y, random_state=42)
        assert imputed.shape == sample_data_with_missing.shape
        assert int(imputed.isnull().sum().sum()) == 0
