"""Tests for missing data generation utilities."""

from __future__ import annotations

import pandas as pd

from rfimputation.utils.missing import remove_mar, remove_mcar, remove_mnar


class TestMissingDataGeneration:
    def test_remove_mcar_is_deterministic_for_a_fixed_seed(self, sample_classification_data):
        X, _ = sample_classification_data
        first = remove_mcar(X, pct=0.2, random_state=42)
        second = remove_mcar(X, pct=0.2, random_state=42)
        pd.testing.assert_frame_equal(first, second)
        assert int(first.isnull().sum().sum()) > 0

    def test_remove_mar_and_mnar_preserve_shape(self, sample_regression_data):
        X, _ = sample_regression_data
        mar = remove_mar(X, q=0.8, p=0.2, random_state=42)
        mnar = remove_mnar(X, q=0.8, p=0.2, random_state=42)
        assert mar.shape == X.shape
        assert mnar.shape == X.shape
