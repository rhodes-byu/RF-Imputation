"""Tests for core RF-GAP functionality."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rfimputation import RFGAP, rfgap_impute


class TestRFGAP:
    def test_top_level_exports_are_available(self):
        assert RFGAP is not None
        assert callable(rfgap_impute)

    def test_rfgap_impute_fills_missing_values(self, sample_data_with_missing):
        y = pd.Series(np.random.default_rng(42).integers(0, 2, size=len(sample_data_with_missing)))
        imputed = rfgap_impute(
            sample_data_with_missing,
            y,
            n_iters=1,
            initialization="mean",
            global_initialization=True,
            internal_check=False,
            random_state=42,
            n_estimators=20,
        )
        assert imputed.shape == sample_data_with_missing.shape
        assert int(imputed.isnull().sum().sum()) == 0
