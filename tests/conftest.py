"""Test configuration for pytest."""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression


@pytest.fixture
def sample_classification_data():
    """Create sample classification dataset for testing."""
    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    return pd.DataFrame(X), pd.Series(y)


@pytest.fixture
def sample_regression_data():
    """Create sample regression dataset for testing."""
    X, y = make_regression(
        n_samples=100,
        n_features=10,
        n_informative=8,
        noise=0.1,
        random_state=42,
        n_targets=1
    )
    return pd.DataFrame(X), pd.Series(y)


@pytest.fixture
def sample_data_with_missing():
    """Create sample dataset with missing values."""
    np.random.seed(42)
    data = pd.DataFrame({
        'A': np.random.normal(0, 1, 100),
        'B': np.random.normal(0, 1, 100),
        'C': np.random.normal(0, 1, 100),
        'D': np.random.normal(0, 1, 100),
    })
    
    # Introduce some missing values
    missing_mask = np.random.random((100, 4)) < 0.1
    data[missing_mask] = np.nan
    
    return data