"""
Dataset loading utilities for RF-Imputation.

This module provides access to OpenML datasets for classification and regression
tasks with appropriate preprocessing and filtering.
"""

from .loaders import (
    load_regression_data,
    load_classification_data,
    load_reg_data,  # Legacy alias
    load_class_data,  # Legacy alias
    clear_dataset_cache
)

__all__ = [
    'load_regression_data',
    'load_classification_data', 
    'load_reg_data',
    'load_class_data',
    'clear_dataset_cache'
]

