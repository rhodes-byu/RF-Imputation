"""
Data loading utilities for OpenML datasets.

This module provides functions to load and preprocess classification and regression
datasets from OpenML with specific filtering criteria.
"""

import openml
import os
import pandas as pd
from typing import Dict, Any, List, Union


# Classification dataset indices from OpenML-CC18 suite
def _get_classification_indices() -> List[int]:
    """Get filtered classification dataset indices from OpenML-CC18 suite."""
    class_idx = openml.study.get_suite('OpenML-CC18').data
    class_idx = openml.datasets.list_datasets(data_id=class_idx, output_format='dataframe')
    class_idx = class_idx[class_idx['NumberOfInstancesWithMissingValues'] == 0]
    class_idx = class_idx[class_idx['NumberOfInstances'] < 5000]
    class_idx = class_idx[class_idx['NumberOfFeatures'] < 100]
    class_idx.sort_values(by='NumberOfInstances', ascending=True, inplace=True)
    return class_idx.did.values.tolist()


# Regression dataset indices from OpenML suite 353
def _get_regression_indices() -> List[int]:
    """Get filtered regression dataset indices from OpenML suite 353."""
    reg_idx = openml.study.get_suite(353).data
    reg_idx = openml.datasets.list_datasets(data_id=reg_idx, output_format='dataframe')
    reg_idx = reg_idx[reg_idx['NumberOfInstancesWithMissingValues'] == 0]
    reg_idx = reg_idx[reg_idx['NumberOfInstances'] < 5000]
    reg_idx = reg_idx[reg_idx['NumberOfFeatures'] < 100]
    reg_idx.sort_values(by='NumberOfInstances', ascending=True, inplace=True)
    return reg_idx.did.values.tolist()


def _preprocess_features(X: Union[pd.DataFrame, Any]) -> pd.DataFrame:
    """
    Preprocess features by encoding categorical variables and normalizing.
    
    Args:
        X: Input feature DataFrame or array-like
        
    Returns:
        Preprocessed feature DataFrame
    """
    # Ensure X is a DataFrame
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    
    # Convert categorical variables to dummy variables
    X = pd.get_dummies(X, drop_first=False)
    
    # Convert boolean columns to integers
    bool_cols = X.select_dtypes(bool).columns
    X[bool_cols] = X[bool_cols].astype(int)
    
    # Normalize numerical features to [0, 1] range
    X = X.apply(lambda x: (x - x.min()) / (x.max() - x.min()) if x.dtype == 'float64' else x)
    
    return X


def load_regression_data() -> Dict[int, Dict[str, Any]]:
    """
    Load regression datasets from OpenML.
    
    Loads datasets from OpenML suite 353 with the following criteria:
    - No missing values
    - Less than 5000 instances
    - Less than 100 features
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
            Each dataset entry contains:
            - 'did': Dataset ID
            - 'name': Dataset name
            - 'n_samples': Number of samples
            - 'n_features': Number of features
            - 'X': Feature matrix (preprocessed)
            - 'y': Target values
    """
    reg_indices = _get_regression_indices()
    datasets = {}
    
    for did in reg_indices:
        try:
            dataset = openml.datasets.get_dataset(
                did, 
                download_data=True, 
                download_qualities=False, 
                download_features_meta_data=False
            )
            X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
            if y is not None:
                y = y.astype(float)
            X = _preprocess_features(X)
            
            datasets[did] = {
                'did': did,
                'name': dataset.name,
                'n_samples': X.shape[0],
                'n_features': X.shape[1],
                'X': X,
                'y': y
            }
        except Exception as e:
            print(f"Error loading regression dataset {did}: {e}")
    
    return datasets


def load_classification_data() -> Dict[int, Dict[str, Any]]:
    """
    Load classification datasets from OpenML.
    
    Loads datasets from OpenML-CC18 suite with the following criteria:
    - No missing values
    - Less than 5000 instances
    - Less than 100 features
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
            Each dataset entry contains:
            - 'did': Dataset ID
            - 'name': Dataset name
            - 'n_samples': Number of samples
            - 'n_features': Number of features
            - 'X': Feature matrix (preprocessed)
            - 'y': Target labels
    """
    class_indices = _get_classification_indices()
    datasets = {}
    
    for did in class_indices:
        try:
            dataset = openml.datasets.get_dataset(
                did, 
                download_data=True, 
                download_qualities=False, 
                download_features_meta_data=False
            )
            X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
            X = _preprocess_features(X)
            
            datasets[did] = {
                'did': did,
                'name': dataset.name,
                'n_samples': X.shape[0],
                'n_features': X.shape[1],
                'X': X,
                'y': y
            }
        except Exception as e:
            print(f"Error loading classification dataset {did}: {e}")
    
    return datasets


# Legacy function names for backward compatibility
def load_reg_data() -> Dict[int, Dict[str, Any]]:
    """
    Legacy function name for load_regression_data().
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
    """
    return load_regression_data()


def load_class_data() -> Dict[int, Dict[str, Any]]:
    """
    Legacy function name for load_classification_data().
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
    """
    return load_classification_data()