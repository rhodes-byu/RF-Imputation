"""
Data loading utilities for OpenML datasets.

This module provides functions to load and preprocess classification and regression
datasets from OpenML with specific filtering criteria.
"""

import hashlib
import os
import pickle
from pathlib import Path
from typing import Dict, Any, List, Union

import openml
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# Caching utilities
def _get_cache_dir() -> Path:
    """Get or create the dataset cache directory.

    The cache defaults to a repository-local path so a fresh checkout can be
    rerun without relying on hidden state in the user's home directory. Set
    ``RFIMPUTATION_DATA_CACHE_DIR`` to override this location.
    """
    configured = os.environ.get("RFIMPUTATION_DATA_CACHE_DIR")
    cache_root = Path(configured) if configured else PROJECT_ROOT / ".cache" / "rfimputation" / "datasets"
    cache_dir = cache_root if cache_root.is_absolute() else PROJECT_ROOT / cache_root
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _get_cache_key(dataset_type: str, filters: Dict[str, Any]) -> str:
    """Generate cache key based on dataset type and filtering criteria."""
    filter_str = str(sorted(filters.items()))
    return hashlib.md5(f"{dataset_type}_{filter_str}".encode()).hexdigest()


def _load_cached_datasets(cache_key: str) -> Union[Dict[int, Dict[str, Any]], None]:
    """Load cached processed datasets if they exist."""
    cache_file = _get_cache_dir() / f"{cache_key}.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                cached_data = pickle.load(f)
                print(f"Loaded {len(cached_data)} datasets from cache: {cache_file.name}")
                return cached_data
        except Exception as e:
            print(f"Error loading cache: {e}")
            # If cache is corrupted, remove it
            cache_file.unlink(missing_ok=True)
    return None


def _save_cached_datasets(cache_key: str, datasets: Dict[int, Dict[str, Any]]) -> None:
    """Save processed datasets to cache."""
    cache_file = _get_cache_dir() / f"{cache_key}.pkl"
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(datasets, f)
        print(f"Cached {len(datasets)} datasets to: {cache_file.name}")
    except Exception as e:
        print(f"Error saving cache: {e}")


def clear_dataset_cache() -> None:
    """Clear all cached datasets."""
    cache_dir = _get_cache_dir()
    cache_files = list(cache_dir.glob("*.pkl"))
    for cache_file in cache_files:
        cache_file.unlink()
    print(f"Cleared {len(cache_files)} cached dataset files from: {cache_dir}")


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


def load_regression_data(use_cache: bool = True) -> Dict[int, Dict[str, Any]]:
    """
    Load regression datasets from OpenML with caching support.
    
    Loads datasets from OpenML suite 353 with the following criteria:
    - No missing values
    - Less than 5000 instances
    - Less than 100 features
    
    Args:
        use_cache: Whether to use cached datasets if available (default: True)
    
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
    # Define filtering criteria for cache key
    filters = {
        'suite': 353,
        'max_instances': 5000,
        'max_features': 100,
        'no_missing': True
    }
    
    # Check cache first
    if use_cache:
        cache_key = _get_cache_key('regression', filters)
        cached_data = _load_cached_datasets(cache_key)
        if cached_data is not None:
            return cached_data
    
    # If not cached, load and process datasets
    print("Loading regression datasets from OpenML (this may take a while)...")
    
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
    
    # Save to cache
    if use_cache and datasets:
        cache_key = _get_cache_key('regression', filters)
        _save_cached_datasets(cache_key, datasets)
    
    return datasets


def load_classification_data(use_cache: bool = True) -> Dict[int, Dict[str, Any]]:
    """
    Load classification datasets from OpenML with caching support.
    
    Loads datasets from OpenML-CC18 suite with the following criteria:
    - No missing values
    - Less than 5000 instances
    - Less than 100 features
    
    Args:
        use_cache: Whether to use cached datasets if available (default: True)
    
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
    # Define filtering criteria for cache key
    filters = {
        'suite': 'OpenML-CC18',
        'max_instances': 5000,
        'max_features': 100,
        'no_missing': True
    }
    
    # Check cache first
    if use_cache:
        cache_key = _get_cache_key('classification', filters)
        cached_data = _load_cached_datasets(cache_key)
        if cached_data is not None:
            return cached_data
    
    # If not cached, load and process datasets
    print("Loading classification datasets from OpenML (this may take a while)...")
    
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
    
    # Save to cache
    if use_cache and datasets:
        cache_key = _get_cache_key('classification', filters)
        _save_cached_datasets(cache_key, datasets)
    
    return datasets


# Legacy function names for backward compatibility
def load_reg_data(use_cache: bool = True) -> Dict[int, Dict[str, Any]]:
    """
    Legacy function name for load_regression_data().
    
    Args:
        use_cache: Whether to use cached datasets if available (default: True)
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
    """
    return load_regression_data(use_cache=use_cache)


def load_class_data(use_cache: bool = True) -> Dict[int, Dict[str, Any]]:
    """
    Legacy function name for load_classification_data().
    
    Args:
        use_cache: Whether to use cached datasets if available (default: True)
    
    Returns:
        Dict[int, Dict[str, Any]]: Dictionary mapping dataset IDs to dataset information.
    """
    return load_classification_data(use_cache=use_cache)
