#!/usr/bin/env python3
"""
Method Comparison Example

This example compares different imputation methods on the same dataset.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression
import sys
import os

# Add the package to path for development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def create_regression_data():
    """Create sample regression dataset with missing values."""
    # Generate regression dataset
    X, y = make_regression(
        n_samples=150,
        n_features=8,
        n_informative=6,
        noise=0.1,
        random_state=42,
        n_targets=1
    )
    
    # Convert to DataFrame
    feature_names = [f'feature_{i}' for i in range(8)]
    data = pd.DataFrame(X, columns=feature_names)
    data['target'] = y
    
    # Introduce missing values with MAR pattern
    np.random.seed(42)
    # Higher probability of missing for higher values of feature_0
    missing_prob = 0.1 + 0.1 * (data['feature_0'] > data['feature_0'].median())
    missing_mask = np.random.random(len(data)) < missing_prob
    
    data_with_missing = data.copy()
    # Make some values missing in multiple columns
    for col in ['feature_1', 'feature_2', 'feature_3']:
        mask = missing_mask & (np.random.random(len(data)) < 0.3)
        data_with_missing.loc[mask, col] = np.nan
    
    return data, data_with_missing


def main():
    """Run the method comparison example."""
    print("🔬 RF-Imputation: Method Comparison Example")
    print("=" * 50)
    
    # Create sample data
    print("📊 Creating regression dataset with MAR missing pattern...")
    original_data, missing_data = create_regression_data()
    
    print(f"Dataset shape: {missing_data.shape}")
    print(f"Missing values per column:")
    for col in missing_data.columns:
        missing_count = missing_data[col].isnull().sum()
        if missing_count > 0:
            print(f"  {col}: {missing_count} ({missing_count/len(missing_data)*100:.1f}%)")
    
    # TODO: Once package is restructured, add method comparison
    print("\n🚧 Package restructuring in progress...")
    print("📝 This example will be updated once all imputation methods are properly imported.")
    
    # Future implementation will look like:
    """
    # Define methods to compare
    methods = {
        'RFGAP': rfi.core.RFGAPImputer(n_estimators=50),
        'Mean': rfi.methods.SimpleImputer(strategy='mean'),
        'MICE': rfi.methods.MICEImputer(max_iter=10),
        'KNN': rfi.methods.KNNImputer(n_neighbors=5)
    }
    
    print("\n🔧 Comparing imputation methods...")
    results = {}
    
    for name, imputer in methods.items():
        print(f"  Testing {name}...")
        imputed_data = imputer.fit_transform(missing_data)
        
        # Calculate imputation error
        error = rfi.utils.metrics.imputation_error(
            original_data, imputed_data, missing_data
        )
        results[name] = error
        print(f"    Imputation error: {error:.4f}")
    
    # Display results
    print("\n📈 Results Summary:")
    print("-" * 30)
    for method, error in sorted(results.items(), key=lambda x: x[1]):
        print(f"{method:>10}: {error:.4f}")
    
    best_method = min(results.items(), key=lambda x: x[1])
    print(f"\n🏆 Best method: {best_method[0]} (error: {best_method[1]:.4f})")
    """


if __name__ == "__main__":
    main()