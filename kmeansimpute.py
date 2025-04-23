from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import manhattan_distances, euclidean_distances
import numpy as np
import pandas as pd

def kmeans_impute(x, y=None, k=10, threshold=1e-4, max_iter=100, p=2,
                  impute_method='weighted', return_centroids=False, random_state=42):
    """
    (docstring unchanged)
    """

    # Copy and clean input: Replace pd.NA with np.nan and cast to float
    x = x.copy().replace({pd.NA: np.nan})
    x = x.astype('float64')  # Ensures compatibility with NumPy operations

    # Handle y if provided
    if y is not None:
        y = y.replace({pd.NA: np.nan})
        k = len(np.unique(y.dropna()))
    elif k is None:
        raise ValueError("Either `y` or `k` must be specified.")

    # Separate complete and incomplete instances
    complete_instances = x.dropna().values
    incomplete_indices = x[x.isnull().any(axis=1)].index
    incomplete_instances = x.loc[incomplete_indices].values

    # Step 1: Initialize centroids
    if len(complete_instances) < k:
        print(f"Warning: The number of complete instances ({len(complete_instances)}) is less than k ({k}). Reducing k to {len(complete_instances)}.")
        k = len(complete_instances)

    if k == 0:
        print("Warning: No complete instances found. Using column-wise means as initial centroids.")
        centroids = np.nanmean(x.values, axis=0, keepdims=True)
        k = 1
    else:
        np.random.seed(random_state)
        initial_indices = np.random.choice(range(len(complete_instances)), k, replace=False)
        centroids = complete_instances[initial_indices]

    for iteration in range(max_iter):
        cluster_assignments = []
        cluster_distances = []

        for instance in x.values:
            if not np.isnan(instance).any():
                distances = np.linalg.norm(centroids - instance, axis=1, ord=p)
            else:
                reference_mask = ~np.isnan(instance)
                distances = [
                    np.linalg.norm(centroid[reference_mask] - instance[reference_mask], ord=p)
                    for centroid in centroids
                ]
            cluster_assignments.append(np.argmin(distances))
            cluster_distances.append(np.min(distances))

        # Step 2: Update centroids
        new_centroids = []
        for cluster_id in range(k):
            cluster_members = [
                x.values[i]
                for i in range(len(x))
                if cluster_assignments[i] == cluster_id and not np.isnan(x.values[i]).any()
            ]
            if cluster_members:
                new_centroids.append(np.mean(cluster_members, axis=0))
            else:
                new_centroids.append(centroids[cluster_id])
        new_centroids = np.array(new_centroids)

        # Convergence check
        centroid_shift = np.linalg.norm(new_centroids - centroids, ord=p)
        centroids = new_centroids
        if centroid_shift < threshold:
            break

    # Step 3: Impute missing values
    x_imputed = x.copy()

    for idx in incomplete_indices:
        row = x.loc[idx].values
        idx_loc = x.index.get_loc(idx)
        cluster_id = cluster_assignments[idx_loc]

        cluster_members = [
            instance for i, instance in enumerate(complete_instances)
            if cluster_assignments[i] == cluster_id
        ]
        reference_mask = ~np.isnan(row)
        distances = [
            np.linalg.norm(instance[reference_mask] - row[reference_mask], ord=p)
            for instance in cluster_members
        ] if cluster_members else []

        nearest_instance = cluster_members[np.argmin(distances)] if distances else centroids[cluster_id]
        for j, value in enumerate(row):
            if np.isnan(value):
                centroid_value = centroids[cluster_id, j]
                if impute_method == 'weighted':
                    x_imputed.loc[idx, x.columns[j]] = (nearest_instance[j] + centroid_value) / 2
                elif impute_method == 'nearest':
                    x_imputed.loc[idx, x.columns[j]] = nearest_instance[j]
                elif impute_method == 'centroid':
                    x_imputed.loc[idx, x.columns[j]] = centroid_value

    # Restore original column types where possible
    for col in x_imputed.columns:
        if not pd.api.types.is_float_dtype(x[col]):
            try:
                x_imputed[col] = x_imputed[col].round().astype(x[col].dtype)
            except Exception:
                pass  # fallback if conversion fails

    if return_centroids:
        return x_imputed, centroids, cluster_assignments

    return x_imputed
