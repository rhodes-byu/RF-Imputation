from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import manhattan_distances, euclidean_distances
import numpy as np
import pandas as pd


def kmeans_impute(x, y = None, k = None, threshold = 1e-4, max_iter = 100, p = 2,
                        impute_method = 'weighted', return_centroids = False, random_state = 42):
    """
    Perform K-Means-based imputation using the CMIWD algorithm.

    Parameters:
    -----------
    x (pd.DataFrame):
        The input DataFrame containing missing values. Columns can contain numerical 
        or categorical data. Missing values should be represented as NaN.

    y (pd.Series or None, optional):
        Categorical feature used for grouping the data. The number of unique values 
        in `y` determines the number of clusters (`k`) if `k` is not explicitly provided. 
        Default is None.

    k (int or None, optional):
        The number of clusters for the k-means algorithm. If `y` is provided, 
        `k` is derived from the number of unique values in `y`. Default is None.

    threshold (float, optional):
        Convergence threshold for centroid updates. The algorithm stops if the 
        centroid shift between iterations is less than this value. Default is 1e-4.

    max_iter (int, optional):
        Maximum number of iterations allowed for the k-means algorithm. Default is 100.

    p (int, optional):
        The norm for distance calculation. For example, `p=2` computes the 
        Euclidean distance, and `p=1` computes the Manhattan distance. Default is 2.

    impute_method (str, optional):
        The method used to impute missing values:
        - 'weighted': Average of the nearest complete instance and the cluster centroid.
        - 'nearest': Use values from the nearest complete instance in the same cluster.
        - 'centroid': Use the corresponding cluster centroid values.
        Default is 'weighted'.

    return_centroids (bool, optional):
        If True, return the final centroids and cluster assignments along with the 
        imputed DataFrame. Default is False.

    random_state (int, optional):
        Random seed for reproducibility in selecting initial centroids. Default is 42.

    Returns:
    --------
    pd.DataFrame or tuple:
        - If `return_centroids` is False: A DataFrame with missing values imputed 
        using the CMIWD algorithm.
        - If `return_centroids` is True: A tuple containing:
            - The imputed DataFrame.
            - The final centroids as a NumPy array.
            - The cluster assignments for each instance as a list.

    Raises:
    -------
    ValueError:
        If neither `y` nor `k` is provided, the function cannot determine the number 
        of clusters and will raise an error.

    Notes:
    ------
    1. The algorithm separates complete and incomplete instances, iteratively updates 
    centroids, and imputes missing values based on cluster information.
    2. The imputed DataFrame retains the original data types for non-float columns by 
    rounding and converting as necessary.
    """

    # Infer number of clusters if y is provided
    if y is not None:
        k = len(np.unique(y))
    elif k is None:
        raise ValueError("Either `y` or `k` must be specified.")

    # Separate complete and incomplete instances
    complete_instances = x.dropna().values
    incomplete_indices = x[x.isnull().any(axis=1)].index
    incomplete_instances = x.loc[incomplete_indices].values


    # Step 1: Arbitrarily select k complete instances as initial centroids
    if len(complete_instances) < k:
        print(f"Warning: The number of complete instances ({len(complete_instances)}) is less than k ({k}). Reducing k to {len(complete_instances)}.")
        k = len(complete_instances)

    if k == 0:
        print("Warning: No complete instances found. Using column-wise means as initial centroids.")
        centroids = np.nanmean(x.values, axis=0, keepdims=True)
        k = 1  # Force single cluster

    np.random.seed(random_state)
    initial_indices = np.random.choice(range(len(complete_instances)), k, replace=False)
    centroids = complete_instances[initial_indices]
    centroids = centroids.astype('float64')

    for iteration in range(max_iter):
        # Step 2: Assign each instance to the nearest centroid (partition clusters)
        cluster_assignments = []
        cluster_distances = []
        
        for instance in x.values:
            if pd.notna(instance).all():  # Complete instance
                instance = instance.astype('float64')
                distances = np.linalg.norm(centroids - instance, axis=1, ord=p)
                
            else:  # Missing-valued instance
                reference_mask = pd.notna(instance)
                distances = [
                    np.linalg.norm(centroid[reference_mask] - instance[reference_mask], ord=p)
                    for centroid in centroids
                ]
            min_distance = np.min(distances)
            cluster_assignments.append(np.argmin(distances))
            cluster_distances.append(min_distance)

        
        # Step 2: Update centroids using mean of assigned instances
        new_centroids = []
        for cluster_id in range(k):
            cluster_members = [
                x.values[i]
                for i in range(len(x))
                if cluster_assignments[i] == cluster_id and pd.notna(x.values[i]).all()
            ]
            if cluster_members:
                new_centroids.append(np.mean(cluster_members, axis=0))
            else:
                new_centroids.append(centroids[cluster_id])  # Retain centroid if no members
        new_centroids = np.array(new_centroids)
        new_centroids = new_centroids.astype('float64')


        # Check for convergence
        centroid_shift = np.linalg.norm(new_centroids - centroids, ord=p)
        centroids = new_centroids
        if centroid_shift < threshold:
            break

    # Step 3: Impute missing values
    x_imputed = x.copy()
    x_imputed = x_imputed.astype('float64')

    for idx in incomplete_indices:
        idx_loc = incomplete_indices.get_loc(idx)
        row = x.loc[idx].values


        cluster_id = cluster_assignments[idx_loc]

        # Find nearest complete instance in the same cluster
        cluster_members = [
            complete_instances[i]
            for i in range(len(complete_instances))
            if cluster_assignments[i] == cluster_id
        ]
        reference_mask = pd.notna(row)
        distances = [
            np.linalg.norm(instance[reference_mask] - row[reference_mask], ord=p)
            for instance in cluster_members
        ]

        if len(cluster_members) > 0:
            nearest_instance = cluster_members[np.argmin(distances)]
        else:
            nearest_instance = centroids[cluster_id]

        # Calculate weighted distance
        weighted_distance = np.linalg.norm(nearest_instance - centroids[cluster_id], ord=p)

        # Impute missing values
        for j, value in enumerate(row):
            if pd.isna(value):
                centroid_value = centroids[cluster_id, j]

                if impute_method == 'weighted':
                    x_imputed.loc[idx, x.columns[j]] = (nearest_instance[j] + centroid_value) / 2
                elif impute_method == 'nearest':
                    x_imputed.loc[idx, x.columns[j]] = nearest_instance[j]
                elif impute_method == 'centroid':
                    x_imputed.loc[idx, x.columns[j]] = centroid_value
                    # Check loc, idx


    # For integer vals:
    for col in x_imputed.columns:
        if x[col].dtype != 'float':
            x_imputed[col] = x_imputed[col].round().astype(x[col].dtype)

    if return_centroids:
        return x_imputed, centroids, cluster_assignments

    return x_imputed