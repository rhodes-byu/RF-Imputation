from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
)

from scipy.stats import entropy, wasserstein_distance
import numpy as np
import pandas as pd
from sklearn.metrics.cluster import mutual_info_score
from ot import sliced_wasserstein_distance
from scipy.stats import spearmanr, entropy, gaussian_kde


#----------------------------------------------------------------------------#
#<><><><><><><><><><><><><> Instance-level Metrics <><><><><><><><><><><><><>#
#----------------------------------------------------------------------------#

def instance_metrics(x, imputed, missing = None):

    if missing is None:
        missing = x.notnull()


    numeric_features = x.select_dtypes(include=['float']).columns
    categorical_features = x.select_dtypes(exclude=['float']).columns

    feature_scores = {'numeric': {}, 'categorical': {}}
    global_scores = {'numeric': {}, 'categorical': {}}

    # Metrics for numeric features
    for feature in numeric_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]

        # Ensure non-empty and non-constant inputs for correlation calculations
        if len(true_values) > 1 and len(set(true_values)) > 1 and len(set(imputed_values)) > 1:
            pearson_corr = np.corrcoef(true_values, imputed_values)[0, 1]
            spearman_corr = spearmanr(true_values, imputed_values).correlation
        else:
            pearson_corr = np.nan
            spearman_corr = np.nan

        feature_scores['numeric'][feature] = {
            'R2': r2_score(true_values, imputed_values),
            'RMSE': mean_squared_error(true_values, imputed_values, squared=False),
            'MAE': mean_absolute_error(true_values, imputed_values),
            'MAPE': mean_absolute_percentage_error(true_values, imputed_values),
            'Pearson': pearson_corr,
            'Spearman': spearman_corr,
        }

    # Metrics for categorical features
    for feature in categorical_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]

        feature_scores['categorical'][feature] = {
            'Accuracy': accuracy_score(true_values, imputed_values),
            'F1': f1_score(true_values, imputed_values, average='weighted'),
            'Sensitivity': recall_score(true_values, imputed_values, average='weighted'),
            'Mutual Info': mutual_info_score(true_values, imputed_values),
        }

    # Calculate global metrics
    global_scores['numeric'] = {
        'Average R2': np.mean([scores['R2'] for scores in feature_scores['numeric'].values()]),
        'Average RMSE': np.mean([scores['RMSE'] for scores in feature_scores['numeric'].values()]),
        'Average MAE': np.mean([scores['MAE'] for scores in feature_scores['numeric'].values()]),
        'Average MAPE': np.mean([scores['MAPE'] for scores in feature_scores['numeric'].values()]),
        'Average Pearson': np.nanmean([scores['Pearson'] for scores in feature_scores['numeric'].values()]),
        'Average Spearman': np.nanmean([scores['Spearman'] for scores in feature_scores['numeric'].values()]),
    }

    global_scores['categorical'] = {
        'Average Accuracy': np.mean([scores['Accuracy'] for scores in feature_scores['categorical'].values()]),
        'Average F1': np.mean([scores['F1'] for scores in feature_scores['categorical'].values()]),
        'Average Sensitivity': np.mean([scores['Sensitivity'] for scores in feature_scores['categorical'].values()]),
        'Average Mutual Info': np.mean([scores['Mutual Info'] for scores in feature_scores['categorical'].values()]),
    }

    return {'feature_scores': feature_scores, 'global_scores': global_scores}


#---------------------------------------------------------------------------#
#<><><><><><><><><><><><><> Feature-level Metrics <><><><><><><><><><><><><>#
#---------------------------------------------------------------------------#



from scipy.stats import entropy, gaussian_kde
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

def feature_metrics(x, imputed, missing=None):
    """
    Computes feature-level metrics for continuous and categorical variables:
    - KL divergence (for categorical and discrete distributions)
    - Wasserstein distance (for continuous distributions)
    
    Also computes global averages for each metric.

    Args:
    - x (pd.DataFrame): Original dataset with missing values.
    - imputed (pd.DataFrame): Dataset with imputed values.
    - missing (pd.DataFrame): Boolean DataFrame indicating missing entries.

    Returns:
    - dict: A dictionary containing feature-level metrics and global averages.
    """

    if missing is None:
        missing = x.notnull()

    numeric_features = x.select_dtypes(include=['float']).columns
    categorical_features = x.select_dtypes(exclude=['float']).columns

    feature_scores = {'numeric': {}, 'categorical': {}}
    global_scores = {'numeric': {}, 'categorical': {}}

    numeric_metrics = []
    categorical_metrics = []

    # Numeric features: Wasserstein distance and KL divergence
    for feature in numeric_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]

        # Wasserstein distance (continuous)
        wasserstein = wasserstein_distance(true_values, imputed_values)
        feature_scores['numeric'][feature] = {
            'Wasserstein Distance': wasserstein,
        }
        numeric_metrics.append(wasserstein)

        # KL divergence (continuous): Use Kernel Density Estimation (KDE)
        kde_true = gaussian_kde(true_values)
        kde_imputed = gaussian_kde(imputed_values)

        # Estimate the KL divergence by evaluating the density estimates
        min_val = min(np.min(true_values), np.min(imputed_values))
        max_val = max(np.max(true_values), np.max(imputed_values))

        x_vals = np.linspace(min_val, max_val, 1000)
        true_density = kde_true(x_vals)
        imputed_density = kde_imputed(x_vals)

        # Ensure no zero densities to avoid log(0)
        true_density += 1e-10
        imputed_density += 1e-10

        # KL divergence (continuous)
        kl_div = entropy(true_density, imputed_density)
        feature_scores['numeric'][feature]['KL Divergence'] = kl_div
        numeric_metrics.append(kl_div)

    # Categorical features: KL divergence
    for feature in categorical_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]

        # Ensure consistent binning based on true values
        unique_categories = np.unique(true_values)
        bins = np.arange(len(unique_categories) + 1) - 0.5  # Create bins centered on integer categories

        # Compute normalized histograms
        true_hist = np.histogram(true_values, bins=bins, density=True)[0]
        imputed_hist = np.histogram(imputed_values, bins=bins, density=True)[0]

        # Ensure no division by zero for KL divergence
        true_hist += 1e-10
        imputed_hist += 1e-10

        # KL divergence (discrete)
        kl_div = entropy(true_hist, imputed_hist)
        feature_scores['categorical'][feature] = {
            'KL Divergence': kl_div,
        }
        categorical_metrics.append(kl_div)

    # Calculate global metrics
    if numeric_metrics:
        global_scores['numeric'] = {
            'Average Wasserstein Distance': np.mean([feature_scores['numeric'][feature].get('Wasserstein Distance', 0) for feature in numeric_features]),
            'Average KL Divergence': np.mean([feature_scores['numeric'][feature].get('KL Divergence', 0) for feature in numeric_features]),
        }
    if categorical_metrics:
        global_scores['categorical'] = {
            'Average KL Divergence': np.mean(categorical_metrics),
        }

    return {
        'feature_scores': feature_scores,
        'global_scores': global_scores,
    }




#------------------------------------------------------------------------#
#<><><><><><><><><><><><><> Joint Dist. Metric <><><><><><><><><><><><><>#
#------------------------------------------------------------------------#

# Do we need to separate for variable type?
def joint_metrics(x, imputed, n_projections = 100):
    """
    Compute the sliced Wasserstein distance between the original data (x) 
    and the imputed data.
    
    Parameters:
    - x: array-like, original data.
    - imputed: array-like, imputed data.
    - n_projections: int, number of random projections (default: 100).
    
    Returns:
    - The sliced Wasserstein distance as a measure of discrepancy.
    """
    x = np.asarray(x)
    imputed = np.asarray(imputed)

    # Ensure the inputs have the same shape
    if x.shape != imputed.shape:
        raise ValueError(f"Shape mismatch: x has shape {x.shape}, "
                         f"while imputed has shape {imputed.shape}.")

    # Validate the number of projections
    if not isinstance(n_projections, int) or n_projections <= 0:
        raise ValueError("n_projections must be a positive integer.")

    return sliced_wasserstein_distance(x, imputed, n_projections=n_projections)



#-----------------------------------------------------------------------------#
#<><><><><><><><><><><><><> Single Instance Metrics <><><><><><><><><><><><><>#
#-----------------------------------------------------------------------------#

# Returns a single metric for categorical and continuous variables. Used for RF-GAP internal check
def missing_metrics(x, imputed, missing, numeric_metric='mse', categorical_metric='accuracy'):
    numeric_features = x.select_dtypes(include=['float']).columns
    other_features = x.select_dtypes(exclude=['float']).columns

    numeric_metrics = {}
    categorical_metrics = {}


    for feature in numeric_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]
        
        if numeric_metric.lower() == 'mse':
            numeric_metrics[feature] = mean_squared_error(true_values, imputed_values)
        elif numeric_metric.lower() == 'r2':
            numeric_metrics[feature] = r2_score(true_values, imputed_values)
        elif numeric_metric.lower() == 'rmse':
            numeric_metrics[feature] = mean_squared_error(true_values, imputed_values, squared=False)


    for feature in other_features:
        true_values = x[feature][missing[feature]]
        imputed_values = imputed[feature][missing[feature]]
        
        if categorical_metric.lower() == 'accuracy':
            categorical_metrics[feature] = accuracy_score(true_values, imputed_values)
        elif categorical_metric.lower() == 'f1':
            categorical_metrics[feature] = f1_score(true_values, imputed_values, average='weighted')


    # Calculate averages
    avg_numeric_metric = np.mean(list(numeric_metrics.values())) if numeric_metrics else None
    avg_categorical_metric = np.mean(list(categorical_metrics.values())) if categorical_metrics else None

    return avg_numeric_metric, avg_categorical_metric
