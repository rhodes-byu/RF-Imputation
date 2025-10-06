from rfimputation.core.rfgapimpute import rfgap_impute
import numpy as np

def rfgap_mean(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_mean_global(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_median(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_median_global(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)

def rfgap_knn(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='knn', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_knn_global(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='knn', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


# A single variable use, like missforest
def rfgap_1_var(x, y = None, x_test = None, random_state = None, max_features = 1, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state,
                 max_features = max_features, **kwargs)


def rfgap_mean_1_var(x, y = None, x_test = None, random_state = None, max_features = 1, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state,
                 max_features = max_features, **kwargs)


def rfgap_knn_1_var(x, y = None, x_test = None, random_state = None, max_features = 1, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='knn', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state,
                 max_features = max_features, **kwargs)
#-----------------------------------------------------#

def rfgap_n_var(x, y = None, x_test = None, random_state = None, max_features = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=True, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, 
                 max_features = max_features, **kwargs)

# REMOVE INTERNAL CHECK HERE
def rfgap_mean_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_mean_global_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='mean', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_median_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_median_global_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='median', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)

def rfgap_knn_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='knn', global_initialization=False, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)


def rfgap_knn_global_no_check(x, y = None, x_test = None, random_state = None, **kwargs):
    return rfgap_impute(x, y, n_iters=10, initialization='knn', global_initialization=True, 
                 numeric_metric='r2', categorical_metric='f1', internal_check=False, 
                 return_scores=False, return_multi_impute=False,  x_test = x_test, random_state=random_state, **kwargs)

