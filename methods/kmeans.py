from methods.kmeansimpute import kmeans_impute
import numpy as np
import pandas as pd

def kmeans_unsupervised(x, y = None, x_test = None, random_state = None, k = 10):

    if random_state is not None:
        np.random.seed(random_state)
    
    if x_test is not None:
        return kmeans_impute(x = x, k = k), kmeans_impute(x = x_test, k = k)

    else:
        return kmeans_impute(x = x, k = k)



def kmeans_class_cond(x, y = None, x_test = None, random_state = None, k = 10):
    if random_state is not None:
        np.random.seed(random_state)
    

    if x_test is not None:
        return kmeans_impute(x  = x, y = y, k = k), kmeans_impute(x = x_test, k = k)

    else:
        return kmeans_impute(x, y, k = k)


def kmeans_y_feat(x, y = None, x_test = None, random_state = None, k = 10):
    if random_state is not None:
        np.random.seed(random_state)

    x = pd.concat([x, y], axis = 1)

    if x_test is not None:
        return kmeans_impute(x = x, k = k).drop(columns = y.name), kmeans_impute(x = x_test, k = k)

    else:
        return kmeans_impute(x = x, k = k)
