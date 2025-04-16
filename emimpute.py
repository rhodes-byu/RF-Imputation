

import numpy as np
import pandas as pd
from functools import reduce

# def em_impute(df, eps = 0.01):
#     """ Imputes given data using expectation maximization.

#     E-step: Calculates the expected complete data log likelihood ratio.
#     M-step: Finds the parameters that maximize the log likelihood of the
#     complete data.

#     Parameters
#     ----------
#     data: numpy.nd.array
#         Data to impute.
#     eps: float
#         The amount of minimum change between iterations to break, if relative change < eps, converge.
#         relative change = abs(current - previous) / previous
#     inplace: boolean
#         If True, operate on the numpy array reference

#     Returns
#     -------
#     numpy.nd.array
#         Imputed data.

#     """

#     continuous_features = df.select_dtypes(include='float').columns
#     other_features = df.select_dtypes(exclude='float').columns

#     data = df.values
#     nan_xy = np.argwhere(pd.isna(data))
#     for x_i, y_i in nan_xy:
#         col = data[:, int(y_i)]
#         mu = col[~pd.isna(col)].mean()
#         std = col[~pd.isna(col)].std()
#         col[x_i] = np.random.normal(loc=mu, scale=std)
#         previous, i = 1, 1
#         while True:
#             i += 1
#             # Expectation
#             mu = col[~pd.isna(col)].mean()
#             std = col[~pd.isna(col)].std()
#             # Maximization
#             col[x_i] = np.random.normal(loc=mu, scale=std)
#             # Break out of loop if likelihood doesn't change at least 10%
#             # and has run at least 5 times
#             delta = np.abs(col[x_i]-previous)/previous
#             if i > 5 and delta < eps:
#                 data[x_i][y_i] = col[x_i]
#                 break
#             data[x_i][y_i] = col[x_i]
#             previous = col[x_i]


#     data = pd.DataFrame(data, columns=df.columns, dtype = float)

#     for col in df.columns:
#         if df[col].dtype != 'float':
#             data[col] = data[col].round().astype(df[col].dtype)

            
#     return data

def impute_em(df, max_iter=3000, eps=1e-08):
    '''(pd.DataFrame, int, number) -> pd.DataFrame
    
    Precondition: max_iter >= 1 and eps > 0
    
    Return the imputed DataFrame that is mutated from df using the EM algorithm.
    '''
    
    # Handle continuous and other features
    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns
    
    # Convert the DataFrame to a numpy array
    X = df.to_numpy()
    
    nr, nc = X.shape
    C = np.isnan(X) == False
    
    # Collect M_i and O_i's
    one_to_nc = np.arange(1, nc + 1, step=1)
    M = one_to_nc * (C == False) - 1
    O = one_to_nc * C - 1
    
    # Generate Mu_0 and Sigma_0
    Mu = np.nanmean(X, axis=0)
    observed_rows = np.where(np.isnan(sum(X.T)) == False)[0]
    S = np.cov(X[observed_rows, ].T)
    if np.isnan(S).any():
        S = np.diag(np.nanvar(X, axis=0))
    
    # Start updating
    Mu_tilde, S_tilde = {}, {}
    X_tilde = X.copy()
    no_conv = True
    iteration = 0
    while no_conv and iteration < max_iter:
        for i in range(nr):
            S_tilde[i] = np.zeros(nc ** 2).reshape(nc, nc)
            if set(O[i, ]) != set(one_to_nc - 1): # missing component exists
                M_i, O_i = M[i, ][M[i, ] != -1], O[i, ][O[i, ] != -1]
                S_MM = S[np.ix_(M_i, M_i)]
                S_MO = S[np.ix_(M_i, O_i)]
                S_OM = S_MO.T
                S_OO = S[np.ix_(O_i, O_i)]
                Mu_tilde[i] = Mu[np.ix_(M_i)] +\
                    S_MO @ np.linalg.inv(S_OO) @\
                    (X_tilde[i, O_i] - Mu[np.ix_(O_i)])
                X_tilde[i, M_i] = Mu_tilde[i]
                S_MM_O = S_MM - S_MO @ np.linalg.inv(S_OO) @ S_OM
                S_tilde[i][np.ix_(M_i, M_i)] = S_MM_O
        Mu_new = np.mean(X_tilde, axis=0)
        S_new = np.cov(X_tilde.T, bias=1) +\
            reduce(np.add, S_tilde.values()) / nr
        no_conv =\
            np.linalg.norm(Mu - Mu_new) >= eps or\
            np.linalg.norm(S - S_new, ord=2) >= eps
        Mu = Mu_new
        S = S_new
        iteration += 1
    
    # Convert the imputed array back to DataFrame
    imputed_df = pd.DataFrame(X_tilde, columns=df.columns, dtype=float)
    imputed_df.index = df.index
    
    # Handle other features
    for col in other_features:
        imputed_df[col] = imputed_df[col].round().astype(df[col].dtype)
    
    return imputed_df