
"""
Copied from https://github.com/eltonlaw/impyute. Removed warnings and checks which
were not properly functioning with recent numpy updates.
"""
import numpy as np
import pandas as pd

def em_impute(df, eps = 0.01):
    """ Imputes given data using expectation maximization.

    E-step: Calculates the expected complete data log likelihood ratio.
    M-step: Finds the parameters that maximize the log likelihood of the
    complete data.

    Parameters
    ----------
    data: numpy.nd.array
        Data to impute.
    eps: float
        The amount of minimum change between iterations to break, if relative change < eps, converge.
        relative change = abs(current - previous) / previous
    inplace: boolean
        If True, operate on the numpy array reference

    Returns
    -------
    numpy.nd.array
        Imputed data.

    """

    continuous_features = df.select_dtypes(include='float').columns
    other_features = df.select_dtypes(exclude='float').columns


    data = df.values.copy()
    nan_xy = np.argwhere(pd.isna(data))

    for x_i, y_i in nan_xy:
        col = data[:, int(y_i)]
        mu = col[~pd.isna(col)].mean()
        std = col[~pd.isna(col)].std()
        col[x_i] = np.random.normal(loc=mu, scale=std)
        previous, i = 1, 1
        while True:
            i += 1
            # Expectation
            mu = col[~pd.isna(col)].mean()
            std = col[~pd.isna(col)].std()
            # Maximization
            col[x_i] = np.random.normal(loc=mu, scale=std)
            # Break out of loop if likelihood doesn't change at least 10%
            # and has run at least 5 times
            delta = np.abs(col[x_i]-previous)/previous
            if i > 5 and delta < eps:
                data[x_i][y_i] = col[x_i]
                break
            data[x_i][y_i] = col[x_i]
            previous = col[x_i]


    imputed_df = pd.DataFrame(data, columns=df.columns, dtype = float)
    imputed_df.index = df.index

    for col in df.columns:
        if df[col].dtype != 'float':
            imputed_df[col] = imputed_df[col].round().astype(df[col].dtype)

            
    return imputed_df