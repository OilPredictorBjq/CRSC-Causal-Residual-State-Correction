"""Metric definitions and reference-table validation helpers."""

import numpy as np
import pandas as pd

CASE = ['dataset', 'model', 'horizon']
METRICS = ['RMSE', 'MAE', 'WAPE', 'MAPE', 'P95AE']


def scores(actual, predicted):
    err = np.abs(actual - predicted)
    if not len(err) or not np.isfinite(err).all():
        raise ValueError('Missing or non-finite scored observations')
    denom = np.abs(actual).sum()
    pos = actual > 1e-6
    return dict(RMSE=np.sqrt(np.mean(err**2)), MAE=err.mean(),
                WAPE=100*err.sum()/denom if denom>1e-12 else np.nan,
                MAPE=100*np.mean(err[pos]/actual[pos]) if pos.any() else np.nan,
                P95AE=np.quantile(err,.95))


def check(df, reference, keys, columns, tol=1e-7):
    left = df.set_index(keys, verify_integrity=True).sort_index()
    right = reference.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index,right.index,exact=False)
    for column in columns:
        np.testing.assert_allclose(left[column], right[column], rtol=0, atol=tol, err_msg=column)
