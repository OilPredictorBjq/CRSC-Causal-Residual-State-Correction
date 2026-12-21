"""Learning-based estimators fitted to chronologically available residuals."""
import hashlib
import time
import warnings
from collections import deque

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .replay import features, predict_one

FIT_LOG = []


def seed_for(key):
    return int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:4], 'big') % (2**31-1)


def samples(streams, length, cutoff):
    xx, yy, tt = [], [], []
    for s in streams:
        m = s['score'] & (s['target'] <= cutoff) & np.isfinite(s['actual'])
        if not m.any():
            continue
        xx.append(features(s, length)[m])
        yy.append((s['actual'][m]-s['reference'][m])/s['scale'])
        tt.append(s['target'][m])
    if not xx:
        return None
    t = np.concatenate(tt)
    order = np.argsort(t, kind='stable')
    return np.concatenate(xx)[order], np.concatenate(yy)[order], t[order]


def fit(streams, kind, config, cutoff, key):
    data = samples(streams, config['length'], cutoff)
    if data is None:
        return None
    x, y, targets = data
    assert int(targets.max()) <= cutoff
    begin = time.perf_counter()
    scaler = StandardScaler().fit(x)
    target_scaler = StandardScaler().fit(y[:, None])
    z = scaler.transform(x)
    v = target_scaler.transform(y[:, None]).ravel()
    random_seed = seed_for(key)
    if kind == 'Ridge':
        estimator = Ridge(alpha=config['alpha'], solver='cholesky')
    else:
        estimator = MLPRegressor(hidden_layer_sizes=tuple(config['hidden']), activation='relu', alpha=.001,
                                 solver='adam', batch_size=min(128, len(x)), learning_rate_init=.001, max_iter=1000,
                                 early_stopping=False, tol=1e-4, n_iter_no_change=30, random_state=random_seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimator.fit(z, v)
    seconds = time.perf_counter()-begin
    model = dict(kind=kind, length=config['length'], config=config, x_mean=scaler.mean_, x_scale=scaler.scale_,
                 y_mean=float(target_scaler.mean_[0]), y_scale=float(target_scaler.scale_[0]),
                 train_x=x, train_y=y, train_target=targets, activate_at=int(cutoff), random_seed=random_seed)
    if kind == 'Ridge':
        model.update(coef=estimator.coef_, intercept=float(estimator.intercept_))
    else:
        model.update(coefs=estimator.coefs_, intercepts=estimator.intercepts_)
    probe = np.linspace(0, len(x)-1, min(13, len(x)), dtype=int)
    expected = target_scaler.inverse_transform(estimator.predict(z[probe])[:, None]).ravel()
    actual = np.array([predict_one(model, row) for row in x[probe]])
    assert np.allclose(actual, expected, atol=1e-10, rtol=1e-10)
    FIT_LOG.append(dict(key=str(key), kind=kind, config=str(config), n=len(y), first_target=str(pd.to_datetime(targets.min(), utc=True)), latest_target=str(pd.to_datetime(targets.max(), utc=True)), cutoff=str(pd.to_datetime(cutoff, utc=True)), random_seed=random_seed, seconds=seconds, iterations=int(getattr(estimator, 'n_iter_', 0) or 0), warnings=' | '.join(str(w.message) for w in caught)))
    return model


class OnlineRidge:
    def __init__(self, model):
        self.model = dict(model)
        self.x = deque(model['train_x'][-500:].copy(), maxlen=500)
        self.y = deque(model['train_y'][-500:].copy(), maxlen=500)
        self.arrivals = 0
        self.fit_seconds = 0.
        self.refits = 0

    def add(self, x, y):
        self.x.append(x.copy())
        self.y.append(y)
        self.arrivals += 1
        if self.arrivals % 20:
            return
        begin = time.perf_counter()
        m = self.model
        z = (np.asarray(self.x)-m['x_mean'])/m['x_scale']
        v = (np.asarray(self.y)-m['y_mean'])/m['y_scale']
        estimator = Ridge(alpha=m['config']['alpha'], solver='cholesky').fit(z, v)
        m['coef'], m['intercept'] = estimator.coef_, float(estimator.intercept_)
        self.refits += 1
        self.fit_seconds += time.perf_counter()-begin

    def predict(self, x):
        return predict_one(self.model, x)
