"""Causal replay of residual estimators and archived candidate losses."""
import hashlib
import time
from collections import deque

import numpy as np

from .streams import W


def project(s, correction):
    pred = np.maximum(s['reference'][:, None] + correction[:, None] * W, 0.)
    if np.isfinite(s['upper']):
        pred = np.minimum(pred, s['upper'])
    pred[s['closed']] = 0.
    return pred


def metrics(s, pred, mask=None):
    mask = s['score'] if mask is None else mask
    e = s['actual'][mask] - pred[mask]
    return dict(n=int(mask.sum()), RMSE=float(np.sqrt(np.mean(e*e))), MAE=float(np.mean(np.abs(e))))


def features(s, length):
    x = np.zeros((len(s['issue']), length))
    n = np.searchsorted(s['event_time'], s['issue'], side='right')
    for i, end in enumerate(n):
        z = s['event_residual'][max(0, end-length):end][::-1]
        x[i, :len(z)] = z
    return x


def perturb(s, delay=0, rate=0., mask_seed=0):
    arrival = s['event_time'].copy()
    retained = np.ones(len(arrival), bool)
    start = int(s['issue'][s['score']][0])
    active = arrival >= start
    arrival[active] += int(delay) * s['step']
    if rate:
        for i in np.flatnonzero(active):
            key = f"{s['dataset']}|{s['site']}|{s['event_time'][i]}|{mask_seed}"
            uniform = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), 'big') / 2**64
            retained[i] = uniform >= rate
    return arrival, retained, active


def run(s, method, parameter=None, prior=None, learner=None, delay=0, rate=0., mask_seed=0):
    start_time = time.perf_counter()
    parameter = parameter or {}
    arrival, retained, active = perturb(s, delay, rate, mask_seed)
    n = len(s['issue'])
    shadow = np.zeros((n, 5))
    prediction = np.empty(n)
    weight = np.empty(n)
    correction = np.empty(n)
    latest = np.full(n, -1, np.int64)
    risk = np.zeros(5) if prior is None else np.array(prior, float).copy()
    risk[0] = 0.
    decay = 2**(-1/60)
    state, variance, cursor = 0., 1., 0
    clock = int(s['clock_start'])
    last = -1
    history = deque(maxlen=learner['length'] if learner is not None else 1)
    xs = np.zeros((n, learner['length'])) if learner is not None else None
    if method == 'Rolling Ridge':
        from .learners import OnlineRidge
        rolling = OnlineRidge(learner)
    else:
        rolling = None
    q = parameter.get('q', 0.)
    consumed = 0
    for i, issue in enumerate(s['issue']):
        # Propagate the calendar even when no observation or forecast is valid.
        while clock <= issue:
            if method == 'KF' and clock >= s['first_q']:
                variance += q
            while cursor < len(arrival) and arrival[cursor] <= clock:
                j = int(s['event_row'][cursor])
                if retained[cursor]:
                    z = s['event_residual'][cursor]
                    if method == 'KF':
                        r = parameter['r']
                        gain = variance / (variance+r)
                        state += gain*(z-state)
                        if s['dataset'] == 'Volve':
                            variance = (1-gain)**2*variance + gain*gain*r
                        else:
                            variance *= 1-gain
                    elif method == 'EWMA':
                        a = parameter['alpha']
                        state = a*z + (1-a)*state
                    if learner is not None:
                        history.appendleft(z)
                    if j >= 0:
                        assert j < i and s['target'][j] <= clock
                        e = s['event_y'][cursor] - shadow[j]
                        diff = (e*e - e[0]*e[0])/(s['scale']**2)
                        risk = decay*risk + (1-decay)*diff
                        risk[0] = 0.
                        if rolling is not None and s['issue'][j] >= learner.get('activate_at', -1):
                            rolling.add(xs[j], z)
                    last = int(arrival[cursor])
                    consumed += 1
                cursor += 1
            clock += s['step']
        if learner is not None:
            xs[i, :len(history)] = history
            if issue < learner.get('activate_at', -1):
                state = 0.
            else:
                state = rolling.predict(xs[i]) if rolling is not None else predict_one(learner, xs[i])
        correction[i] = state*s['scale'] if method != 'Identity' else 0.
        a = np.maximum(s['reference'][i] + W*correction[i], 0.)
        if np.isfinite(s['upper']):
            a = np.minimum(a, s['upper'])
        if s['closed'][i]:
            a[:] = 0.
        shadow[i] = a
        k = int(np.flatnonzero(risk <= risk.min()+1e-12)[0])
        prediction[i], weight[i], latest[i] = a[k], W[k], last
    elapsed = time.perf_counter() - start_time
    assert np.all((latest < 0) | (latest <= s['issue']))
    assert np.isfinite(prediction).all() and np.all(prediction >= 0)
    return dict(shadow=shadow, prediction=prediction, weight=weight, correction=correction, latest=latest, seconds=elapsed, events_used=consumed, active_events=int(active.sum()), retained_events=int((active & retained).sum()), arrival=arrival, retained=retained, online_refit_seconds=0. if rolling is None else rolling.fit_seconds, online_refits=0 if rolling is None else rolling.refits)


def predict_one(model, x):
    a = (x-model['x_mean'])/model['x_scale']
    if model['kind'] == 'Ridge':
        y = a @ model['coef'] + model['intercept']
    else:
        for i, (w, b) in enumerate(zip(model['coefs'], model['intercepts'])):
            a = a @ w + b
            if i+1 < len(model['coefs']):
                a = np.maximum(a, 0.)
        y = float(a[0])
    return float(y*model['y_scale'] + model['y_mean'])


def initial_prior(s, development):
    values = []
    latest = -1
    count = 0
    for old, result in development:
        if old['key'] != s['key']:
            continue
        if s['phase'] == 'development' and old['fold'] >= s['fold']:
            continue
        mask = old['score'] & np.isfinite(old['actual']) & (old['target'] <= s['issue'][0])
        if not mask.any():
            continue
        err = old['actual'][mask, None] - result['shadow'][mask]
        diff = (err*err-err[:, :1]**2)/old['scale']**2
        values.append(diff.mean(axis=0))
        count += int(mask.sum())
        latest = max(latest, int(old['target'][mask].max()))
    return (np.mean(values, axis=0) if values else np.zeros(5)), dict(prior_units=len(values), prior_records=count, latest_prior_target=latest)
