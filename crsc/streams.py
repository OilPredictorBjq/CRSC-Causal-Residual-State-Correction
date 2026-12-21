"""Prepare residual streams for the Table 5 comparisons."""
import numpy as np

W = np.array([0., .25, .5, .75, 1.])
DAY = 86400 * 10**9
TEN_MIN = 600 * 10**9


def prepare(s):
    s = dict(s)
    e = s['engine']
    if s['dataset'] == 'Volve':
        h = e['h']
        ix = np.arange(h, len(e['bar']))
        valid = np.isfinite(e['observed'][ix]) & np.isfinite(e['bar'][ix-h])
        ix = ix[valid]
        s['event_time'] = e['full_issue'][ix]
        s['event_y'] = e['observed'][ix]
        s['event_residual'] = (e['observed'][ix] - e['bar'][ix-h]) / s['scale']
        s['step'] = DAY
        s['clock_start'] = int(e['full_issue'][0])
        s['first_q'] = int(e['full_issue'][0]) + DAY
    else:
        s['event_time'] = s['target'].copy()
        s['event_y'] = s['actual'].copy()
        s['event_residual'] = (s['actual'] - s['reference']) / s['scale']
        s['step'] = TEN_MIN
        s['clock_start'] = int(s['issue'][0])
        s['first_q'] = int(s['target'][0])
    lookup = {int(t): i for i, t in enumerate(s['target'])}
    s['event_row'] = np.array([lookup.get(int(t), -1) for t in s['event_time']])
    ok = s['event_row'] >= 0
    assert np.allclose(s['event_y'][ok], s['actual'][s['event_row'][ok]], atol=1e-9)
    assert np.all(np.diff(s['issue']) > 0)
    assert np.all(np.diff(s['event_time']) > 0)
    s['uid'] = ('oil_' if s['dataset'] == 'Volve' else 'wind_') + s['id']
    return s
