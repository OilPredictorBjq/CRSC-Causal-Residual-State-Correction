"""Portable inputs for primary and comparative experiments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .streams import prepare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
CONFIG = ROOT / 'configs'
OUTPUT = ROOT / 'outputs'


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def settings(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(frame, name):
    OUTPUT.mkdir(exist_ok=True)
    frame.to_csv(OUTPUT / name, index=False)


def streams(phase='evaluation', comparison=False, ungated=False):
    metadata = read(CONFIG / 'streams.csv').set_index('id', verify_integrity=True)
    for task in ['oil', 'wind']:
        table = read(RESULTS / 'streams' / f'{task}_{phase}.csv.gz')
        for uid, full in table.groupby('id', sort=False):
            s = metadata.loc[uid].to_dict()
            h = s['horizon']
            if comparison and h != (7 if task == 'oil' else 6):
                continue
            if ungated and not (task == 'oil' and s['model']=='transformer' and h in (1, 7)):
                continue
            if ungated:
                full = full.copy()
                full['reference'] = full.ungated
                full['closed'] = False
            s['id'] = uid
            s['key'] = (s['dataset'],s['model'],h,s['site'])
            s['upper'] = np.inf if task=='oil' else 2300.
            s['engine'] = {} if task=='wind' else dict(
                h=h, full_issue=full.issue.to_numpy(np.int64),
                bar=full.reference.to_numpy(float), observed=full.observed.to_numpy(float))
            frame = full[full.target.notna() & full.reference.notna()]
            for col in ['issue','target','score','reference','actual','closed']:
                s[col] = frame[col].to_numpy(np.int64 if col in ('issue','target') else None)
            if phase=='evaluation':
                for col in ['base','fixed','adaptive','weight','raw_actual']:
                    if col in frame:
                        s[col] = frame[col].to_numpy(float)
            yield prepare(s)


def estimator(s, method):
    kind = 'MLP' if method=='MLP' else 'Ridge'
    config = settings(RESULTS / 'selected_configurations.json')[s['dataset']][s['model']][kind]
    filename = '_'.join([s['dataset'],s['model'],s['site'],kind]).replace('/','_').replace(' ','_')
    with np.load(CONFIG / 'weights' / f'{filename}.npz', allow_pickle=False) as stored:
        model = {k: stored[k] for k in stored.files}
    model.update(kind=kind, config=config, length=config['length'])
    if kind=='MLP':
        layers = range(len(config['hidden'])+1)
        model['coefs'] = [model[f'w{i}'] for i in layers]
        model['intercepts'] = [model[f'b{i}'] for i in layers]
    if model['activate_at'] > s['issue'][0]:
        raise ValueError('Estimator activated after first forecast')
    return model
