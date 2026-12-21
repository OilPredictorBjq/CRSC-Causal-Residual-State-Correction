"""Fit final forecasters from provider files using the selected training budgets."""
import argparse
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import preprocessing as prep
from .archive import CONFIG, ROOT, OUTPUT, settings, streams
from .replay import run, initial_prior
from .streams import prepare

TURBINES = {2304510:'T01',2304520:'T11',2304530:'T21'}
FIELDS = {
    'tblSCTurGrid':['wtc_ActPower_mean'],
    'tblSCTurbine':['wtc_AcWindSp_mean','wtc_GenRpm_mean','wtc_MainSRpm_mean',
                    'wtc_PitcPosA_mean','wtc_PitcPosB_mean','wtc_PitcPosC_mean','wtc_NacelPos_mean'],
    'tblSCTurTemp':['wtc_AmbieTmp_mean'],
    'tblSCTurFlag':['wtc_ScInOper_timeon','wtc_ScReToOp_timeon','wtc_ScTurSto_timeon']}


def wind_panel(path):
    tables=[]
    with zipfile.ZipFile(path) as archive:
        for name,fields in FIELDS.items():
            parts=[]
            for month in (1,2,3):
                with archive.open(f'{name}_2016_{month:02d}.csv') as handle:
                    for rows in pd.read_csv(handle,usecols=['StationId','TimeStamp',*fields],chunksize=25000):
                        chunk=rows[rows.StationId.isin(TURBINES)].copy()
                        chunk['TimeStamp']=pd.to_datetime(chunk.TimeStamp,utc=True)
                        parts.append(chunk[chunk.TimeStamp.dt.month==month])
            tab=pd.concat(parts,ignore_index=True)
            tab['TimeStamp']=pd.to_datetime(tab.TimeStamp,utc=True)
            tables.append(tab.set_index(['StationId','TimeStamp'],verify_integrity=True))
    clock=pd.date_range('2016-01-01','2016-04-01',inclusive='left',freq='10min',tz='UTC')
    calendar=pd.MultiIndex.from_product([list(TURBINES),clock],names=['StationId','TimeStamp'])
    frame=pd.concat(tables,axis=1).reindex(calendar).reset_index()
    frame['Turbine']=frame.StationId.map(TURBINES)
    return frame


def arrays(s,raw):
    h=s['horizon']
    if s['dataset']=='Volve':
        end=pd.Timestamp(s['fit_end'])
        if end.value>s['issue'][0]:
            raise ValueError('Training period extends beyond the first forecast origin')
        scaler=prep.Preprocessor.fit(raw,end)
        fit_dates=raw.loc[raw.index[0]+pd.Timedelta(days=29+h):end,prep.TARGET].dropna().index
        train=prep.samples(raw,scaler,fit_dates,h,training=True)
        test=prep.samples(raw,scaler,pd.to_datetime(s['target']),h)
        train['y']=scaler.scale_target(train['actual'])-train['previous']
        np.testing.assert_allclose(scaler.span[prep.TARGET],s['scale'])
        np.testing.assert_array_equal([on is False for on in test['on']],s['closed'])
        np.testing.assert_array_equal(pd.DatetimeIndex(test['issue']).asi8,s['issue'])
        def decode(y):
            return scaler.inverse_target(test['previous']+y)
    else:
        features=[v for values in FIELDS.values() for v in values]
        features[0]='active_power_physical_view'
        reg=dict(window_steps=72,rated_power_kw=2300,features=features,
                 march_scoring_start='2016-03-01T00:10Z')
        data=prep.prepare(raw,dict(horizon=h,turbine=s['site']),reg,'march')
        train,test=data['train'],data['score']
        np.testing.assert_array_equal(test['target_times'].asi8,s['target'])
        np.testing.assert_allclose(data['scale'],s['scale'],rtol=1e-10)
        def decode(y):
            return np.clip(y*2300.,0.,2300.)
    np.testing.assert_allclose(test['actual'],s['actual'],equal_nan=True)
    return train,test,decode


def fit(s,train,test,device):
    cfg=settings(CONFIG/'forecasters.json')[s['case']]
    oil=s['dataset']=='Volve'
    random.seed(s['seed'])
    np.random.seed(s['seed'])
    if s['model']=='xgboost':
        import xgboost as xgb
        if not oil:
            cfg['n_estimators']=int(s['epochs'])
        model=xgb.XGBRegressor(**cfg,objective='reg:squarederror',tree_method='hist',
                               device=device,random_state=s['seed'],n_jobs=-1 if oil else 4)
        model.fit(train['x'].reshape(len(train['x']),-1),train['y'])
        x=test['x'].reshape(len(test['x']),-1)
        if oil:
            return model.predict(x)
        return model.get_booster().predict(xgb.DMatrix(x))
    import tensorflow as tf
    if device=='cuda' and not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('No TensorFlow GPU. Use --device cpu for a CPU run.')
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(s['seed'])
    with tf.device('/GPU:0' if device=='cuda' else '/CPU:0'):
        if not oil and s['model']=='transformer':
            model=prep.build_transformer(train['x'].shape[1:],cfg,tf)
        else:
            model=prep.build_neural(s['model'],train['x'].shape[1:],cfg,tf)
        model.fit(train['x'],train['y'],batch_size=cfg['batch_size'],
                  epochs=int(s['epochs']),shuffle=oil,verbose=0,
                  callbacks=[tf.keras.callbacks.TerminateOnNaN()])
        return np.asarray(model.predict(test['x'],batch_size=32,verbose=0),float).reshape(-1)


def correct(s,raw,history):
    reference=raw.copy()
    reference[s['closed']]=0.
    engine=s['engine'].copy()
    if s['dataset']=='Volve':
        engine['bar']=np.full(len(engine['full_issue']),np.nan)
        engine['bar'][np.searchsorted(engine['full_issue'],s['issue'])]=reference
    fresh=prepare(dict(s,reference=reference,engine=engine))
    spec=settings(CONFIG/'corrections.json')[s['case']]
    prior,_=initial_prior(fresh,history)
    out=run(fresh,spec['method'],spec,prior)
    folder=OUTPUT/'refitted'
    folder.mkdir(exist_ok=True,parents=True)
    frame=pd.DataFrame(dict(issue=s['issue'],target=s['target'],actual=s['actual'],score=s['score'],
                            reference=reference,base=out['shadow'][:,0],fixed=out['shadow'][:,-1],
                            adaptive=out['prediction'],weight=out['weight']))
    frame.to_csv(folder/(s['id']+'.csv.gz'),index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    parser.add_argument('--unit',help='Evaluation ID in configs/streams.csv; omit for all 234')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--check-inputs',action='store_true',help='Validate windows without fitting models')
    args=parser.parse_args()
    selected=[s for s in streams() if not args.unit or s['id']==args.unit]
    if not selected:
        parser.error('Unknown evaluation unit')
    history=[]
    if not args.check_inputs:
        keys={s['key'] for s in selected}
        specs=settings(CONFIG/'corrections.json')
        for old in streams('development'):
            if old['key'] in keys:
                spec=specs[old['case']]
                history.append((old,run(old,spec['method'],spec)))
    panels={}
    checked=set()
    for s in selected:
        oil=s['dataset']=='Volve'
        site=s['site'] if oil else 'wind'
        if site not in panels:
            panels[site]=(prep.load_calendar(args.raw/'Volve_production_data.xlsx',site) if oil
                          else wind_panel(args.raw/'hill_of_towie/raw/2016.zip'))
        group=(s['site'],s['horizon'],s['fit_end'] if oil else '',s['target'].tobytes(),s['scale'])
        if args.check_inputs and group in checked:
            continue
        train,test,decode=arrays(s,panels[site])
        checked.add(group)
        print(s['id'],len(train['y']),'training samples;',s['score'].sum(),'scored',flush=True)
        if not args.check_inputs:
            correct(s,decode(fit(s,train,test,args.device)),history)


if __name__=='__main__':
    main()
