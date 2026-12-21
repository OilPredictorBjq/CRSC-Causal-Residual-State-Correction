"""Residual estimator comparisons and delayed or missing feedback."""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, estimator, read, save, settings, streams
from crsc.evaluation import check
from crsc.replay import initial_prior, metrics, run

METHODS = {'Identity':'identity', 'EWMA':'ewma', 'KF':'residual_kf',
           'Ridge':'frozen_ridge', 'Rolling Ridge':'rolling_ridge', 'MLP':'mlp'}
REF = RESULTS / 'comparisons'


def statistical_history(rules):
    history = defaultdict(list)
    for s in streams('development',comparison=True):
        for method, parameter in rules[s['dataset'],s['model']].items():
            out = run(s,method,parameter)
            history[s['key'],method].append((s,{'shadow':out['shadow']}))
    return history


def cases(disturb=False):
    filters = settings(CONFIG/'comparison_filters.json')
    rules = {(c['dataset'],c['model']):{k:c[k] for k in ('KF','EWMA')} for c in filters}
    history = statistical_history(rules)
    risks = {(r['dataset'],r['model'],r['site'],r['seed'],r['method']):r
             for r in settings(CONFIG/'learner_initial_risks.json')}
    for s in streams(comparison=True):
        key = s['dataset'],s['model']
        if disturb and key not in [('Volve','transformer'),('Hill of Towie','lstm')]:
            continue
        for method in METHODS:
            kwargs = {}
            if method in ('KF','EWMA'):
                kwargs['parameter'] = rules[key][method]
                kwargs['prior'],_ = initial_prior(s,history[s['key'],method])
            elif method!='Identity':
                if disturb:
                    continue
                risk = risks[(*key,s['site'],s['seed'],method)]
                if risk['latest_prior_target'] > s['issue'][0]:
                    raise ValueError('Initial risk includes a future label')
                kwargs['prior'] = risk['initial_risk']
                kwargs['learner'] = estimator(s,method)
            yield s,method,kwargs


def conditions(s):
    for d in (0,1,3,7 if s['dataset']=='Volve' else 6):
        yield 'delay',d,0.,0
    yield 'missing',0,0.,0
    for rate in (.1,.3,.5):
        for seed in range(4101,4106):
            yield 'missing',0,rate,seed


def replay(disturb):
    for s,method,kwargs in cases(disturb):
        for condition,d,rate,seed in (conditions(s) if disturb else [('standard',0,0.,0)]):
            out=run(s,method,delay=d,rate=rate,mask_seed=seed,**kwargs)
            for mode,forecast in [('adaptive',out['prediction']),('fixed',out['shadow'][:,-1])]:
                if method=='Identity' and mode=='fixed':
                    continue
                row = dict(id=s['id'],dataset=s['dataset'],model=s['model'],method=method,
                           mode=mode,**metrics(s,forecast),**{'base_'+k:v for k,v in
                           metrics(s,out['shadow'][:,0]).items() if k!='n'})
                if disturb:
                    row.update(condition=condition,delay_steps=d,missing_rate=rate,mask_seed=seed,
                               retained_fraction=out['retained_events']/max(1,out['active_events']))
                yield row


def table5(df):
    ref = read(RESULTS/'table5.csv')
    means = df.groupby(['dataset','model','mode','method'])[['RMSE','MAE']].mean()
    data=[]
    for row in ref.itertuples(index=False):
        x = dict(dataset=row.dataset,baseline_forecaster=row.baseline_forecaster,
                 strength=row.strength,metric=row.metric)
        for method,col in METHODS.items():
            mode='adaptive' if method=='Identity' else row.strength
            x[col]=means.loc[(row.dataset,row.baseline_forecaster,mode,method),row.metric]
            np.testing.assert_allclose(x[col],getattr(row,col),atol=.00050001,rtol=0,err_msg=str(x))
        data.append(x)
    save(pd.DataFrame(data),'table5.csv')
    print('Matched all 72 Table 5 entries at reported precision.')


def by_mask(df):
    index=['dataset','model','method','mode','condition','delay_steps','missing_rate','mask_seed']
    out=df.groupby(index,as_index=False)[['RMSE','MAE','base_RMSE','base_MAE']].mean()
    for col in ['RMSE','MAE']:
        out[col+'_gain_pct']=100*(1-out[col]/out['base_'+col])
    check(out,read(REF/'B_by_mask.csv'),index,['RMSE','MAE','RMSE_gain_pct','MAE_gain_pct'])
    save(out,'feedback_masks.csv')
    save(out.groupby(index[:-1],as_index=False)[['RMSE_gain_pct','MAE_gain_pct']].mean(),
         'feedback_conditions.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feedback',action='store_true',help='Replay the delay/missingness study')
    parser.add_argument('--summaries',action='store_true',help='Aggregate saved unit scores only')
    args=parser.parse_args()
    name='B_units.csv' if args.feedback else 'A_units.csv'
    df=read(REF/name)
    if not args.summaries:
        rebuilt=pd.DataFrame(replay(args.feedback))
        keys=['id','method','mode']
        columns=['n','RMSE','MAE','base_RMSE','base_MAE']
        if args.feedback:
            keys+=['condition','delay_steps','missing_rate','mask_seed']
            columns+=['retained_fraction']
        check(rebuilt,df,keys,columns)
        print('Matched',len(rebuilt),'unit-level results.')
        df=rebuilt
        save(df,name)
    if args.feedback:
        by_mask(df)
    else:
        table5(df)
        save(df.groupby(['dataset','model','method','mode'],as_index=False)[['RMSE','MAE']].mean(),
             'estimator_scores.csv')


if __name__=='__main__':
    main()
