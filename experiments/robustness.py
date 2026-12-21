"""Check future-label invariance and replay the shut-in gating ablation."""
import argparse
import random

import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, read, save
from crsc.evaluation import check
from crsc.replay import run
from crsc.streams import prepare
from experiments.primary import primary_runs


def change(s,cutoff,amount,shuffle=None):
    engine=s['engine'].copy()
    actual=s['actual'].copy()
    if s['dataset']=='Volve':
        obs=engine['observed'].copy()
        eligible=(engine['full_issue']>=cutoff)&np.isfinite(obs)
        if shuffle is not None:
            values=obs[eligible].tolist()
            random.Random(int(shuffle)).shuffle(values)
            obs[eligible]=values
        else:
            obs[eligible]+=amount
        engine['observed']=obs
        actual=obs[np.searchsorted(engine['full_issue'],s['target'])]
    else:
        ids=s['target']>=cutoff
        actual[ids]=np.minimum(actual[ids]+amount,s['upper'])
    return prepare(dict(s,engine=engine,actual=actual))


def future_labels():
    cuts=read(CONFIG/'label_perturbations.csv')
    fixed,adaptive=[],[]
    for s,spec,prior,out in primary_runs():
        oil=s['dataset']=='Volve'
        if oil:
            target=s['target'][s['score']]
            boundaries=target[[0,len(target)//2,-2]]
        else:
            boundaries=[s['issue'][int(len(s['issue'])*frac)] for frac in (.25,.5,.75)]
        for t in boundaries:
            altered=change(s,t,.25*s['scale'])
            result=run(altered,spec['method'],spec,prior)
            prefix=s['issue']<t
            for name in ['prediction','weight']:
                np.testing.assert_array_equal(out[name][prefix],result[name][prefix])
            adaptive.append(dict(id=s['id'],cutoff=t,unchanged=True))
        for c in cuts[cuts.id==s['id']].itertuples():
            t=pd.Timestamp(c.cutoff_arrival_time).value
            for mode,amount,seed in [('shift_up',2*c.sd_population,None),
                                     ('shift_down',-2*c.sd_population,None),
                                     ('shuffle',0,c.shuffle_seed)]:
                altered=change(s,t,amount,seed)
                result=run(altered,spec['method'],spec,prior)
                diff=abs(result['shadow'][:,-1]-out['shadow'][:,-1])
                early=s['issue']<t
                fixed.append(dict(unit_id=s['id'],cutoff_arrival_time=c.cutoff_arrival_time,
                                  mutation=mode,early_max_abs_difference=diff[early].max(),
                                  late_max_abs_difference=diff[~early].max()))
    if len(fixed)!=1620 or len(adaptive)!=702:
        raise ValueError('Incomplete perturbation set')
    frame=pd.DataFrame(fixed)
    check(frame,read(RESULTS/'diagnostics/future_labels.csv'),['unit_id','cutoff_arrival_time','mutation'],
          ['early_max_abs_difference','late_max_abs_difference'])
    save(frame,'fixed_future_labels.csv')
    save(pd.DataFrame(adaptive),'adaptive_future_labels.csv')
    print('Checked 1,620 fixed-strength and 702 adaptive perturbations.')


def gating():
    rows=[]
    flags={}
    curves=[]
    for ungated in (False,True):
        for s,_,_,out in primary_runs(ungated):
            if s['case'] not in ('oil_transformer_1','oil_transformer_7'):
                continue
            closed=flags.setdefault(s['id'],s['closed'])
            branch='none' if ungated else 'origin_state'
            scored=s['score']
            curves.append(pd.DataFrame(dict(id=s['id'],gate=branch,well=s['site'],horizon=s['horizon'],
                                             target=s['target'][scored],actual=s['actual'][scored],
                                             prediction=out['prediction'][scored],closed=closed[scored])))
            for scope,mask in [('full_score',scored),('known_closed_at_issue',scored & closed)]:
                err=(s['actual']-out['prediction'])[mask]
                rows.append(dict(gate=branch,well=s['site'],horizon=s['horizon'],seed=s['seed'],scope=scope,
                                 n=len(err),H60_RMSE=np.sqrt(np.mean(err**2)) if len(err) else np.nan,
                                 H60_MAE=abs(err).mean() if len(err) else np.nan,
                                 positive_H60_predictions=(out['prediction'][mask]>1e-9).sum()))
    frame=pd.DataFrame(rows)
    check(frame,read(RESULTS/'diagnostics/gating.csv'),['gate','well','horizon','seed','scope'],
          ['n','H60_RMSE','H60_MAE','positive_H60_predictions'])
    save(frame,'gating.csv')
    save(pd.concat(curves,ignore_index=True),'gating_curves.csv')
    print('Checked all gate, horizon, well, seed and scoring combinations.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gating',action='store_true')
    if parser.parse_args().gating:
        gating()
    else:
        future_labels()
