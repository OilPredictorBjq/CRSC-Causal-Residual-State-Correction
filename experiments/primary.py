"""Replay selected residual filters and reconstruct the direct-output controls."""
import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, read, save, settings, streams
from crsc.direct_output import causal_direct_output_kf
from crsc.evaluation import check, scores
from crsc.replay import initial_prior, run


def controls(s, result):
    h = s['horizon']
    ratio = {1:1e12, 7:.01, 14:.01}[h]
    base = result['shadow'][:,0]
    direct = causal_direct_output_kf(base,ratio)
    direct[s['closed']] = 0.
    latest = run(s,'EWMA',{'alpha':1.})['shadow'][:,-1]
    selected = s['score']
    row = dict(well=s['site'],seed=s['seed'],horizon_days=h,n=selected.sum())
    for name,pred in [('baseline',base),('direct_output_kf',direct),
                      ('latest_residual',latest),('residual_kf',result['shadow'][:,-1])]:
        row[name] = scores(s['actual'][selected],pred[selected])['RMSE']
    return row


def primary_runs(ungated=False):
    rules = settings(CONFIG / 'corrections.json')
    history = []
    for s in streams('development',ungated=ungated):
        spec = rules[s['case']]
        out = run(s,spec['method'],spec)
        history.append((s,{'shadow':out['shadow']}))
    for s in streams(ungated=ungated):
        prior,info = initial_prior(s,history)
        if info['latest_prior_target'] > s['issue'][0]:
            raise ValueError(s['id'])
        spec = rules[s['case']]
        out = run(s,spec['method'],spec,prior)
        yield s,spec,prior,out


def main():
    rows, table = [], []
    for s,spec,prior,out in primary_runs():
        row = {'id':s['id'],'n':int(s['score'].sum())}
        for name,values in [('base',out['shadow'][:,0]),('fixed',out['shadow'][:,-1]),
                            ('adaptive',out['prediction']),('weight',out['weight'])]:
            np.testing.assert_allclose(values,s[name],rtol=0,atol=1e-7,err_msg=s['id']+' '+name)
            row[name+'_max_diff'] = np.max(np.abs(values-s[name]))
        rows.append(row)
        if s['dataset']=='Volve' and s['model']=='transformer':
            table.append(controls(s,out))
    if len(rows)!=234 or len(table)!=60:
        raise ValueError('Incomplete input streams')
    frame=pd.DataFrame(table)
    cols=['baseline','direct_output_kf','latest_residual','residual_kf']
    check(frame,read(RESULTS/'comparisons/table4_units.csv'),['well','seed','horizon_days'],cols+['n'])
    macro=frame.groupby('horizon_days')[cols].mean().reset_index()
    save(macro,'table4.csv')
    save(pd.DataFrame(rows),'replay_differences.csv')
    print('Verified baseline, fixed, adaptive and selected strength in 234 streams.')
    print(macro.round(3).to_string(index=False))


if __name__=='__main__':
    main()
