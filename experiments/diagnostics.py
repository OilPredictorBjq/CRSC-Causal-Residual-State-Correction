"""Error structure, innovation consistency and paired wind-power intervals."""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from crsc.archive import RESULTS, read, save, streams
from crsc.evaluation import check


def bootstrap(values, rng, sync=False):
    m,units,n=values.shape
    reps,block=3000,6
    blocks=int(np.ceil(n/block))
    draws=np.empty((m,reps))
    for off in range(0,reps,32):
        size=min(32,reps-off)
        shape=(size,1 if sync else units,blocks)
        starts=rng.integers(0,n,size=shape)
        idx=(starts[...,None]+np.arange(block)).reshape(*shape[:2],-1)[...,:n]%n
        if sync:
            idx=np.broadcast_to(idx,(size,units,n))
        for j in range(m):
            batch=np.broadcast_to(values[j],(size,units,n))
            sample=np.take_along_axis(batch,idx,axis=2)
            draws[j,off:off+size]=sample.mean(axis=2).mean(axis=1)
    return np.quantile(draws,[.025,.975],axis=1).T


def intervals():
    rng=np.random.default_rng(20261002)
    sync=np.random.default_rng(20261002)
    wind=[s for s in streams() if s['dataset']=='Hill of Towie']
    rows=[]
    for model in ('lstm','transformer','xgboost'):
        for h in (1,6):
            group=[s for s in wind if s['model']==model and s['horizon']==h]
            paired=[]
            for s in sorted(group,key=lambda x:(x['site'],x['seed'])):
                np.testing.assert_array_equal(s['target'],group[0]['target'])
                base=s['actual']-s['base']
                adaptive=s['actual']-s['adaptive']
                paired.append(np.stack([abs(adaptive)-abs(base),adaptive**2-base**2]))
            values=np.stack(paired,axis=1)
            if np.any(values):
                ci=bootstrap(values,rng)
                coupled=bootstrap(values,sync,True)
            else:
                ci=coupled=np.zeros((2,2))
            for j,metric in enumerate(('MAE','MSE')):
                rows.append(dict(model=model,horizon=h,metric=metric,mean_difference=values[j].mean(),
                                 ci95_low=ci[j,0],ci95_high=ci[j,1],
                                 sync_ci95_low=coupled[j,0],sync_ci95_high=coupled[j,1]))
    df=pd.DataFrame(rows)
    check(df,read(RESULTS/'diagnostics/wind_intervals.csv'),['model','horizon','metric'],
          ['mean_difference','ci95_low','ci95_high','sync_ci95_low','sync_ci95_high'])
    save(df,'paired_intervals.csv')
    print('Verified paired intervals for six wind cases.')


def innovations(s,q,r):
    x,p=0.,1.
    previous=s['clock_start']
    nis=[]
    for t,z,j in zip(s['event_time'],s['event_residual'],s['event_row']):
        p+=q*((t-previous)//s['step'])
        previous=t
        gain=p/(p+r)
        if j>=0 and s['score'][j]:
            nis.append((z-x)**2/(p+r))
        x+=gain*(z-x)
        p=(1-gain)**2*p+gain**2*r
    return np.mean(nis)


def errors():
    rows,nis=[],[]
    for phase in ['development','evaluation']:
        for s in streams(phase,comparison=True):
            if s['case']!='oil_transformer_7':
                continue
            for selection,q,r in [('RMSE',10**-1.5,10**2.5),('NLL',.01,1e-12)]:
                nis.append(dict(phase='Test' if phase=='evaluation' else 'Validation',
                                selection=selection,nis=innovations(s,q,r)))
            if phase!='evaluation':
                continue
            for name in ('base','adaptive'):
                e=(s['actual']-s[name])[s['score']]
                ac=acf(e,nlags=10,fft=False)
                p=acorr_ljungbox(e,lags=[10],return_df=True).lb_pvalue.iloc[0]
                rows.append(dict(site=s['site'],seed=s['seed'],output=name,mean=e.mean(),
                                 sd=e.std(ddof=1),bias_squared=e.mean()**2,variance=e.var(),
                                 ljung_box_p=p,**{f'acf{i}':ac[i] for i in range(1,11)}))
    df=pd.DataFrame(nis).groupby(['selection','phase'],as_index=False).mean()
    check(df,read(RESULTS/'diagnostics/nis.csv'),['selection','phase'],['nis'],tol=1e-10)
    save(df,'nis.csv')
    save(pd.DataFrame(rows),'errors.csv')
    print(df.to_string(index=False))


if __name__=='__main__':
    errors()
    intervals()
