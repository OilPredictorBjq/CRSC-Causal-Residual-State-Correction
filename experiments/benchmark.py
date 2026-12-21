"""Summarize archived timings or repeat the sequential correction benchmark."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

from crsc.archive import RESULTS, read, save
from crsc.replay import run
from experiments.comparisons import cases


def measure():
    selected={}
    for s,method,kwargs in cases():
        key=(s['dataset'],s['model'],method)
        index=(s['site'],s['seed'])
        if key not in selected or index<selected[key][0]:
            selected[key]=(index,s,kwargs)
    for (dataset,model,method),((site,seed),s,kwargs) in sorted(selected.items()):
        run(s,method,**kwargs)
        for rep in range(1,6):
            out=run(s,method,**kwargs)
            yield dict(dataset=dataset,model=model,method=method,site=site,seed=seed,
                       repeat=rep,ms_per_origin=out['seconds']*1000/len(s['issue']),
                       online_refits=out['online_refits'],online_refit_seconds=out['online_refit_seconds'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measure',action='store_true')
    if parser.parse_args().measure:
        with threadpool_limits(limits=1):
            df=pd.DataFrame(measure())
        save(df,'local_timings.csv')
        name='local_medians.csv'
    else:
        df=read(RESULTS/'runtime/runtime_repeats.csv')
        name='runtime_medians.csv'
    summary=df.groupby(['dataset','model','method'],as_index=False).ms_per_origin.median()
    save(summary,name)
    print(summary.round(4).to_string(index=False))
