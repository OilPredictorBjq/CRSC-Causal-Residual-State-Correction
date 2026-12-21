"""Recompute unit-level scores and equal-weight case aggregates."""
import pandas as pd

from crsc.archive import RESULTS, read, save, streams
from crsc.evaluation import CASE, METRICS, check, scores


def main():
    rows=[]
    for s in streams():
        mask=s['score']
        for target in (['actual','raw_actual'] if 'raw_actual' in s else ['actual']):
            for output in ('base','fixed','adaptive'):
                row={k:s[k] for k in CASE+['site','seed','id']}
                rows.append(dict(**row, n=mask.sum(), output=output, target=target,
                                 **scores(s[target][mask],s[output][mask])))
    units=pd.DataFrame(rows)
    cases=units.groupby(CASE+['output','target'],as_index=False)[METRICS].mean()
    for df, keys, name in [(units,['id'],'unit'), (cases,CASE,'case')]:
        gold=read(RESULTS / f'{name}_metrics.csv')
        for output,prefix in [('base','base'),('fixed','original'),('adaptive','calibrated')]:
            one=df[(df.output==output)&(df.target=='actual')]
            compare=gold.rename(columns={f'{prefix}_{col}':col for col in ('RMSE','MAE')})
            check(one,compare,keys,['RMSE','MAE']+(['n'] if name=='unit' else []))
    save(units,'unit_scores.csv')
    save(cases,'case_scores.csv')
    wide=cases.pivot(index=CASE+['target'],columns='output',values=['RMSE','MAE'])
    for metric in ['RMSE','MAE']:
        gain=100*(1-wide[metric]['adaptive']/wide[metric]['base'])
        print(metric, 'mean relative reduction (%)')
        print(gain.groupby(['dataset','target']).mean().round(3).to_string())
    print('Checked archived RMSE and MAE for all 234 units and 15 cases.')


if __name__=='__main__':
    main()
