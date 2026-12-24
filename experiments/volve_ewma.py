"""Replay the fixed-strength Volve KF/EWMA comparison at all three horizons."""
import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, read, save, settings, streams
from crsc.evaluation import check
from crsc.replay import metrics, run

REF = RESULTS / 'comparisons'
CASE = ['dataset', 'model', 'horizon']
SCORES = ['base_RMSE', 'base_MAE', 'kf_RMSE', 'kf_MAE', 'ewma_RMSE', 'ewma_MAE']


def fixed_ewma(s, alpha):
    """Use strength one, not the adaptively selected prediction."""
    return run(s, 'EWMA', {'alpha': alpha})['shadow'][:, -1]


def validate_inputs(parameters, reference):
    metadata = read(CONFIG / 'streams.csv')
    metadata = metadata[(metadata.dataset == 'Volve') & (metadata.phase == 'evaluation')]
    expected = {f'oil_{model}_{h}' for model in ('transformer', 'lstm', 'xgboost') for h in (1, 7, 14)}
    if set(parameters) != expected or set(metadata['case']) != expected:
        raise ValueError('Expected all nine Volve model-horizon configurations.')
    for value in parameters.values():
        if set(value) != {'alpha'} or not 0 < value['alpha'] <= 1:
            raise ValueError('Each EWMA configuration must contain one valid alpha.')
    columns = ['id', *CASE, 'site', 'seed']
    pd.testing.assert_frame_equal(
        reference[columns].set_index('id', verify_integrity=True).sort_index(),
        metadata[columns].set_index('id', verify_integrity=True).sort_index(),
        check_dtype=False)
    counts = reference.groupby(CASE).size()
    if len(reference) != 180 or len(counts) != 9 or not counts.eq(20).all():
        raise ValueError('Expected 20 well-seed units in each of nine cases.')
    if not np.isfinite(reference[['n', *SCORES]].to_numpy()).all() or not reference.n.gt(0).all():
        raise ValueError('Reference scores must be finite with positive sample counts.')
    for item in settings(CONFIG / 'comparison_filters.json'):
        if item['dataset'] == 'Volve':
            if parameters[f"oil_{item['model']}_7"] != item['EWMA']:
                raise ValueError('Seven-day EWMA must match the existing comparison.')


def summarize(units):
    """Average unit metrics with equal weights, not pooled observations."""
    grouped = units.groupby(CASE, as_index=False)
    summary = grouped[SCORES].mean()
    summary = summary.merge(grouped.size().rename(columns={'size': 'units'}), on=CASE, validate='one_to_one')
    for metric in ('RMSE', 'MAE'):
        summary['ewma_minus_kf_' + metric] = summary['ewma_' + metric] - summary['kf_' + metric]
    summary['kf_lower_RMSE'] = summary.kf_RMSE < summary.ewma_RMSE
    return summary


def validate_claims(summary):
    expected = {(m, h) for m in ('transformer', 'lstm', 'xgboost') for h in (1, 7, 14)}
    if len(summary) != 9 or set(zip(summary.model, summary.horizon)) != expected:
        raise ValueError('The claim check requires exactly nine model-horizon cases.')
    if int(summary.kf_lower_RMSE.sum()) != 7:
        raise ValueError('The retained results must reproduce the reported 7/9 ordering.')
    gaps = {}
    for model, rounded in [('transformer', '5.05'), ('lstm', '3.90')]:
        gap = float(summary.loc[(summary.model == model) & (summary.horizon == 14), 'ewma_minus_kf_RMSE'].item())
        if f'{gap:.2f}' != rounded:
            raise ValueError(f'{model}: 14-day RMSE difference does not round to {rounded}.')
        gaps[model] = gap
    return gaps


def replay(parameters):
    kf = settings(CONFIG / 'corrections.json')
    units, predictions = [], []
    for s in streams():
        if s['dataset'] != 'Volve':
            continue
        ewma = fixed_ewma(s, parameters[s['case']]['alpha'])
        out = run(s, 'KF', kf[s['case']])
        np.testing.assert_allclose(out['shadow'][:, 0], s['base'], rtol=0, atol=1e-7)
        np.testing.assert_allclose(out['shadow'][:, -1], s['fixed'], rtol=0, atol=1e-7)
        row = {key: s[key] for key in ['id', *CASE, 'site', 'seed']}
        row['n'] = int(s['score'].sum())
        for method, forecast in [('base', out['shadow'][:, 0]), ('kf', out['shadow'][:, -1]), ('ewma', ewma)]:
            score = metrics(s, forecast)
            row.update({method + '_' + m: score[m] for m in ('RMSE', 'MAE')})
        units.append(row)
        if s['horizon'] in (1, 14):
            mask = s['score']
            predictions.append(pd.DataFrame(dict(id=s['id'], issue=s['issue'][mask], target=s['target'][mask], ewma=ewma[mask])))
    return pd.DataFrame(units), pd.concat(predictions, ignore_index=True)


def main():
    parameters = settings(CONFIG / 'volve_ewma.json')
    reference = read(REF / 'volve_ewma_units.csv')
    validate_inputs(parameters, reference)
    units, predictions = replay(parameters)
    check(units, reference, ['id', *CASE, 'site', 'seed'], ['n', *SCORES])
    trajectory_reference = read(REF / 'volve_ewma_predictions.csv.gz')
    expected_ids = set(reference.loc[reference.horizon.isin([1, 14]), 'id'])
    if len(trajectory_reference) != 24120 or set(trajectory_reference.id) != expected_ids:
        raise ValueError('Expected 24,120 scored forecasts for the 120 added EWMA units.')
    check(predictions, trajectory_reference, ['id', 'issue', 'target'], ['ewma'])
    left = predictions.set_index(['id', 'issue', 'target']).sort_index().ewma
    right = trajectory_reference.set_index(['id', 'issue', 'target']).sort_index().ewma
    max_difference = float(np.abs(left - right).max())
    summary = summarize(units)
    check(summary, read(REF / 'volve_ewma_cases.csv'), CASE,
          [*SCORES, 'units', 'ewma_minus_kf_RMSE', 'ewma_minus_kf_MAE'])
    gaps = validate_claims(summary)
    save(units, 'volve_ewma_units.csv')
    save(summary, 'volve_ewma_cases.csv')
    save(pd.DataFrame([dict(units=len(units), cases=len(summary), kf_lower_rmse_cases=int(summary.kf_lower_RMSE.sum()),
                           checked_ewma_forecasts=len(predictions), max_abs_ewma_prediction_difference=max_difference,
                           transformer_14_day_rmse_gap=gaps['transformer'], lstm_14_day_rmse_gap=gaps['lstm'])]),
         'volve_ewma_checks.csv')
    print(f'Matched {len(units)} Volve unit results and {len(predictions):,} scored EWMA predictions.')
    print(f'Maximum absolute EWMA trajectory difference: {max_difference:.3g}.')
    print('Fixed KF has lower macro RMSE in 7/9 cases; 14-day EWMA minus KF gaps: Transformer 5.05, LSTM 3.90.')
    print('This check establishes numerical ordering, not statistical significance.')


if __name__ == '__main__':
    main()
