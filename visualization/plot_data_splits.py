"""Figs. 2 and 3: provider series, training cutoffs and scored target dates."""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from crsc.archive import CONFIG, RESULTS, ROOT, read
from crsc.preprocessing import STEP, TARGET, fill_inputs, load_calendar
from crsc.train import wind_panel
from .plot_style import OIL_LABEL, WELLS, export, figure

HISTORY, BLUE, PURPLE = '#314f6c', '#2378b5', '#8844b4'
ORANGE, GREEN = '#ff851b', '#229139'
PERIODS = {'Final training': '#d6e2ea', 'Pre-test gap': '#ffe7d2', 'Test targets': GREEN}
CUTOFFS = {14: '#2f7d62', 7: ORANGE, 1: BLUE}
DAY = pd.Timedelta(days=1)


def scored(task, phase):
    meta = read(CONFIG / 'streams.csv')
    frame = pd.read_csv(RESULTS / 'streams' / f'{task}_{phase}.csv.gz',
                        usecols=['id', 'target', 'actual', 'score'], float_precision='round_trip')
    data = frame.loc[frame.score].merge(meta, on='id', validate='many_to_one')
    data['target'] = pd.to_datetime(data.target, unit='ns', utc=task == 'wind')
    return data


def panels():
    fig = figure(112.5)
    top = fig.add_axes([.115, .438, .856, .409])
    top.tick_params(axis='x', pad=3.5)
    inset = fig.add_axes([.625, .708, .337, .125])
    bottom = fig.add_axes([.115, .121, .856, .16])
    bottom.spines['left'].set_visible(False)
    bottom.tick_params(axis='y', length=0, pad=4)
    inset.tick_params(labelsize=7, length=2, pad=2)
    for spine in inset.spines.values():
        spine.set(visible=True, color='#a2b3c0', linewidth=.6)
    return fig, top, inset, bottom


def timeline(ax, row, start, cutoff, first, last):
    edges = [start, cutoff, first, last]
    for lo, hi, color in zip(edges, edges[1:], PERIODS.values()):
        ax.plot([lo, hi], [row, row], color=color, lw=4.3, solid_capstyle='butt')


def legends(fig, phases, horizons=False):
    handles = [Line2D([], [], color=color, lw=1.4, label=label) for label, color in phases]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .99),
               ncol=3, handlelength=1.8, columnspacing=1.3)
    keys = []
    if horizons:
        keys = [Line2D([], [], color=color, ls='none', marker='|', ms=7.5, mew=1.1,
                       label=f'h={h} d') for h, color in CUTOFFS.items()]
    keys += [Patch(facecolor=color, label=name) for name, color in PERIODS.items()]
    fig.legend(handles=keys, loc='lower center', bbox_to_anchor=(.55, .012),
               ncol=len(keys), handlelength=1.6, columnspacing=1.1)


def trajectories(top, inset, series, segments, gap, first, width):
    left, right = inset.get_xlim()
    times = mdates.date2num(series.index)
    zoom = series.loc[(times >= left) & (times <= right)]
    for lo, hi, color in segments:
        part = series.loc[lo:hi]
        top.plot(part.index, part, color=color, lw=width)
        detail = zoom.loc[lo:hi]
        if not detail.empty:
            inset.plot(detail.index, detail, color=color, lw=.65)
    inset.axvspan(gap, first, color=ORANGE, alpha=.16, lw=0)
    inset.axvline(first, color='#555555', lw=.65, ls='--')
    inset.get_xticklabels()[0].set_ha('left')
    inset.get_xticklabels()[-1].set_ha('right')


def volve(path):
    observed = load_calendar(path, '15/9-F-12')[TARGET]
    # Connect gaps only in the overview curve, never in the scored targets.
    display = observed.interpolate(method='time', limit_area='inside')
    dev = scored('oil', 'development')
    selection = dev.query("site == '15/9-F-12' and case == 'oil_transformer_7' and seed == 101")
    folds = selection.groupby('fold').target.agg(['min', 'max'])
    np.testing.assert_array_equal(folds.index, range(1, 6))
    test = scored('oil', 'evaluation')
    test['fit_end'] = pd.to_datetime(test.fit_end)
    cutoffs = test.groupby(['site', 'horizon']).fit_end.first().unstack()
    windows = test.groupby('site').target.agg(['min', 'max'])
    fit = cutoffs.loc['15/9-F-12', 7]
    first, last = windows.loc['15/9-F-12']
    targets = test.query("site == '15/9-F-12'")
    np.testing.assert_allclose(observed.loc[targets.target], targets.actual, rtol=0, atol=1e-9)
    if folds.loc[5, 'max'] != fit or first - fit != 43 * DAY:
        raise ValueError('Unexpected F-12 validation or test boundary')

    segments = [(display.index[0], folds.loc[1, 'min'] - DAY, HISTORY)]
    segments += [(lo, hi, BLUE if i % 2 else PURPLE) for i, lo, hi in folds.itertuples()]
    segments += [(fit + DAY, first - DAY, ORANGE), (first, last, GREEN)]
    fig, top, inset, bottom = panels()
    top.set(xlim=pd.to_datetime(['2008-01-01', '2016-10-19']), ylim=(0, 6000),
            yticks=[0, 2000, 4000, 6000], ylabel=OIL_LABEL, xlabel='Date')
    top.set_title(r'$\mathbf{(a)}$ Oil production (F-12)', loc='left', pad=7)
    top.xaxis.set_major_locator(mdates.YearLocator(2))
    top.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    bridge = display.loc[fit + DAY:first - DAY]
    top.fill_between(bridge.index, 0, bridge, color=ORANGE, alpha=.16, lw=0)
    zoom = pd.to_datetime(['2015-09-01', '2016-10-01'])
    inset.set(xlim=zoom, ylim=(0, 520), yticks=[0, 250, 500],
              xticks=pd.to_datetime(['2015-09-01', '2016-03-01', '2016-09-01']))
    inset.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    inset.set_title('Later period (0\u2013520 m\u00b3/day)', fontsize=8, pad=4)
    trajectories(top, inset, display, segments, fit, first, .5)
    for row, well in enumerate(WELLS):
        timeline(bottom, row, zoom[0], cutoffs.loc[well, 14], *windows.loc[well])
        for h, shift in [(14, -.14), (7, 0), (1, .14)]:
            bottom.plot(cutoffs.loc[well, h], row + shift, '|', color=CUTOFFS[h], ms=7.5, mew=1.1)
    bottom.set(xlim=zoom, ylim=(3.6, -.6), yticks=range(4),
               yticklabels=[w.removeprefix('15/9-') for w in WELLS])
    bottom.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter('%b %y'))
    bottom.set_title(r'$\mathbf{(b)}$ Training cutoffs and test targets', loc='left', pad=8)
    legends(fig, [('Earlier data', HISTORY), ('Folds 1/3/5', BLUE), ('Folds 2/4', PURPLE),
                  ('Pre-test gap', ORANGE), ('Test period', GREEN)], horizons=True)
    return fig


def wind(path):
    group = wind_panel(path).query("Turbine == 'T01'").copy()
    clock = pd.DatetimeIndex(group.TimeStamp)
    start, validation, selection, comparison, march, end = pd.to_datetime(
        ['2016-01-01', '2016-01-25', '2016-02-01', '2016-02-15', '2016-03-01', '2016-04-01'], utc=True)
    cutoffs = {h: march - h * STEP for h in (1, 6)}
    test = scored('wind', 'evaluation').query("site == 'T01'")
    first, last = test.target.min(), test.target.max()
    group['power'] = group.wtc_ActPower_mean.clip(0, 2300)
    observed = group.set_index('TimeStamp').power
    np.testing.assert_allclose(observed.loc[test.target], test.actual, rtol=0, atol=1e-8)
    expected = pd.date_range(march + STEP, end - STEP, freq=STEP)
    for _, unit in test.groupby('id'):
        np.testing.assert_array_equal(pd.DatetimeIndex(unit.target), expected)
    inputs = [fill_inputs(group, ['power'], cutoff)[0][:, 0] for cutoff in cutoffs.values()]
    np.testing.assert_array_equal(*inputs)
    power = pd.Series(inputs[0], index=clock)
    phases = [('Earlier data', HISTORY), ('Base validation', BLUE), ('Correction selection', PURPLE),
              ('Correction comparison', BLUE), ('Pre-test gap', ORANGE), ('Test period', GREEN)]
    edges = [start, validation, selection, comparison, cutoffs[6], first, end]
    segments = [(lo, hi, color) for lo, hi, (_, color) in zip(edges, edges[1:], phases)]
    fig, top, inset, bottom = panels()
    ticks = [start, validation, selection, comparison, march, end]
    for ax in (top, bottom):
        ax.set(xlim=(start, end), xticks=ticks)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b', tz='UTC'))
    top.set(ylim=(0, 3900), yticks=[0, 1000, 2000, 3000], ylabel='Power (kW)', xlabel='Date (2016, UTC)')
    top.set_title(r'$\mathbf{(a)}$ Wind-power input (T01)', loc='left', pad=7)
    top.axvspan(cutoffs[6], first, color=ORANGE, alpha=.16, lw=0)
    zoom = pd.date_range(march - pd.Timedelta(hours=6), periods=3, freq='6h')
    inset.set(xlim=(zoom[0], zoom[-1]), ylim=(0, 2400), yticks=[0, 1150, 2300], xticks=zoom)
    inset.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz='UTC'))
    inset.set_title('March boundary (29 Feb-01 Mar)', fontsize=8, pad=4)
    trajectories(top, inset, power, segments, cutoffs[6], first, .4)
    for row, (h, cutoff) in enumerate(cutoffs.items()):
        timeline(bottom, row, start, cutoff, first, last)
        bottom.plot(cutoff, row, '|', color=HISTORY if h == 1 else PURPLE, ms=7.5, mew=1.1)
    bottom.set(ylim=(1.65, -.65), yticks=[0, 1], yticklabels=['h=10 min', 'h=1 h'])
    bottom.set_title(r'$\mathbf{(b)}$ Final training periods and test targets', loc='left', pad=8)
    bottom.text(pd.Timestamp('2016-01-30', tz='UTC'), -.38, 'Jan-Feb training',
                ha='center', va='center', color=HISTORY)
    legends(fig, phases)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'data/raw', help='Provider data root')
    parser.add_argument('--dataset', choices=['volve', 'wind', 'both'], default='both')
    args = parser.parse_args()
    for key, render, filename in [('volve', volve, 'Volve_production_data.xlsx'),
                                  ('wind', wind, 'hill_of_towie/raw/2016.zip')]:
        if args.dataset in (key, 'both'):
            path = args.raw / filename
            if not path.is_file():
                parser.error(f'Missing {path}. See data/README.md or specify --raw and --dataset.')
            export(render(path), key + '_data_split')


if __name__ == '__main__':
    main()
