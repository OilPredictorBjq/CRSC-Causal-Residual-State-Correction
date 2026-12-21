"""Fig. 5: seven-day Transformer forecasts and adaptive correction strength."""
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from crsc.archive import streams
from .plot_style import WELLS, export, figure, forecast_lines, legend


def scored_frame(s, replay=None):
    mask = s['score']
    values = {name: s[name] for name in ('actual', 'base', 'adaptive', 'weight')}
    if replay is not None:
        values.update(base=replay['shadow'][:, 0], adaptive=replay['prediction'],
                      weight=replay['weight'])
    return pd.DataFrame({name: data[mask] for name, data in values.items()},
                        index=pd.to_datetime(s['target'][mask]))


def seed_summary(frames):
    """Require the same observed targets for all five evaluation seeds."""
    if len(frames) != 5:
        raise ValueError('Expected five distinct evaluation seeds')
    first = next(iter(frames.values()))
    for frame in frames.values():
        pd.testing.assert_series_equal(frame.actual, first.actual, check_exact=True)
        if not frame.index.is_unique or not np.isfinite(frame.values).all():
            raise ValueError('Duplicate dates or nonfinite scored values')
    grouped = pd.concat(frames, names=['seed', 'target']).groupby(level='target')
    means = grouped.mean()
    return means.join(grouped[['base', 'adaptive']].std(ddof=1).add_suffix('_sd'))


def curves():
    runs = {well: {} for well in WELLS}
    for s in streams():
        if s['case'] == 'oil_transformer_7':
            runs[s['site']][s['seed']] = scored_frame(s)
    return {well: seed_summary(frames) for well, frames in runs.items()}


def draw(data):
    fig = figure(161.6)
    limits = [(-6, 400, 100), (0, 600, 150), (0, 450, 150), (0, 220, 50)]
    dates = [('2016-02-01', '2016-05-01'), ('2016-05-15', '2016-09-30'),
             ('2015-11-01', '2016-09-30'), ('2015-11-01', '2016-09-30')]
    for i, well in enumerate(WELLS):
        left, bottom = (.076, .578)[i % 2], (.592, .14)[i // 2]
        ax = fig.add_axes([left, bottom, .41, .335])
        strip = fig.add_axes([left, bottom - .055, .41, .036], sharex=ax)
        frame = data[well]
        forecast_lines(ax, frame, bands=True)
        lo, hi, step = limits[i]
        ax.set(ylim=(lo, hi), yticks=range(0, hi + 1, step))
        ax.set_title(rf'$\mathbf{{({"abcd"[i]})}}$ {well.removeprefix("15/9-")}', pad=5)
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        strip.step(frame.index, frame.weight, where='post', color='#555555', lw=.8)
        strip.set(ylim=(-.08, 1.08), yticks=[0, 1], xlim=pd.to_datetime(dates[i]))
        strip.set_ylabel(r'$\bar{w}$', rotation=0, va='center', labelpad=5)
        strip.tick_params(pad=1.5)
        months = range(1, 13, 1 if i < 2 else 2)
        strip.xaxis.set_major_locator(mdates.MonthLocator(bymonth=list(months)))
        strip.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        if i >= 2:
            strip.set_xlabel('Target date', labelpad=2)
        if i == 0:
            legend(fig, ax)
    return fig


if __name__ == '__main__':
    export(draw(curves()), 'forecast_comparison')
