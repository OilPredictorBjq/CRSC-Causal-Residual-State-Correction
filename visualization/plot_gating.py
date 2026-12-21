"""Fig. 9: replay F-12 with and without shut-in gating at the forecast origin."""
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from experiments.primary import primary_runs
from .plot_forecasts import scored_frame, seed_summary
from .plot_style import export, figure, forecast_lines, legend

WINDOW = pd.date_range('2016-07-15', '2016-09-11')
SHUTDOWN = pd.Timestamp('2016-08-13')


def curves():
    runs = {(h, gated): {} for h in (1, 7) for gated in (True, False)}
    for gated in (True, False):
        for s, _, _, out in primary_runs(ungated=not gated):
            if s['site'] != '15/9-F-12' or s['case'] not in ('oil_transformer_1', 'oil_transformer_7'):
                continue
            h = s['horizon']
            frame = scored_frame(s, out).loc[WINDOW]
            if gated:
                np.testing.assert_allclose(frame, scored_frame(s).loc[WINDOW], rtol=0, atol=1e-7)
                closed = pd.Series(s['closed'], index=pd.to_datetime(s['target'])).loc[WINDOW]
                np.testing.assert_array_equal(closed, WINDOW >= SHUTDOWN + pd.Timedelta(days=h))
                np.testing.assert_array_equal(frame.loc[closed, ['base', 'adaptive']], 0.)
            runs[h, gated][s['seed']] = frame
    return {panel: seed_summary(frames) for panel, frames in runs.items()}


def draw(data):
    fig = figure(150.2)
    ticks = pd.to_datetime(['2016-07-15', '2016-08-01', '2016-08-15', '2016-09-01'])
    for i, ((h, gated), frame) in enumerate(data.items()):
        left, bottom = (.076, .578)[i % 2], (.56, .076)[i // 2]
        ax = fig.add_axes([left, bottom, .41, .36])
        forecast_lines(ax, frame)
        first = SHUTDOWN + pd.Timedelta(days=h)
        for date, align, offset in [(SHUTDOWN, 'right', -3), (first, 'left', 3)]:
            ax.axvline(date, color='#77838d', lw=.65, ls=(0, (2, 2)), zorder=1)
            ax.annotate(f'{date.day} Aug', xy=(date, 244), xytext=(offset, 0),
                        textcoords='offset points', va='top', ha=align, color='#485863')
        ax.set(xlim=(WINDOW[0], WINDOW[-1] + pd.Timedelta(hours=18)), ylim=(0, 250),
               yticks=range(0, 251, 50), xticks=ticks, xlabel='Target date (2016)')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.tick_params(axis='x', pad=3.5)
        title = 'With gating' if gated else 'Without gating'
        ax.set_title(rf'$\mathbf{{({"abcd"[i]})}}$ {title}, $h$={h} d', pad=5)
        if i == 0:
            legend(fig, ax)
    return fig


if __name__ == '__main__':
    export(draw(curves()), 'operating_state_gating')
