"""Shared plotting conventions for the manuscript examples."""
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from crsc.archive import OUTPUT

WELLS = ('15/9-F-1 C', '15/9-F-11', '15/9-F-12', '15/9-F-14')
OIL_LABEL = 'Oil production (m\N{SUPERSCRIPT THREE}/day)'
SERIES = {
    'actual': ('#1f77b4', 'Actual oil production'),
    'base': ('#ff7f0e', 'Baseline forecast'),
    'adaptive': ('#2ca02c', 'Residual KF (adaptive strength)'),
}


def figure(height_mm):
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'legend.frameon': False, 'pdf.fonttype': 42, 'path.simplify': False,
        'mathtext.fontset': 'dejavusans', 'timezone': 'UTC',
    })
    fig = Figure(figsize=(180 / 25.4, height_mm / 25.4), facecolor='white')
    FigureCanvasAgg(fig)
    return fig


def forecast_lines(ax, frame, bands=False):
    for name, (color, label) in SERIES.items():
        y = frame[name]
        if bands and name != 'actual':
            sd = frame[name + '_sd']
            ax.fill_between(frame.index, y - sd, y + sd, color=color, alpha=.18, lw=0)
        ax.plot(frame.index, y, color=color, lw=.8, label=label,
                ls='-' if name == 'actual' else '--', zorder=4 if name == 'actual' else 3)
    ax.set_ylabel(OIL_LABEL)


def legend(fig, ax):
    lines, labels = ax.get_legend_handles_labels()
    fig.legend(lines, labels, loc='upper center', ncol=3, handlelength=2.7,
               handletextpad=.6, columnspacing=1.8, borderaxespad=.2)


def export(fig, name):
    folder = OUTPUT / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        path = folder / f'{name}.{ext}'
        fig.savefig(path, dpi=300, facecolor='white')
        print(f'Wrote outputs/figures/{path.name}')
