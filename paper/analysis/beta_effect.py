"""Matched B/2 MeanFlow differences at fixed P, update count and grid."""
import json

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from pairs import ROOT, read


def paired_scores():
    scores = {}

    def add(p, t, n, beta, fid):
        key = p, t, n, beta
        assert key not in scores and 0 < fid < 10
        scores[key] = fid

    for row in read('b2_72k'):
        p, beta = float(row['p']), float(row['beta'])
        if p != .75 or beta not in (0, .1):
            continue
        t, n = int(row['step']), int(row['nfe'])
        assert float(row['lr']) == 3e-6 and int(row['samples']) == 50000
        assert int(row['eval_seed']) == 0 and t % 6000 == 0
        assert json.loads(row['grid']) == [1.] + [.36*.55**i for i in range(n-1)] + [0.]
        add(p, t//1000, n, beta, float(row['fid']))

    for row in read('imagenet'):
        if (row['model'], row['base']) != ('B', 'MF') or float(row['p']) != 0:
            continue
        beta, t = float(row['beta']), int(row['step'])
        if beta not in (0, .1) or float(row['lr']) != 3e-6:
            continue
        if t > 24000 and beta == .1:
            continue
        assert int(row['samples']) == 50000 and t % 6000 == 0
        # The selected midpoint differs at 6k and 12k. Always compare h=0.36.
        for n, key in enumerate(('fid1', 'fixed_h036_fid2'), 1):
            add(0, t//1000, n, beta, float(row[key]))
    ranges = {.75: range(6, 73, 6), 0: range(6, 25, 6)}
    assert set(scores) == {(p, t, n, b) for p, times in ranges.items() for t in times
                           for n in ((1, 2, 4, 6) if p else (1, 2)) for b in (0, .1)}
    for p, counts in [(.75, [4, 1, 0, 0]), (0, [2, 0])]:
        for n, count in zip((1, 2, 4, 6), counts):
            delta = [scores[p, t, n, .1] - scores[p, t, n, 0] for t in ranges[p]]
            assert sum(value < 0 for value in delta) == count
            print('B/2 P', p, 'NFE', n, 'lower', count, 'of', len(delta))
    return scores, ranges


def beta_effect():
    scores, ranges = paired_scores()
    colors = {0.75: '#1854B4', 0: '#C56621'}
    # Keep the figure identical when loaded from the multi-figure build.
    with plt.rc_context(plt.rcParamsDefault):
        plt.rcParams.update({
            'text.usetex': True, 'text.latex.preamble': r'\usepackage{times}',
            'font.family': 'serif', 'font.size': 8.5,
            'axes.spines.top': False, 'axes.spines.right': False,
            'axes.spines.bottom': False, 'axes.linewidth': .5,
            'axes.axisbelow': True, 'axes.edgecolor': '#555555',
            'xtick.labelsize': 8, 'ytick.labelsize': 8,
            'ytick.major.width': .5, 'ytick.major.size': 2., 'xtick.major.size': 0,
        })
        fig, axes = plt.subplots(2, 1, figsize=(3.25, 2.), sharex=True)
        fig.subplots_adjust(left=.19, right=.993, bottom=.185, top=.865, hspace=.18)
        for n, ax in enumerate(axes, 1):
            ax.set_xlim(3, 75)
            ax.set_ylim(*[(-.116, .105), (-.0075, .040)][n-1])
            ticks = [[-.1, 0, .1], [0, .02, .04]][n-1]
            ax.set_yticks(ticks, ['$'+f'{v:.2f}$' if v else '$0$' for v in ticks])
            ax.set_ylabel(f'NFE {n}', labelpad=3)
            ax.yaxis.set_label_coords(-.19, .5)
            ax.tick_params(pad=2)
            ax.grid(axis='y', lw=.4, color='#D9D9D9')
            ax.axhline(0, lw=.55, color='#303840', zorder=1)
            for p, times in ranges.items():
                delta = [scores[p, t, n, .1] - scores[p, t, n, 0] for t in times]
                assert all(ax.get_ylim()[0] < v < ax.get_ylim()[1] for v in delta)
                x = [t + ((-1.24 if p else 1.24) if t <= 24 else 0) for t in times]
                ax.bar(x, delta, width=2.14, color=colors[p], lw=0, zorder=2)
        axes[-1].set_xticks(ranges[.75])
        axes[-1].set_xlabel('Post-training updates (thousands)', labelpad=3)
        fig.text(.01, .955, r'$\Delta$FID', va='center', size=9)
        fig.legend(handles=[Patch(facecolor=colors[p], label=rf'$P={p*100:g}\%$') for p in ranges],
                   bbox_to_anchor=(.62, .955), loc='center', ncol=2, frameon=False, handlelength=1.2,
                   handletextpad=.45, columnspacing=1.75, fontsize=8.5)
        fig.savefig(ROOT/'figures/weight.pdf', bbox_inches='tight', pad_inches=.03,
                    metadata={'CreationDate': None, 'ModDate': None})
        plt.close(fig)
    # Reuse the P=75% values in figures.py's checks of P=0 vs P=75%.
    return {(t, n, beta): v for (p, t, n, beta), v in scores.items() if p == .75}, list(ranges[.75])


if __name__ == '__main__':
    beta_effect()
