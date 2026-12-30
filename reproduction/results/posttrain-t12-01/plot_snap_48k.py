"""Snap XL/2 MF + Bellman. Plot the verified 50K-image scores through 48K."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

base = Path(__file__).resolve().parent
data = base.parents[2] / 'paper' / 'data'
jobs = json.loads((base / 'status.json').read_text(encoding='utf-8'))['jobs']
with (data / 'starts.csv').open(encoding='utf-8') as stream:
    raw = next(x for x in csv.DictReader(stream) if x['id'] == 'Snap')
start = (float(raw['fid1']), float(raw['fid2']), float(raw['h']))
assert raw['samples'] == '50000'
series = {}
for p in (0, 50):
    name = f'Snap-XL-p{p}'
    arm = jobs[name]
    assert (arm['p_equal'], arm['lr'], arm['beta'], arm['effective_batch']) == (p/100, 3e-6, .1, 256)
    pts = {0: start}
    for r in arm['trajectory']:
        if r['step'] <= 48000:
            assert r['step'] not in pts and r['samples'] == 50000
            pts[r['step']] = (*r['fid'], r['h'])
    saved = json.loads((base / name / 'fid-0048000.json').read_text())
    a, b = [r['selected'] for r in saved['rows']]
    assert all(v['samples'] == 50000 and v['seed_start'] == 0 for v in [a, b])
    assert pts[48000] == (a['fid'], b['fid'], b['grid'][1])
    assert set(pts) == set(range(0, 48001, 6000)) - ({42000} if p == 0 else set())
    series[p] = pts

for f in ('imagenet.csv', 'imagenet_late.csv'):
    with (data / f).open(encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            if r['model'] == 'Snap' and r['arm'] in ('snap_xt_p0', 'snap_xt_p50') and int(r['step']) <= 48000:
                point = series[int(100 * float(r['p']))][int(r['step'])]
                assert point == tuple(float(r[k]) for k in ['fid1', 'fid2', 'h'])

with (base / 'snap-xl-48k.csv').open('w', newline='', encoding='utf-8') as stream:
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(['p_equal', 'step', 'fid1', 'fid2', 'midpoint', 'images_per_nfe'])
    for p, pts in series.items():
        for s, (a, b, h) in sorted(pts.items()):
            out.writerow([p/100, s, a, b, h, 50000])

ink, muted = '#152941', '#475E75'
styles = {0: ('#BF510E', 's'), 50: ('#1058BE', 'o')}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': ink,
                     'axes.labelcolor': muted, 'xtick.color': muted, 'ytick.color': muted})
fig, axes = plt.subplots(2, 1, figsize=(11.4, 8.6), sharex=True)
fig.subplots_adjust(left=.086, right=.848, top=.812, bottom=.202, hspace=.38)
fig.text(.04, .934, 'Snapchat XL/2   |   ImageNet-256', size=20, weight='bold')
fig.text(.04, .89, 'MeanFlow + Bellman state loss     /     LR 3e−6     β 0.1     Batch 256     /     50,000 images per score', color=muted, size=11)
handles = [Line2D([], [], color=c, marker=m, ms=7, lw=2.3, label=f'P = {p}%') for p, (c, m) in styles.items()]
fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.965, .976), ncol=2,
           frameon=False, columnspacing=1.5, handlelength=2, fontsize=12)
for j, ax in enumerate(axes):
    ax.set_xlim(-.4, 48.6)
    ax.set_xticks(range(0, 49, 6))
    ax.set_ylim(*[(2.78, 5.7), (2.272, 2.62)][j])
    ax.set_yticks([[3, 3.5, 4, 4.5, 5, 5.5], [2.30, 2.35, 2.40, 2.45, 2.50, 2.55, 2.60]][j])
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if j else '%.1f'))
    ax.set_axisbelow(True)
    ax.grid(color='#DFE6ED', lw=.8)
    ax.tick_params(length=0, pad=8, labelsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('NFE '+str(j+1)+'    /    FID ↓', loc='left', fontsize=13, weight='bold', pad=9)
    ax.text(1, 1.04, f'Measured start   {start[j]:.4f}', ha='right', transform=ax.transAxes, color=muted)
    ax.axhline(start[j], color='#8394A6', ls=(0, (5, 4)), lw=1.35)
    ax.axhline([2.95, 2.34][j], color='#8466A4', ls=(0, (2, 3)), lw=1.35)
    ax.text(49.35, [2.95, 2.34][j], 'α-Flow  ' + ['2.95', '2.34'][j], va='center', color='#785590', size=10)
    for p, pts in series.items():
        c, m = styles[p]
        xs = sorted(pts)
        for s, t in zip(xs, xs[1:]):
            ax.plot([s/1000, t/1000], [pts[s][j], pts[t][j]], color=c, lw=2.35,
                    ls='-' if t-s == 6000 else (0,(4, 2.8)))
        ax.scatter([s/1000 for s in xs[1:]], [pts[s][j] for s in xs[1:]], s=45,
                   color=c, edgecolor='white', linewidth=1, marker=m, zorder=4)
        dy = (10 if p == 0 else -10) if j == 0 else (0 if p == 0 else 3)
        ax.annotate(f'{pts[48000][j]:.4f}', (48,pts[48000][j]), xytext=(16,dy), va='center',
                    textcoords='offset points', color=c, weight='bold', fontsize=13,
                    arrowprops=dict(arrowstyle='-', color=c, lw=1.1, shrinkA=2, shrinkB=4))
    ax.scatter([0], [start[j]], s=58, edgecolor='white', lw=1.2, color=ink, zorder=6)
    i, t = [(0,6000), (50,42000)][j]
    ax.annotate(f'{t//1000}K   {series[i][t][j]:.4f}', (t/1000,series[i][t][j]),
                xytext=(0,-19), textcoords='offset points', ha='center', size=10.5,
                color=styles[i][0], weight='bold')
axes[-1].set_xlabel('Post-training steps (thousands)', labelpad=11)
fig.text(.04, .083, 'Paper FID  (1 / 2 NFE)      MeanFlow   3.43 / 2.93       ·       Snap MF reproduction   3.47 / 2.46       ·       α-Flow   2.95 / 2.34', color=muted, size=10)
fig.text(.04, .042, 'The dashed segment spans the missing P = 0% score at 42K.   NFE 2 uses a selected midpoint at each checkpoint.   P = Pr(r = t).', color=muted, size=10)
fig.savefig(base / 'snap-xl-48k.png', dpi=150, facecolor='white')
