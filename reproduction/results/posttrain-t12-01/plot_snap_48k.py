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

replayed = jobs['Snap-XL-p0']['replay_42k']
record = json.loads((base / replayed['record']).read_bytes())
assert record['step'] == 42000 and record['provenance']['kind'] == 'independent_replay'
assert not record['provenance']['original_ema_available']
assert record['provenance']['replay_ema_sha256'] == replayed['ema_sha256']
one, two = [r['selected'] for r in record['rows']]
assert all(r['samples'] == 50000 and r['seed_start'] == 0 for r in (one, two))
replay = (one['fid'], two['fid'], two['grid'][1])
assert replay == (*replayed['fid'], replayed['h'])
with (base / 'snap-xl-48k.csv').open('w', newline='', encoding='utf-8') as stream:
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(['p_equal', 'step', 'fid1', 'fid2', 'midpoint', 'images_per_nfe', 'origin'])
    for p, pts in series.items():
        combined = dict(pts)
        if p == 0:
            combined[42000] = replay
        for s, (a, b, h) in sorted(combined.items()):
            origin = 'independent_replay' if s not in pts else 'original'
            out.writerow([p/100, s, a, b, h, 50000, origin])

ink, muted = '#152941', '#475E75'
styles = {0: ('#007C5C', 's'), 50: ('#1058BE', 'o')}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': ink,
                     'axes.labelcolor': muted, 'xtick.color': muted, 'ytick.color': muted})
fig, axes = plt.subplots(2, 1, figsize=(11.4, 8.6), sharex=True)
fig.subplots_adjust(left=.086, right=.848, top=.812, bottom=.202, hspace=.38)
fig.text(.04, .934, 'Snapchat XL/2   |   ImageNet-256', size=20, weight='bold')
fig.text(.04, .89, 'MeanFlow + Bellman state loss     /     LR 3e−6     β 0.1     Batch 256     /     50,000 images per score', color=muted, size=11)
handles = [Line2D([], [], color=c, marker=m, ms=7, lw=2.3, label=f'P = {p}%') for p, (c, m) in styles.items()]
handles.append(Line2D([], [], color=styles[0][0], marker='D', ms=7, lw=0, mew=1.6,
                      markerfacecolor='white', label='42K replay'))
fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.965, .976), ncol=3,
           frameon=False, columnspacing=1.1, handlelength=1.4, fontsize=10)
for j, ax in enumerate(axes):
    ax.set_xlim(-.4, 48.6)
    ax.set_xticks(range(0, 49, 6))
    ax.set_ylim(*[(2.78, 5.7), (2.252, 2.62)][j])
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
            if t - s == 6000:
                ax.plot([s/1000, t/1000], [pts[s][j], pts[t][j]], color=c, lw=2.35)
        ax.scatter([s/1000 for s in xs[1:]], [pts[s][j] for s in xs[1:]], s=45,
                   color=c, edgecolor='white', linewidth=1, marker=m, zorder=4)
        dy = (10 if p == 0 else -10) if j == 0 else (0 if p == 0 else 3)
        ax.annotate(f'{pts[48000][j]:.4f}', (48,pts[48000][j]), xytext=(16,dy), va='center',
                    textcoords='offset points', color=c, weight='bold', fontsize=13,
                    arrowprops=dict(arrowstyle='-', color=c, lw=1.1, shrinkA=2, shrinkB=4))
    ax.scatter(42, replay[j], marker='D', s=66, facecolor='white', edgecolor=styles[0][0],
               linewidth=1.9, zorder=6)
    ax.annotate(f'42K replay   {replay[j]:.4f}', (42, replay[j]),
                xytext=(0, -23 if j == 0 else 24), textcoords='offset points',
                ha='center', color=styles[0][0], fontsize=10.5, weight='bold',
                arrowprops=dict(arrowstyle='-', color=styles[0][0], lw=.9))
    ax.scatter([0], [start[j]], s=58, edgecolor='white', lw=1.2, color=ink, zorder=6)
    i, t = [(0,6000), (50,42000)][j]
    ax.annotate(f'{t//1000}K   {series[i][t][j]:.4f}', (t/1000,series[i][t][j]),
                xytext=(0,-19), textcoords='offset points', ha='center', size=10.5,
                color=styles[i][0], weight='bold')
fixed = json.loads((base / 'Snap-XL-p50/fid-0048000-h0593122.json').read_bytes())['selected']
assert fixed['grid'] == [1, .593122, 0] and fixed['samples'] == 50000 and fixed['seed_start'] == 0
axes[1].scatter(48, fixed['fid'], marker='D', s=60, color='white', edgecolors=styles[50][0], lw=1.7, zorder=6)
axes[1].annotate(f"Fixed h   {fixed['fid']:.4f}", (48, fixed['fid']), xytext=(12, -4),
                 va='center', textcoords='offset points', color=styles[50][0], weight='bold', size=10)
axes[-1].set_xlabel('Post-training steps (thousands)', labelpad=11)
fig.text(.04, .083, 'Paper FID  (1 / 2 NFE)      MeanFlow   3.43 / 2.93       ·       Snap MF reproduction   3.47 / 2.46       ·       α-Flow   2.95 / 2.34', color=muted, size=10)
fig.text(.04, .042, 'Green diamond   Independent replay, original 42K EMA unavailable.     Blue diamond   Fixed h = 0.593122 at 48K.', color=muted, size=10)
fig.savefig(base / 'snap-xl-48k.png', dpi=150, facecolor='white')
