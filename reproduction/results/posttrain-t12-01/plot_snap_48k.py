"""Snap XL/2 MF + Bellman. Draw P=50% only. Keep the retired arm in the historical data archive."""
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
        if r['step'] <= 108000:
            assert r['step'] not in pts and r['samples'] == 50000
            pts[r['step']] = (*r['fid'], r['h'])
    saved = json.loads((base / name / 'fid-0048000.json').read_text())
    a, b = [r['selected'] for r in saved['rows']]
    assert all(v['samples'] == 50000 and v['seed_start'] == 0 for v in [a, b])
    assert pts[48000] == (a['fid'], b['fid'], b['grid'][1])
    expected = set(range(0, 48001, 6000))
    if p == 0:
        expected.remove(42000)
    if 96000 in pts:
        full = json.loads((base / name / 'fid-0096000.json').read_bytes())
        first, second = [row['selected'] for row in full['rows']]
        assert full['arm'] == f'snap_xt_p{p}' and full['step'] == 96000
        assert all(z['samples'] == 50000 and z['seed_start'] == 0 for z in [first, second])
        assert pts[96000] == (first['fid'], second['fid'], second['grid'][1])
        expected.add(96000)
    if p == 50:
        raw108 = json.loads((base / name / 'fid-0108000.json').read_bytes())
        a, b = [v['selected'] for v in raw108['rows']]
        assert raw108['step'] == 108000 and raw108['arm'] == 'snap_xt_p50'
        assert all(x['seed_start'] == 0 and x['samples'] == 50000 for x in (a, b))
        assert pts[108000] == (a['fid'], b['fid'], b['grid'][1]) and b['grid'][1] == .593122
        expected.add(108000)
    assert set(pts) == expected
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
fixed = json.loads((base / 'Snap-XL-p50/fid-0048000-h0593122.json').read_bytes())['selected']
assert fixed['grid'] == [1, .593122, 0] and fixed['samples'] == 50000 and fixed['seed_start'] == 0
assert series[50][96000][2] == fixed['grid'][1] and series[50][48000][2] == .5
with (base / 'snap-xl-108k.csv').open('w', newline='', encoding='utf-8') as stream:
    out = csv.writer(stream, lineterminator='\n')
    out.writerow(['p_equal', 'step', 'fid1', 'fid2', 'midpoint', 'images_per_nfe', 'origin'])
    for p, pts in series.items():
        combined = dict(pts)
        if p == 0:
            combined[42000] = replay
        for s, (a, b, h) in sorted(combined.items()):
            origin = 'independent_replay' if s not in pts else 'original'
            out.writerow([p/100, s, a, b, h, 50000, origin])
            if p == 50 and s == 48000:
                out.writerow([.5, s, '', fixed['fid'], fixed['grid'][1], 50000, 'fixed_control'])

ink, muted = '#152941', '#475E75'
styles = {50: ('#1058BE', 'o')}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': ink,
                     'axes.labelcolor': muted, 'xtick.color': muted, 'ytick.color': muted})
for max_k in (48, 96, 108):
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 8.7), sharex=True)
    fig.subplots_adjust(left=.083, right=.866, top=.816, bottom=.20, hspace=.41)
    fig.text(.043, .938, 'Snap XL/2   |   ImageNet-256', size=20, weight='bold')
    fig.text(.043, .894, 'MeanFlow + Bellman state loss     /     LR 3e−6     β 0.1     Batch 256     /     ZhuYu FID, 50,000 images per point', color=muted, size=11)
    handles = [Line2D([], [], color=c, marker=m, ms=7, lw=2.3, label=f'P = {p}%') for p, (c, m) in styles.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.973, .977), ncol=3,
               frameon=False, columnspacing=1.1, handlelength=1.4, fontsize=10)
    for j, ax in enumerate(axes):
        ax.set_xlim(-1, max_k + 2)
        ax.set_xticks([x for x in [0, 6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108] if x <= max_k])
        ax.set_ylim(*[(2.78, 5.85), (2.21, 2.62)][j])
        ax.set_yticks([[3, 3.5, 4, 4.5, 5, 5.5], [2.25, 2.30, 2.35, 2.40, 2.45, 2.50, 2.55, 2.60]][j])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if j else '%.1f'))
        ax.set_axisbelow(True)
        ax.grid(color='#DFE6ED', lw=.8)
        ax.tick_params(length=0, pad=8, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title('NFE '+str(j+1)+'    /    FID ↓', loc='left', fontsize=13, weight='bold', pad=9)
        ax.text(1, 1.04, f'Measured start   {start[j]:.4f}', ha='right', transform=ax.transAxes, color=muted)
        ax.axhline(start[j], color='#8394A6', ls=(0, (5, 4)), lw=1.35)
        ax.axhline([2.95, 2.34][j], color='#8466A4', ls=(0, (2, 3)), lw=1.35)
        ax.text(max_k+3.5, [2.95, 2.34][j], 'α-Flow  ' + ['2.95', '2.34'][j], va='center', color='#785590', size=10)
        def label(x, y, text, color, dx, dy, size=10):
            ax.annotate(text, (x, y), xytext=(dx, dy), va='center', ha='left' if dx > 0 else 'right',
                        textcoords='offset points', color=color, weight='bold', fontsize=size,
                        arrowprops=dict(arrowstyle='-', color=color, lw=.95, shrinkA=2, shrinkB=4))
        for p in styles:
            pts = {k:v for k,v in series[p].items() if k <= 1000*max_k}
            c, m = styles[p]
            values = {s: pt[j] for s, pt in pts.items()}
            if j == 1 and p == 50:
                # Keep the automatic 48K score visible. The line compares the same grid from 24K.
                values[48000] = fixed['fid']
            xs = sorted(values)
            for s, t in zip(xs, xs[1:]):
                if t - s in (6000, 12000) or (s, t) == (48000, 96000):
                    ax.plot([s/1000, t/1000], [values[s], values[t]], color=c, lw=2.35)
            ax.scatter([s/1000 for s in xs[1:]], [values[s] for s in xs[1:]], s=48,
                       color=c, edgecolor='white', linewidth=1, marker=m, zorder=4)
            label(48, values[48000], f'48K   {values[48000]:.4f}', c, 15 if max_k > 48 else -12, -17 if j or max_k > 48 else 19)
            if 108000 in pts:
                label(96, values[96000], f'{values[96000]:.4f}', c, -8, -17, 10)
                label(108, values[108000], f'{values[108000]:.4f}', c, -4, 17, 12)
            elif 96000 in pts:
                label(96, values[96000], f'{values[96000]:.4f}', c, 15, 0, 13)
        ax.scatter([0], [start[j]], s=55, edgecolor='white', lw=1.2, color=ink, zorder=6)
        if j == 1:
            original = series[50][48000][1]
            ax.scatter(48, original, marker='D', s=62, color='white', edgecolors=styles[50][0], lw=1.7, zorder=6)
            label(48, original, f'48K   h = 0.5    {original:.4f}', styles[50][0], 18 if max_k > 48 else -20, 10 if max_k > 48 else 32)
    axes[-1].set_xlabel('Post-training steps (thousands)', labelpad=11)
    fig.text(.043, .094, 'Paper FID  (1 / 2 NFE)      MeanFlow   3.43 / 2.93       ·       Snap MF reproduction   3.47 / 2.46       ·       α-Flow   2.95 / 2.34', color=muted, size=10)
    fig.text(.043, .057, 'The two-step series uses h = 0.593122 from 24K. The diamond shows the original selection at 48K.', color=muted, size=10)
    fig.text(.043, .026, 'Only P = 50% is shown. No intermediate FID was measured between 48K and 96K.' if max_k >= 96 else 'Only P = 50% is shown. The first 48K updates are shown here.', color=muted, size=10)
    fig.savefig(base / f'snap-xl-{max_k}k.png', dpi=150, facecolor='white')
    plt.close(fig)
