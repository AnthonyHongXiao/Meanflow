"""Compare the original one-step scores with the hardware transition dates."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

base = Path(__file__).resolve().parent
audit = json.loads((base / 'snap-switch.json').read_text(encoding='utf-8'))
with (base / 'snap-xl-48k.csv').open(encoding='utf-8') as stream:
    fid = {(float(r['p_equal']), int(r['step'])): float(r['fid1']) for r in csv.DictReader(stream)}

ink, muted = '#122943', '#455F76'
fills = ['#F1F2F4', '#EAF4FC', '#FFF0DF']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': ink,
                     'xtick.color': muted, 'ytick.color': muted, 'axes.labelcolor': muted})
fig, axes = plt.subplots(2, 1, figsize=(10.9, 7.9), sharex=True, sharey=True)
fig.subplots_adjust(left=.086, right=.959, bottom=.167, top=.788, hspace=.42)
fig.text(.046, .935, 'Snapchat XL/2     /     One-step FID across GPU changes', weight='bold', size=18)
fig.text(.046, .89, 'ImageNet-256   ·   MeanFlow + Bellman   ·   LR 3e−6   ·   β 0.1   ·   Batch 256   ·   50,000 images per score', color=muted)
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(fills, ['112   ·   before migration', '181   ·   two GPUs', '181   ·   single GPU'])],
           loc='upper left', bbox_to_anchor=(.036,.867), frameon=False, ncol=3, handlelength=2.3)
for ax, p, c, marker, gpus in zip(axes, [0, 50], ['#AC460A','#114FA2'], ['s','o'], [(4,6),(1,5)]):
    row = audit[f'snap_xt_p{p}']
    first, switch = row['restored_step']/1000, row['step']/1000
    xs = [0] + [a['step'] for a in row['evaluations']]
    assert xs == [i for i in range(0,48001,6000) if (p,i) != (0,42000)]
    ys = [fid[p/100, i] for i in xs]
    assert ys[1:] == [a['nfe1'] for a in row['evaluations']]
    ax.set_title(f'P = {p}%', loc='left', size=13, weight='bold', pad=12, color=c)
    ax.text(1,1.08,f'112 → 181 at {first:.3f}K      /      GPUs {gpus[0]} + {gpus[1]} → {gpus[0]} at {switch:.3f}K',
            ha='right', transform=ax.transAxes, color=muted, size=10)
    ax.set_xlim(-1,49)
    ax.set_ylim(3.14,5.85)
    ax.set_yticks([3.5,4,4.5,5,5.5])
    ax.set_xticks(range(0,49,6))
    ax.set_axisbelow(True)
    ax.set_ylabel('FID ↓',labelpad=10)
    for a,b,bg in zip([-1,first,switch],[first,switch,49],fills):
        ax.axvspan(a,b,facecolor=bg,zorder=-3)
    ax.grid(axis='y', color='white',lw=1.25)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10,labelbottom=True)
    for x in (first,switch):
        ax.axvline(x,color='#8295A8',lw=1,ls=(0,(3,3)))
    for i in range(1,len(xs)):
        if xs[i]-xs[i-1]==6000:
            ax.plot([x/1000 for x in xs[i-1:i+1]],ys[i-1:i+1],c=c,lw=2.35)
    for x,y in zip(xs,ys):
        ax.scatter(x/1000,y,c=(c if x else ink),marker=(marker if x else 'o'),s=54,edgecolor='white',linewidth=1,zorder=4)
        ax.annotate(f'{y:.3f}',(x/1000,y),xytext=(0,9),textcoords='offset points',color=c if x else ink,
                    size=10,weight='bold',ha='center')
    if p==0:
        ax.text(42,3.54,'42K missing',ha='center',va='center',color=muted,size=10)
axes[1].set_xlabel('Post-training steps (thousands)',labelpad=9)
fig.text(.046,.039,'Original evaluations only. The gap spans 36K to 48K for P = 0%. Shading shows the training setup at each step.', color=muted, size=10)
fig.savefig(base / 'snap-switch.png',dpi=150,facecolor='white')
