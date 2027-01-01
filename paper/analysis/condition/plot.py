"""One point per fitted network. Vertical packing carries no information."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
d=np.genfromtxt(here/'calibration.csv',names=True,delimiter=',')
mpl.rcParams.update({'font.size':8,'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#ADB9C4','text.color':'#182937','xtick.color':'#3C5062','ytick.color':'#3C5062',
                     'xtick.major.size':0,'ytick.major.size':0})
fig,ax=plt.subplots(figsize=(3.23,1.33))
ax.set(xlim=(-6.55,3.2),ylim=(-.58,1.56))
ax.axvspan(-6.55,0,color='#f2f4f6',lw=0)
ax.axvspan(0,1,color='#e5f4f0',lw=0)
ax.axvspan(1,3.2,color='#d4ede5',lw=0)
for v in (0,1):ax.axvline(v,c='#586b77',lw=.6,ls='--')
ax.set_yticks([0,1],['More overlap\n32 fits','Less overlap\n64 fits'])
ax.set_xticks([-6,-4,-2,0,1,2,3])
ax.set_xlabel('Break-even fraction  c',labelpad=2)
for y,mu,color in [(0,1.05,'#425b79'),(1,1.25,'#067560')]:
    a=np.sort(d['c'][d['mu']==mu])
    levels=[0]+[t*j for j in range(1,22) for t in [1,-1]]
    used=[]
    for v in a:
        for j in levels:
            w=y+j*.095
            if all(((v-x0)/.142)**2+((w-y0)/.095)**2>=.997 for x0,y0 in used):
                used.append((v,w))
                break
    print('count and limits',len(used), min(w for _,w in used), max(w for _,w in used))
    assert len(used)==len(a)
    ax.scatter(*zip(*used),s=6.5,edgecolors='white',linewidths=.27,color=color,zorder=4)
    ax.axhline(y,c='#b3c1cb',lw=.45,zorder=1)
fig.subplots_adjust(top=.97,bottom=.31,left=.245,right=.985)
fig.savefig(here.parent.parent/'figures'/'condition.pdf',bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
