"""Replot reported measurements only. Python 3, Matplotlib, CJK sans fonts."""
import json,csv,os
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager as fm
loc=Path(__file__).resolve().parent
for font in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans CN','PingFang SC'):
    if any(f.name==font for f in fm.fontManager.ttflist):break
else:raise RuntimeError('Please install a Simplified Chinese sans font')
ink='#132C41';sub='#4D6076';teal='#007B71';red='#C64E21';blue='#325AA6';violet='#814D93';gray='#75879A';gold='#AB6500'
mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'text.color':ink,'axes.labelcolor':sub,'axes.unicode_minus':False,
    'xtick.color':sub,'ytick.color':sub,'axes.titlecolor':ink,'axes.titleweight':'bold','axes.titlesize':14,'font.size':11,
    'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#C9D4DE','lines.solid_capstyle':'round','figure.facecolor':'white','axes.facecolor':'white'})
D={}
with (loc/'fid.csv').open(encoding='utf8') as f:
    for r in list(csv.reader(f))[1:]:
        D.setdefault(r[0],{})[int(r[1])//1000]=list(map(float,r[2:]))
base=D['source'][0]
style={'XT-10':(red,'o','-'),'VT-10':(teal,'o','-'),'XT-3':(violet,'^','--'),'VT-3':(blue,'s','--'),
       'VT-100':(gold,'D','-.'),'XT-0':(ink,'x','None')}
def chart(r,c,title,subtitle,height=9,top=.775):
    f,aa=plt.subplots(r,c,figsize=(14,height),squeeze=False)
    f.subplots_adjust(top=top,bottom=.92/height,left=.068,right=.972,hspace=.49,wspace=.205 if c==2 else .28)
    f.text(.04,1-.30/height,title,fontsize=20,ha='left',va='top',weight='bold')
    f.text(.04,1-.86/height,subtitle,fontsize=11.2,ha='left',va='top',color=sub)
    return f,aa.flat
def legend(f,handles,y,ncol):
    f.legend(handles=handles,ncol=ncol,loc='upper left',bbox_to_anchor=(.033,y),fontsize=10.7,handlelength=2.1,columnspacing=1.65)
def frame(ax,title,xt=(0,3,6,9,12),yl=None,source=None):
    ax.set_title(title,loc='left',pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DFE6EC',lw=.85)
    ax.set_xticks(xt,[str(x)+'K' if x else '0' for x in xt])
    ax.set_xlim(-xt[-1]*.025,xt[-1]*1.045)
    if yl:ax.set_ylim(yl)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,1.5,2,2.5,3,4,5,6,8,10]))
    ax.tick_params(length=0,pad=6,labelsize=10)
    if source is not None:
        ax.axhline(source,color=gray,lw=1.25,ls=(0,(3,3)))
        ax.plot([0],[source],'o',color=ink,ms=5,zorder=8)
def line(ax,key,j):
    c,m,l=style[key]
    xx=sorted(D[key])
    yy=[D[key][t][j] for t in xx]
    if key!='XT-0':
        ax.plot([0]+xx,[base[j]]+yy,color=c,ls=l,lw=2.4 if l=='-' else 1.9,zorder=3)
    ax.plot(xx,yy,ls='None',marker=m,color=c,ms=7 if m=='x' else 6,mec=c if m=='x' else 'white',mew=1.6 if m=='x' else .85,zorder=6)
def note(ax,x,y,s,c,dx=0,dy=12,ha='center'):
    ax.annotate(s,(x,y),xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',fontsize=10.5,
                color=c,weight='bold',bbox=dict(boxstyle='round,pad=.19',fc='white',ec='none',alpha=.91),zorder=10)
def handle(key,txt):
    c,m,l=style[key]
    return Line2D([],[],color=c,marker=m,ls=l,lw=2,ms=6,label=txt)
def save(f,name,foot):
    f.text(.04,.31/f.get_figheight(),foot,fontsize=10.4,color=sub,va='center')
    f.savefig(loc/(name+'.png'),dpi=150,facecolor='white')
    plt.close(f)
ref=Line2D([],[],color=gray,ls='--',lw=1.4,label='发布起点')
labels={'XT-10':'XT   1e-5 / λ=0.3','VT-10':'VT   1e-5 / λ=0.3','XT-3':'XT   3e-6 / λ=0.1','VT-3':'VT   3e-6 / λ=0.1','VT-100':'VT   1e-4 / λ=0.5','XT-0':'XT   3e-6 / λ=0'}
f,aa=chart(2,2,'L/2   |   XT 的一步最低值出现在 3K，VT 的四步和六步持续改善',
  'ImageNet-256     /     横轴为后训练步数，纵轴为 FID，越低越好。各 NFE 的路径在发布权重上选定，后训练期间保持固定。',9.2,.76)
order=['XT-10','VT-10','XT-3','VT-3','XT-0']
legend(f,[handle(k,labels[k]) for k in order]+[ref],.857,6)
for ax,j,title,yl in zip(aa,[0,2,3,4],['一步','两步  ·  中间点 0.20','四步  ·  固定几何路径','六步  ·  固定几何路径'],[(3.78,4.43),(3.46,4.77),(3.45,4.99),(3.45,4.99)]):
    frame(ax,title,yl=yl,source=base[j])
    for k in order:line(ax,k,j)
    _,k,t=min((row[j],k,t) for k in order for t,row in D[k].items())
    y=D[k][t][j]
    note(ax,t,y,f'{y:.4f}',style[k][0],-1,-12,'right' if t==12 else 'center')
    if j==0:
        note(ax,12,D['XT-10'][12][0],'4.3531',red,-1,13,'right')
        note(ax,12,D['VT-10'][12][0],'3.9904',teal,-1,13,'right')
save(f,'l2-fixed','全局采样 seed 0，每点 50,176 张。点为实测值，连线只表示顺序。3e-6 组没有 3K、9K 读数，λ=0 只在 6K 实测。')

f,aa=chart(2,3,'L/2   |   放大 VT 的差异，单独查看高学习率下的 XT 发散',
  '上排只比较 VT。下排给出均匀两步、VT 一步和失稳的 XT。各图纵轴独立，FID 越低越好。',8.7,.755)
legend(f,[handle(k,labels[k]) for k in ('VT-3','VT-10','VT-100','XT-3','XT-10','XT-0')],.852,6)
for ax,j,title,yl in zip(aa,[2,3,4,1,0],['VT  ·  校准两步','VT  ·  四步','VT  ·  六步','均匀两步  ·  中间点 0.50','VT  ·  一步'],[(3.60,3.80),(3.59,3.83),(3.59,3.83),(3.65,7.05),(3.86,4.14)]):
    frame(ax,title,yl=yl,source=base[j])
    for key in (['XT-3','XT-10','XT-0'] if j==1 else [])+['VT-3','VT-10','VT-100']:line(ax,key,j)
    for key in (['VT-10','VT-3'] if j in (2,3,4) else (['XT-3','VT-10'] if j==1 else ['VT-100','VT-3'])):
        y=D[key][12][j]
        dy=(11 if key=='VT-10' else -12) if j==2 else (11 if key in ['VT-100','XT-3'] or (key=='VT-3' and j!=0) else -12)
        note(ax,12,y,f'{y:.4f}',style[key][0],-1,dy,'right')
ax=aa[5]
frame(ax,'XT  ·  1e-4 / λ=0.5',xt=(0,3,6,9),yl=(-18,406))
for j,(color,m) in enumerate([(red,'o'),(blue,'s'),(violet,'^'),(teal,'D'),(ink,'x')]):
    ax.plot([0,3,6],[base[j],D['XT-100'][3][j],D['XT-100'][6][j]],lw=1.8 if j==0 else 1.15,alpha=1 if j==0 else .65,color=color,marker=m,ms=5,zorder=6 if j==0 else 3)
ax.axvline(8.175,color=ink,ls=':',lw=1.3)
note(ax,3,D['XT-100'][3][0],'195.14',red,-6,14,'right')
note(ax,6,D['XT-100'][6][0],'337.39',red,0,17)
ax.text(8.0,65,'8,175 步停止',fontsize=10,ha='right',color=ink)
save(f,'l2-detail','右下图红点为一步，另外四条为两步均匀、两步校准、四步和六步。8,175 步时 JVP 范数非有限，未产生 9K 和 12K 结果。')

o=json.loads((loc/'legacy.json').read_text())
f,aa=chart(1,2,'L/2   |   早期 XT 实验的一步 FID',
          '历史目标 teacher_hinge     /     采样 seed 0，每点 50,000 张。两批实验的训练起点和 batch 不同。',4.95,.67)
ax=aa[0]
frame(ax,'11 月  ·  从发布权重训练，batch 64',xt=(0,3,6),yl=(3.862,4.038))
y=[o['sit_l2_teacher_hinge_state_lr1e-5_w0.3/source_evaluation'],o['evaluations/step0003000'],o['evaluations/step0006000']]
ax.plot([0,3,6],y,'o-',lw=2.5,color=red)
for x,v in zip([0,3,6],y):note(ax,x,v,f'{v:.4f}',red,0,13,'left' if x==0 else 'right' if x==6 else 'center')
ax=aa[1]
frame(ax,'12 月  ·  从 6K EMA 续训，batch 16',xt=(0,.5,1,1.5),yl=(3.892,3.940))
x1=o['table2_post/l_s500_n1'];x2=o['table2_post/l_s1500_n1'];x0=o['table2_controls/l_s500_n1']
ax.plot([.5,1.5],[x1,x2],color=red,marker='o',lw=2.5)
ax.scatter([.5],[x0],color=ink,marker='x',s=65,zorder=8)
note(ax,.5,x1,f'λ=0.3   {x1:.4f}',red,0,-14)
note(ax,.5,x0,f'λ=0   {x0:.4f}',ink,0,15)
note(ax,1.5,x2,f'{x2:.4f}',red,0,14,'right')
save(f,'l2-legacy','左图固定 LR 1e-5、λ=0.3。右图横轴为新增步数，LR 3e-6。两组的训练 seed 不同，500 步时的差异无法单独归因于 λ。')
