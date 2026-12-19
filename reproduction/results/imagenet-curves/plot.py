"""Rebuild the ImageNet figures from fid.csv using Python 3 and Matplotlib."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FormatStrFormatter

root=Path(__file__).resolve().parent
fonts={f.name for f in fm.fontManager.ttflist}
zh=next((s for s in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','SimHei'] if s in fonts),None)
if not zh:
    raise RuntimeError('Install Noto Sans CJK SC or another Simplified Chinese font.')
ink,muted,teal,coral,blue,gold,gray,purple='#142E45','#4C6277','#007567','#BB3E43','#2B60AB','#B8680C','#74899B','#83489C'
mpl.rcParams.update({'font.family':[zh,'DejaVu Sans'],'font.size':11.5,'axes.unicode_minus':False,
                     'text.color':ink,'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted,
                     'lines.solid_capstyle':'round','axes.formatter.useoffset':False})
with (root/'fid.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))

def plot(size,title,subtitle,specs,xticks,ncol,foot,filename=None):
    fig,axs=plt.subplots(2,2,figsize=(13.3,9.2))
    fig.subplots_adjust(left=.075,right=.968,bottom=.116,top=.734,wspace=.21,hspace=.44)
    fig.text(.045,.925,title,weight='bold',size=21)
    fig.text(.045,.875,subtitle,size=12.5,color=muted)
    fig.text(.045,.03,foot,size=11,color=muted)
    handles=[]
    for ax,n in zip(axs.flat,(1,2,4,6)):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DEE7ED',lw=.9)
        ax.tick_params(length=0,pad=6)
        ax.set_title(f'NFE = {n}',loc='left',pad=10,weight='bold',size=14)
        ax.set_xticks(xticks,[f'{s}K' for s in xticks])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f' if size=='B' else '%.2f'))
        ax.set_xlim(xticks[0]-.08*(xticks[-1]-xticks[0]),xticks[-1]+.08*(xticks[-1]-xticks[0]))
        for arm,label,c,style,m in specs:
            values={int(r['step'])//1000:float(r['fid']) for r in rows if r['size']==size and r['arm']==arm
                    and int(r['nfe'])==n and r['route']=='fixed'}
            if not values:continue
            if size=='L' or arm.startswith('xl_vt_from_'):
                prefix=next(float(r['fid']) for r in rows if r['arm']==size.lower()+'_xt_lr1e-5_w0p3' and r['step']=='3000'
                            and int(r['nfe'])==n and r['route']=='fixed')
                values[3]=prefix
            if size=='XL' and arm=='xl_xt_lr1e-5_w0p3':
                values[5]=float('nan')
            ts=sorted(values)
            line,=ax.plot(ts,[values[t] for t in ts],ls=style,marker=m,lw=2.4,ms=6.5,label=label,
                          color=c,mec='white',mew=.7)
            if n==1:handles.append(line)
        if size=='L':
            ax.scatter([3],[prefix],color=ink,edgecolor='white',s=74,zorder=6)
        ax.margins(y=.16)
    fig.legend(handles=handles,ncol=ncol,loc='upper left',frameon=False,bbox_to_anchor=(.039,.847),
               columnspacing=1.55,handlelength=2.5,fontsize=11.2)
    fig.savefig(root/(filename or size+'2.png'),dpi=145,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

plot('B','B/2   |   降低对角比例后，多步 FID 更低','XT，LR = 3e-6。实线为 P = 50%，虚线为 P = 75%。相同颜色表示相同的 λ。',[
 ('b2_xt_r50_lr3e-6_w0p1','50%   λ=0.1',teal,'-','o'),
 ('lr3e-6_w0p1_official_state','75%   λ=0.1',teal,'--','s'),
 ('b2_xt_r50_lr3e-6_w0p3','50%   λ=0.3',blue,'-','o'),
 ('lr3e-6_w0p3_state','75%   λ=0.3',blue,'--','s'),
 ('lr3e-6_w0_state','75%   λ=0',gray,':','D')],[6,12,18,24],5,
 '横轴为累计后训练步数，纵轴为 FID，越低越好。固定 Geometric B，采样 seed 0，每点 50,000 张。')
spec=[]
for k,label,c in [('linear_w0p3','线性降 LR，λ=0.3',blue),('direct_w0p3','直接降 LR，λ=0.3',teal),('direct_w0p1','直接降 LR，λ=0.1',gold)]:
    for mode,style,m in [('vt','-','o'),('xt','--','s')]:
        spec.append(('l_'+mode+'_'+k,mode.upper()+'   '+label,c,style,m))
plot('L','L/2   |   从同一份 3K 权重继续训练','共同起点为 XT，LR = 1e-5，λ = 0.3。3K 后实线切到 VT，虚线继续 XT，目标 LR 均为 3e-6。',spec,[3,6,9,12],3,
     '横轴为累计后训练步数，纵轴为 FID。黑点属于切换前的 XT。固定几何路径，采样 seed 0，每点 50,176 张。')
plot('XL','XL/2   |   从 3K 的 XT 切到 VT 后，一步与多步走势分开','起始 LR = 1e-5，λ = 0.3，P = 75%。切换组从 3K 到 4K 线性降至 3e-6，另外两组维持原学习率。',[
 ('xl_xt_lr1e-5_w0p3','全程 XT',coral,'--','s'),
 ('xl_vt_lr1e-5_w0p3','全程 VT',blue,'-','o'),
 ('xl_vt_from_xt3k_linear_w0p3','3K XT → VT',teal,'-','D')],[3,4,5,6],3,
 '横轴为累计后训练步数，纵轴为 FID。切换组只有 3K 起点与 6K 结果。全程 XT 缺测处留空。采样 seed 0，每点 50,176 张。')

plot('B','B/2   |   去掉对角样本后，Bellman 的一步优势只出现在中段',
 '从 240 轮发布权重开始，XT，P = 0，LR = 2.1e-6。两组在 24K 的四档 FID 均由 λ = 0 领先。',[
 ('b2_xt_r0_lr2p1e-6_w0','纯 MeanFlow   λ=0',blue,'--','s'),
 ('b2_xt_r0_lr2p1e-6_w0p1','Bellman   λ=0.1',teal,'-','o')],[6,12,18,24],2,
 '横轴为累计后训练步数，纵轴为 FID，越低越好。固定 Geometric B，采样 seed 0，每点 50,000 张。','B2-zero.png')

controls=[
 ('xl_xt_lr1e-5_w0p5','XT   1e-5   λ=0.5',gold,'-','o'),
 ('xl_vt_lr1e-5_w0p5','VT   1e-5   λ=0.5',gold,'--','s'),
 ('xl_xt_lr3e-6_w0p5','XT   3e-6   λ=0.5',purple,'-','o'),
 ('xl_vt_lr3e-6_w0p5','VT   3e-6   λ=0.5',purple,'--','s'),
 ('xl_xt_lr3e-6_w0p3','XT   3e-6   λ=0.3',teal,'-','o'),
 ('xl_vt_lr3e-6_w0p3','VT   3e-6   λ=0.3',teal,'--','s'),
 ('xl_vt_lr1e-5_w0p3','VT   1e-5   λ=0.3',blue,'--','D')]
plot('XL','XL/2   |   橙色 XT 的一步 FID 上升，多步 FID 持续下降',
 '从发布权重开始，P = 75%。图中七组均测齐 3K 至 6K。实线为 XT，虚线为 VT，颜色区分 LR 和 λ。',
 controls,[3,4,5,6],4,
 '横轴为累计后训练步数，纵轴为 FID，越低越好。固定几何路径，两步中间点为 0.25，采样 seed 0，每点 50,176 张。','XL2-controls.png')
