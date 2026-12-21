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
            ts=sorted(t for t in values if t in xticks)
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
 '只展示 3K 至 6K。切换组从 3K 起每 3K 评测。全程 XT 缺测处留空。采样 seed 0，每点 50,176 张。')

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

plot('B','B/2   |   五组 XT 的 24K 消融',
 '同一发布权重起训。图例按 P、LR、λ 排列。实线为零对角组，虚线为 50% 对角组。',[
 ('b2_xt_r0_lr3e-6_w0p1','0%     3e-6       λ=0.1',teal,'-','o'),
 ('b2_xt_r0_lr2p1e-6_w0','0%     2.1e-6    λ=0',blue,'-','s'),
 ('b2_xt_r0_lr2p1e-6_w0p1','0%     2.1e-6    λ=0.1',purple,'-','D'),
 ('b2_xt_r50_lr3e-6_w0p1','50%   3e-6       λ=0.1',gold,'--','^'),
 ('b2_xt_r50_lr3e-6_w0p3','50%   3e-6       λ=0.3',gray,'--','v')],[6,12,18,24],3,
 '横轴为累计后训练步数，纵轴为 FID。固定 Geometric B，采样 seed 0，每点 50,000 张。多步按同一份权重的三档平均名次选择。','B2-five.png')

plot('XL','XL/2   |   四组都测齐的窗口为 3K 和 6K',
 '三条 XT 均为 λ=0.5，学习率随 P 改变。虚线从 λ=0.3 的 3K XT 权重切换到 VT。',[
 ('xl_xt_q50','XT   50%   7.07e-6',teal,'-','o'),
 ('xl_xt_q25','XT   25%   5.77e-6',purple,'-','D'),
 ('xl_xt_q00','XT   0%   5e-6',gold,'-','s'),
 ('xl_vt_from_xt3k_linear_w0p3','XT → VT   75%',blue,'--','^')],[3,6],4,
 '横轴为累计后训练步数，纵轴为 FID。固定几何路径，采样 seed 0，每点 50,176 张。各组只比较共同测齐的两个检查点。','XL2-four.png')

def switch_paths():
    names=['xl_xt_lr1e-5_w0p3','xl_vt_from_xt3k_linear_w0p3','xl_vt_xt3k_continuation']
    by_step={}
    for r in rows:
        t=int(r['step'])//1000
        if t<3 or t%3 or r['arm']!=names[0 if t==3 else 1 if t<=9 else 2]:
            continue
        by_step.setdefault(t,{})[int(r['nfe']),r['route']]=float(r['fid'])
    ts=list(range(3,max(by_step)+1,3))
    fig,axs=plt.subplots(1,2,figsize=(13.3,5.8))
    fig.subplots_adjust(left=.075,right=.965,bottom=.235,top=.70,wspace=.22)
    fig.text(.045,.90,'XL/2   |   切换 VT 后，两步 FID 受中间点影响',weight='bold',size=20)
    fig.text(.045,.82,'3K 是 XT 起点。第 3,001 步切换到 VT，至 4K 将 LR 降至 3e-6。全程 λ=0.3，P=75%。',size=12.5,color=muted)
    for ax,title,spec in zip(axs,['固定路径下的四档 FID','只改变两步的中间点'],[
        [(1,'fixed',coral,'NFE 1','o'),(2,'fixed',blue,'NFE 2','s'),(4,'fixed',gold,'NFE 4','D'),(6,'fixed',teal,'NFE 6','^')],
        [(2,'fixed',blue,'固定 0.25','s'),(2,'uniform',teal,'均匀 0.50','o')]]):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DEE7ED')
        ax.set_title(title,loc='left',size=14,weight='bold',pad=12)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(ts,[str(t)+'K' for t in ts])
        for n,route,c,label,m in spec:
            ys=[by_step.get(t,{}).get((n,route),float('nan')) for t in ts]
            ax.plot(ts,ys,color=c,label=label,marker=m,ls='--' if n==6 else '-',lw=2.4,ms=6.5,mec='white',mew=.65)
            if ax is axs[1]:
                ax.annotate(f'{ys[-1]:.4f}',(ts[-1],ys[-1]),xytext=(-4,11),textcoords='offset points',color=c,ha='right',weight='bold')
        ax.margins(y=.21,x=.05)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.11),ncol=4,frameon=False,fontsize=10.3,columnspacing=1.1)
    fig.text(.045,.036,'横轴为累计后训练步数，纵轴为 FID，越低越好。采样 seed 0，每点 50,176 张。右图两条曲线分别报告，未逐点挑选路径。',color=muted)
    fig.savefig(root/'XL2-paths.png',dpi=145,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

switch_paths()

def b2_progress():
    vals={(r['arm'],int(r['step'])//1000,int(r['nfe']),r['route']):float(r['fid'])
          for r in rows if r['size']=='B'}
    def get(names,t,n,route='fixed'):
        hit=[vals[a,t,n,route] for a in names if (a,t,n,route) in vals]
        assert len(hit)<=1
        return hit[0] if hit else float('nan')
    full=['lr3e-6_w0p1_official_state']
    xt0=['b2_xt_r0_lr3e-6_w0p1','b2_xt_r0_lr3e-6_w0p1_to144','b2_xt_p0_to280']
    for delta in (False,True):
        fig,axs=plt.subplots(2,2,figsize=(13.5,8.5))
        fig.subplots_adjust(left=.083,right=.97,bottom=.121,top=.756,wspace=.20,hspace=.43)
        fig.text(.047,.92,'B/2   |   同一步数加入 Bellman 项后，FID 变化多少' if delta else
                 'B/2   |   全程 XT 的对角采样比例对照',size=20,weight='bold')
        fig.text(.047,.863,'纵轴为 FID(λ=0.1) − FID(λ=0)。零线下方表示 Bellman 的 FID 更低。两种设置分别配对。' if delta else
                 '两组均从 240 轮发布权重起训，LR = 3e-6，λ = 0.1。仅连接已评测的检查点。',size=12,color=muted)
        for ax,n in zip(axs.flat,(1,2,4,6)):
            ax.set_title(f'NFE = {n}',loc='left',weight='bold',size=14,pad=8)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6)
            ax.grid(axis='y',color='#DAE6EE',lw=.85)
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            if delta:
                ax.axhline(0,color=ink,lw=1.05)
                for pos,neg,end,c,m,label in [
                    (full,['lr3e-6_w0_state'],72,blue,'o','P = 75%    LR 3e-6'),
                    (['b2_xt_r0_lr2p1e-6_w0p1'],['b2_xt_r0_lr2p1e-6_w0'],24,gold,'s','P = 0    LR 2.1e-6')]:
                    ts=list(range(6,end+1,6))
                    ys=[get(pos,t,n)-get(neg,t,n) for t in ts]
                    assert all(y==y for y in ys)
                    ax.plot(ts,ys,color=c,marker=m,lw=2.1,ms=6.1,mec='white',mew=.65,label=label)
                ticks=[6,12,18,24,36,48,60,72]
            else:
                for names,start,c,m,ls,label in [
                    (full,6,gray,'s','--','历史 XT   P=75%'),
                    (xt0,6,blue,'D','-','全程 XT   P=0')]:
                    ts=sorted({t for a,t,b,r in vals if a in names and b==n and r=='fixed' and t>=start})
                    ys=[get(names,t,n) for t in ts]
                    ax.plot(ts,ys,color=c,marker=m,ls=ls,lw=2.05,ms=5.1,mec='white',mew=.65,label=label)
                end=max(t for a,t,b,r in vals if a in xt0+full and r=='fixed')
                ticks=[6]+list(range(24,end+1,24))
                if end-ticks[-1]>=9:ticks.append(end)
                ax.set_xlim(0,end+5)
            ax.set_xticks(ticks,[f'{t}K' for t in ticks])
            ax.margins(y=.15)
        fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=2,loc='upper left',
                   bbox_to_anchor=(.04,.844),frameon=False,fontsize=11.5,handlelength=2.6)
        fig.text(.048,.031,'固定 Geometric B，seed 0，每点 50,000 张。仅比较同 LR、同 P、全程 XT 的实测点。不同步数来自同一训练轨迹。' if delta else
                 '纵轴为 FID，越低越好。固定 Geometric B，seed 0，每点 50,000 张。蓝线为 P=0 的当前长训，灰线为独立起训的 P=75% 对照。',size=10.6,color=muted)
        fig.savefig(root/('B2-delta.png' if delta else 'B2-long.png'),dpi=150,bbox_inches='tight',pad_inches=.22)
        plt.close(fig)

b2_progress()

def compare_p():
    fig,axes=plt.subplots(1,2,figsize=(13.3,5.65))
    fig.subplots_adjust(left=.083,right=.968,bottom=.205,top=.704,wspace=.24)
    fig.text(.044,.91,'对角概率   |   从 0% 提高到 50%，哪一组更好？',weight='bold',size=19)
    fig.text(.044,.828,'纵轴为 FID(50%) − FID(0%)。负值表示 50% 更好。两图的步数和纵轴范围不同。',color=muted,size=12)
    for ax,base,half,title in [(axes[0],'b2_xt_r0_lr3e-6_w0p1','b2_xt_r50_lr3e-6_w0p1','B/2   ·   λ=0.1，LR 同为 3e-6'),
                              (axes[1],'xl_xt_q00','xl_xt_q50','XL/2   ·   λ=0.5，LR 随 P 变化')]:
        def series(arm,n):
            return {int(r['step'])//1000:float(r['fid']) for r in rows if r['arm']==arm and int(r['nfe'])==n and r['route']=='fixed'}
        common=sorted(set.intersection(*(set(series(a,n)) for a in [base,half] for n in [1,2,4,6])))
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DAE6EE')
        ax.axhline(0,color=ink,lw=1.2)
        ax.tick_params(length=0,pad=5)
        ax.set_title(title,loc='left',size=13.5,pad=12,weight='bold')
        for n,c,m,ls in [(1,blue,'o','-'),(2,gold,'s','--'),(4,teal,'D','-'),(6,purple,'^',':')]:
            b=series(base,n)
            h=series(half,n)
            delta=[h[t]-b[t] for t in common]
            ax.plot(common,delta,marker=m,ls=ls,color=c,label=f'NFE {n}',lw=2.2,ms=6.7,mec='white',mew=.6)
        ax.set_xticks(common,[str(x)+'K' for x in common])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.margins(x=.1,y=.13)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False,bbox_to_anchor=(.50,.055))
    fig.text(.044,.024,'只比较同模型、同一步数的固定路径。B/2 的并行方式有差异。XL/2 的 LR 分别为 5e-6、7.071e-6。L/2 尚无同条件对照。',size=10.3,color=muted)
    fig.savefig(root/'P-comparison.png',dpi=150,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

compare_p()


def l2_extensions():
    vals = {(r['arm'], int(r['step']) // 1000, int(r['nfe'])): float(r['fid'])
            for r in rows if r['size'] == 'L' and r['route'] == 'fixed'}
    def series(n, parts):
        pts = {}
        for arm in parts:
            for (name, k, budget), value in vals.items():
                if name == arm and budget == n:
                    assert k not in pts or pts[k] == value
                    pts[k] = value
        return pts
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.55))
    fig.subplots_adjust(left=.085, right=.965, bottom=.135, top=.735, wspace=.22, hspace=.44)
    fig.text(.046, .917, 'L/2   |   切换到 VT 后，一步与多步在不同阶段达到最低 FID', weight='bold', size=20)
    fig.text(.046, .866, '横轴为累计后训练步数。固定几何网格，seed 0，每点 50,176 张。圆环标出绿色曲线在切换后的最低 FID。', color=muted)
    vt = ['l_xt_lr1e-5_w0p3', 'l_vt_direct_w0p3', 'l_vt_direct_w0p3_from12k']
    full = ['l_source', 'l_xt_official_r50_w0p1']
    end = max(max(series(1, vt)), max(series(1, full)))
    for ax, n in zip(axes.flat, [1, 2, 4, 6]):
        for parts, c, marker, line, tag in [
                (['l_source', 'l_xt_lr1e-5_w0p3'], gray, 'o', '-', '前 3K XT   P=75%   λ=0.3'),
                (vt, teal, 'o', '-', '3K 后切 VT   P=75%   λ=0.3'),
                (['l_xt_lr1e-5_w0p3','l_vt_direct_w0p1'], gold, '^', '--', '3K 后切 VT   P=75%   λ=0.1'),
                (full, blue, 's', ':', '全程 XT   P=50%   λ=0.1')]:
            pts = series(n, parts)
            ts = range(min(pts), max(pts)+1, 3)
            ax.plot(ts, [pts.get(t, float('nan')) for t in ts], ls=line, label=tag,
                    color=c, marker=marker, ms=6, lw=2.15, markeredgewidth=.7, markeredgecolor='white')
        g = series(n, vt)
        key = min((k for k in g if k > 3), key=g.get)
        ax.scatter([key], [g[key]], s=117, facecolor='none', edgecolor=teal, linewidth=1.35, zorder=5)
        ax.annotate(f'{key}K   {g[key]:.4f}', (key,g[key]), color=teal, weight='bold', xytext=(0,-20),
                    textcoords='offset points', ha='center', fontsize=10.3)
        for parts,c in [(vt,teal), (full,blue)]:
            y = series(n,parts)
            e = max(y)
            ax.annotate(f'{y[e]:.4f}',(e,y[e]),xytext=(7,0),textcoords='offset points',color=c,fontsize=10.4,weight='bold',va='center')
        ax.set_title(f'NFE = {n}', loc='left', weight='bold', size=14, pad=7)
        ax.set_xticks(range(0, end+1, 3), ['0'] + [f'{t}K' for t in range(3, end+1, 3)])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dbe5ee', lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.margins(y=.235)
        ax.set_xlim(-.8,27.5)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=4, loc='upper center',
               frameon=False, fontsize=10.4, bbox_to_anchor=(.51,.843), columnspacing=1.3)
    fig.text(.046,.042,'0 为发布权重。两条 VT 线从同一份 3K XT 直接降至 3e-6。蓝线从起点用 3e-6，19,535 步触发保护，最后一次完整评测为 18K。',color=muted,size=10.6)
    fig.savefig(root/'L2-extensions.png', dpi=130, bbox_inches='tight', pad_inches=.2)
    plt.close(fig)

l2_extensions()

def l2_vt_detail():
    arms=['l_xt_lr1e-5_w0p3','l_vt_direct_w0p3','l_vt_direct_w0p3_from12k']
    vals={(int(r['step'])//1000,int(r['nfe']),r['route']):float(r['fid']) for r in rows if r['arm'] in arms}
    ts=list(range(3,25,3))
    fig,axs=plt.subplots(1,2,figsize=(13.6,5.5))
    fig.subplots_adjust(left=.073,right=.963,top=.712,bottom=.234,wspace=.21)
    fig.text(.042,.891,'L/2   |   同一条 XT → VT 轨迹，后半程的两步 FID 取决于中间点',size=19,weight='bold')
    fig.text(.043,.804,'3K 为 XT 权重。之后切换到 VT 并直接降至 LR 3e-6，λ=0.3，P=75%。每点 50,176 张，评测 seed 0。',color=muted,size=12)
    for i,(ax,title,spec) in enumerate(zip(axs,['固定网格下各档 FID 的最低点','同一份权重，两条两步路径'],[
        [(1,'fixed',coral,'NFE 1','o','-'),(2,'fixed',blue,'NFE 2','s','-'),(4,'fixed',gold,'NFE 4','D','-'),(6,'fixed',teal,'NFE 6','^','--')],
        [(2,'fixed',blue,'固定 0.20','s','-'),(2,'uniform',teal,'均匀 0.50','o','-')]])):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#DEE7ED')
        ax.set_axisbelow(True)
        ax.set_title(title,loc='left',size=13.5,weight='bold',pad=11)
        ax.set_xticks(ts,[str(t)+'K' for t in ts])
        ax.set_xlim(2,25)
        for n,route,c,lab,m,ls in spec:
            vs=[vals[k,n,route] for k in ts]
            ax.plot(ts,vs,marker=m,color=c,ls=ls,label=lab,lw=2.25,ms=6.5,mew=.6,mec='white')
            if i==0:
                k=ts[vs.index(min(vs))]
                ax.scatter(k,min(vs),s=107,facecolor='none',edgecolor=c,zorder=7,lw=1.25)
            else:
                ax.annotate(f'{vs[-1]:.4f}',(24,vs[-1]),xytext=(0,11 if route=='uniform' else -19),textcoords='offset points',ha='right',color=c,weight='bold')
        if i==0:
            for x,y,l,c,offset in [(6,vals[6,1,'fixed'],'6K',coral,(-14,-29)),(12,vals[12,2,'fixed'],'12K',blue,(0,-20)),(15,vals[15,6,'fixed'],'15K',teal,(1,13))]:
                ax.annotate(l,(x,y),xytext=offset,textcoords='offset points',size=10.5,ha='center',color=c,weight='bold')
        ax.margins(y=.195)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.117),frameon=False,ncol=4,fontsize=10.4,columnspacing=1.2)
    fig.text(.043,.034,'左图四步与六步几乎重合，均在 15K 最低。右图 12K 后两条线方向相反，固定路径在每次比较中仍然更低。',color=muted,size=11)
    fig.savefig(root/'L2-vt-detail.png',dpi=145,bbox_inches='tight',pad_inches=.21)
    plt.close(fig)

l2_vt_detail()

def l2_diagonal():
    fig,axs=plt.subplots(2,2,figsize=(13.5,8.9))
    fig.subplots_adjust(left=.070,right=.974,bottom=.136,top=.785,wspace=.19,hspace=.43)
    fig.text(.037,.925,'L/2   |   全程 XT 的对角采样比例',size=21,weight='bold')
    fig.text(.038,.878,'ZhuYu 140 epoch 起点    ·    LR = 3e-6    ·    λ = 0.1    ·    训练 seed 137    ·    评测 seed 0    ·    每点 50,176 张，FID 越低越好',size=12,color=muted)
    for ax,n in zip(axs.flat,(1,2,4,6)):
        vals={(r['arm'],int(r['step'])//1000):float(r['fid']) for r in rows if r['size']=='L' and int(r['nfe'])==n and r['route']=='fixed'}
        origin=vals['l_source',0]
        bluepts={s:v for (a,s),v in vals.items() if a=='l_xt_official_r50_w0p1'}
        orangepts={s:v for (a,s),v in vals.items() if a in ('l_xt','l_xt_long')}
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#E2EAF0',lw=.8)
        ax.tick_params(length=0,pad=6)
        ax.set_title('NFE = '+str(n),loc='left',weight='bold',size=14,pad=6)
        ax.set_xticks([0,3,6,9,12,15,18],['0','3K','6K','9K','12K','15K','18K'])
        ax.set_xlim(-.6,20.5)
        ymin=min(*bluepts.values(),origin)
        ymax=max(*bluepts.values(),origin)
        ax.set_ylim(ymin-.21*(ymax-ymin),ymax+.18*(ymax-ymin))
        for s in (6,12):
            ax.axvspan(s-.37,s+.37,facecolor='#F2F5F8',zorder=-1)
        for pts,c,m,ls,label in [(bluepts,blue,'o','-','P(r=t) = 50%'),(orangepts,gold,'D','--','P(r=t) = 75%')]:
            x=sorted(pts)
            ax.plot(x,[pts[t] for t in x],color=c,marker=m,ls=ls,ms=7,mec='white',mew=.8,lw=2.25,label=label,zorder=4)
            for s in x:
                if s in (6,12) or (s==3 and n==1) or s==18:
                    dx,dy=(9,0) if s==18 else (-5,14) if s in (6,12) and c==blue else (4,-16)
                    ax.annotate(f'{pts[s]:.4f}',(s,pts[s]),xytext=(dx,dy),textcoords='offset points',ha='left' if s==18 else 'center',va='center',color=c,size=10.6,weight='bold',zorder=5)
        ax.axhline(origin,ls=':',lw=1.4,color=gray)
        ax.plot([0],[origin],marker='s',color=gray,ms=6,ls='',label='发布权重')
        ax.annotate(f'{origin:.4f}',(0,origin),xytext=(4,11),textcoords='offset points',color=muted,fontsize=10.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=3,loc='upper right',bbox_to_anchor=(.977,.975),frameon=False,fontsize=12)
    fig.text(.039,.043,'灰色竖带标出两组都有评测的 6K 和 12K。多步使用 L/2 固定路径。50% 组在 19,535 步停止，最后一次 FID 在 18K。',color=muted,size=11.4)
    fig.savefig(root/'L2-diagonal.png',dpi=155,bbox_inches='tight',pad_inches=.17)
    plt.close(fig)

l2_diagonal()
