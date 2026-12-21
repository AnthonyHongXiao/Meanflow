"""Rebuild historical two-NFE diagnostics from aggregated public data."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
fonts={f.name for f in fm.fontManager.ttflist}
zh=next(s for s in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','SimHei'] if s in fonts)
ink,muted,blue,red,gold,teal,gray='#132C42','#465E71','#1C58A5','#BD3D45','#AB6202','#007F73','#637587'
mpl.rcParams.update({'font.family':[zh,'DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,
 'text.color':ink,'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted,'lines.solid_capstyle':'round','axes.formatter.useoffset':False})
D=json.loads((root/'diagnostics.json').read_text(encoding='utf8'))
for size in ('l','xl'):
 xl=size=='xl'
 a=D['arms']
 base=D['source'][size]
 spec=[
 ('3K XT → VT · P=75%',blue,'o',[(size+'_xt_lr1e-5_w0p3',0,3000)]+
 ([('xl_vt_from_xt3k_linear_w0p3',3000,9000),('xl_vt_xt3k_continuation',9000,24000)] if xl else
 [('l_vt_direct_w0p3',3000,12000),('l_vt_direct_w0p3_from12k',12000,24000)])),
 ('XT · P=50%',red,'s',[(('xl_xt_q50' if xl else 'l_xt_official_r50_w0p1'),0,24000)])]
 if xl:
  spec+=[('XT · P=25%',gold,'D',[('xl_xt_q25',0,24000)]),('XT · P=0',teal,'^',[('xl_xt_q00',0,24000)])]
 else:
  spec+=[('XT · P=75%',gold,'D',[('l_xt_lr1e-5_w0p3',0,12000)])]
 fig,ax=plt.subplots(3,2,figsize=(13.6,10.35))
 fig.subplots_adjust(left=.068,right=.974,bottom=.113,top=.79,wspace=.16,hspace=.47)
 fig.text(.044,.939,('XL/2   |   一步 FID 升幅在缩小，两步对路径敏感' if xl else 'L/2   |   一步 FID 回升时，Bellman 损失仍在下降'),size=21,weight='bold')
 fig.text(.046,.899,'历史消融    /    每点 50,176 张    /    seed 0    /    两步实线中间点 '+('0.25' if xl else '0.20')+'    /    横轴为累计后训练步数（K）',color=muted,size=12)
 legend=[Line2D([0],[0],color=c,marker=m,lw=2.4,label=name) for name,c,m,_ in spec]
 legend+=[Line2D([0],[0],color=blue,ls='--',lw=2,label='切换组两步 · 0.50'),Line2D([0],[0],color=gray,ls=':',lw=1.9,label='发布权重 FID')]
 fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.037,.878),ncol=len(legend),frameon=False,columnspacing=1.32,handlelength=2.3,fontsize=11.4)
 titles=['一步 FID  ↓','两步 FID  ↓','总损失  ·  主损失 + λ × Bellman','Bellman 损失  ·  未乘 λ，单位 10⁻³','梯度范数  ·  裁剪前','JVP 范数']
 for i,axis in enumerate(ax.flat):
  axis.set_title(titles[i],loc='left',size=13.4,pad=9,weight='bold')
  axis.set_xticks(range(0,25,3));axis.set_xlim(-.2,24.6)
  axis.tick_params(length=0,pad=6,labelsize=10.5)
  axis.grid(axis='y',color='#DAE3EC',lw=.85);axis.set_axisbelow(True)
  axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
  axis.spines[['top','left','right']].set_visible(False)
  axis.spines['bottom'].set_color('#CAD6E0')
  axis.margins(y=.13)
  if i<2:
   axis.axhline(base[i],color=gray,ls=':',lw=1.7)
   axis.plot(0,base[i],'o',ms=6,c=gray,clip_on=False)
  for k,(name,c,m,segs) in enumerate(spec):
   fid=i<2
   rows=[q for n,lo,hi in segs for q in a[n]['fid' if fid else 'm'] if lo<q[0]<=hi and (fid or q[0]%1000==0) and (i!=3 or q[0]>1000)]
   x=[q[0]/1000 for q in rows]
   y=[q[[1,2,1,3,5,6][i]]*(1000 if i==3 else 1) for q in rows]
   if fid:
    x=[0]+x;y=[base[i]]+y
   axis.plot(x,y,lw=2.4 if fid else 2.05,c=c,marker=m,mec='white',mew=.6,ms=6.8 if fid else 4.6,zorder=6-k)
   if i==1 and k==0:
    axis.plot(x,[base[2]]+[q[4] for q in rows],c=c,lw=1.95,ls='--',marker='.',ms=7,zorder=2)
  if i<2 and xl:
   axis.text(.965 if i==0 else .04,.21 if i==0 else .88,('12K 异常值  28.56、35.97' if i==0 else '12K 异常值  30.27'),transform=axis.transAxes,ha='right' if i==0 else 'left',va='center',fontsize=10,color=red,bbox=dict(boxstyle='round,pad=.25',fc='white',ec='none',alpha=.94))
  if not xl and i==0:
   axis.annotate('9K 续训起点',xy=(9,3.831201),xytext=(11,4.12),color=blue,size=10,arrowprops=dict(arrowstyle='->',color=blue))
 fig.text(.047,.055,'损失和范数取每 1K 日志的中位数。XT 的总损失受对角比例影响。蓝线在 3K 后切换目标，虚线只更改两步路径。',color=muted,size=11.1)
 fig.text(.047,.025,('12K 时 XT 的 P=50%、25% 一步 FID 已达 28.56、35.97。异常值在图中标注，未拉伸纵轴。P=0 的正式评测到 6K。' if xl else 'XT、P=50% 在 19,535 步触发保护。FID 曲线只连实测点，最后一处为 18K。图中未加入新一轮逐权重搜索结果。'),color=muted,size=11.1)
 fig.savefig(root/(size+'-diagnostics.png'),dpi=160,facecolor='white')
 plt.close(fig)
def comparison():
    fig,ax=plt.subplots(1,2,figsize=(13.6,5.95))
    fig.subplots_adjust(left=.064,right=.97,bottom=.31,top=.718,wspace=.18)
    fig.text(.043,.897,'同一份权重能否同时改善一步与两步？',size=20,weight='bold')
    fig.text(.045,.819,'旧固定路径  /  取两档 FID 相对各自发布起点的较大变化。零线下方代表两档都有改善。',size=12.5,color=muted)
    cases=[
      [('直接降 LR · λ=0.3',blue,'o','l_vt_direct_w0p3'),('线性降 LR · λ=0.3',gold,'D','l_vt_linear_w0p3'),('直接降 LR · λ=0.1',teal,'s','l_vt_direct_w0p1')],
      [('XT · P=50%',red,'s','xl_xt_q50'),('XT · P=25%',gold,'D','xl_xt_q25'),('XT · P=0',teal,'^','xl_xt_q00'),('3K XT → VT',blue,'o','xl_vt_from_xt3k_linear_w0p3')]]
    for i,axis in enumerate(ax):
        size=['l','xl'][i]
        src=D['source'][size]
        axis.set_title(['L/2   ·   共同 3K 起点切 VT','XL/2   ·   独立 XT 与切换组'][i],loc='left',size=14,pad=10,weight='bold')
        axis.set_xticks([3,6,9] if i else [3,6,9,12],['3K','6K','9K'] if i else ['3K','6K','9K','12K'])
        axis.set_xlim(2.4,9.6 if i else 12.6)
        axis.set_ylim((-5,42) if i else (-3.3,6.6))
        axis.axhspan(-6,0,facecolor='#E5F5F1',zorder=-2)
        axis.tick_params(length=0,pad=7)
        axis.grid(axis='y',color='#DDE6ED',lw=.85);axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.axhline(0,ls=':',c=gray,lw=1.6)
        axis.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y,pos:f'{y:g}%'))
        for j,(label,c,marker,n) in enumerate(cases[i]):
            dat=D['arms'][n]['fid'][:]
            if dat[0][0]==6000:dat.insert(0,D['arms'][size+'_xt_lr1e-5_w0p3']['fid'][0])
            t=[f[0]/1000 for f in dat]
            y=[100*(max(f[1]/src[0],f[2]/src[1])-1) for f in dat]
            axis.plot(t,y,marker=marker,ms=7,lw=2.4,c=c,label=label,markeredgecolor='white',mew=.75,zorder=7-j,ls=['-','--','-.',':'][j])
        axis.legend(loc='upper left',bbox_to_anchor=(-.025,-.158),ncol=2,frameon=False,columnspacing=1.3,fontsize=11)
    ax[0].annotate('9K 直接降 LR   −2.34%',xy=(9,-2.3425),xytext=(3.4,-2.46),color=blue,weight='bold',arrowprops=dict(arrowstyle='->',color=blue))
    ax[1].text(3,29,'3K 三组 XT 都在零线下\n6K 后没有维持双档优势',color=muted,size=11)
    fig.text(.043,.046,'历史 FID-50K，seed 0。L/2 中间点 0.20，XL/2 中间点 0.25。XL/2 的三条 XT 学习率不同，P=0 只测齐至 6K。',color=muted,fontsize=11.3)
    fig.savefig(root/'joint-history.png',dpi=160)
    plt.close(fig)
comparison()
