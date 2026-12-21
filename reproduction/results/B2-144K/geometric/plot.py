"""Compare paired B/2 NFE=2 fixed-grid FID with independently calibrated grids."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
from paths import grid,search
root=Path(__file__).resolve().parent
def audit(data):
    assert (data["count"],data["confirmation_seed"],data["repeat_seed"])==(50000,0,1)
    assert (data["screen_count"],data["screen_seed"])==(8192,19)
    for v in data["rows"]:
        n=v["nfe"]
        screens=iter(v["screen"])
        def replay(g,s,b):
            path,fid=next(screens)
            assert path==g and s==19 and b==8192
            return dict(grid=path,fid=fid,seed=s,samples=b)
        best=search(n,replay)
        assert best["grid"]==v["grid"] and next(screens,None) is None
        assert v["fixed_grid"]==grid(n) and v["reused"]==(v["grid"]==grid(n))
        if v["reused"]:assert v["seed0"]==v["fixed_fid"]
    rows=sorted([r for r in data["rows"] if r["nfe"]==2 and 90000<=r["step"]<=102000],key=lambda r:r["step"])
    assert [r["step"] for r in rows]==[90000,96000,102000]
    return rows
def draw(data):
    rows=audit(data)
    x=[90,96,102]
    colors=['#5B7088','#1D5AAB','#007F71']
    fonts={f.name for f in fm.fontManager.ttflist}
    font=next(t for t in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','WenQuanYi Zen Hei','SimHei'] if t in fonts)
    ink='#132F49';muted='#496177'
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':11.5,'axes.unicode_minus':False,
        'text.color':ink,'axes.titlecolor':ink,'ytick.color':muted,'xtick.color':muted})
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.85))
    fig.subplots_adjust(left=.078,right=.964,bottom=.259,top=.702,wspace=.275)
    fig.text(.045,.887,'ImageNet B/2   |   两步 FID 在 90K 之后如何变化？',size=21,weight='bold')
    h='     /     '.join(f"{k}K   h = {r['grid'][1]:.6f}".rstrip('0').rstrip('.') for k,r in zip(x,rows))
    fig.text(.046,.814,'Geometric Rollout     '+h,color=muted,size=12)
    def series(k):
        return [r[k] for r in rows]
    def curve(ax,k,label,idx,marker,style,delta=False):
        y=series(k)
        if delta:y=[v-y[0] for v in y]
        ax.plot(x,y,label=label,color=colors[idx],marker=marker,ls=style,ms=9 if idx==0 else 7,lw=2.35,mec='white',mew=.65)
    a,b=axes
    for ax,title in zip(axes,['同一评测种子的绝对 FID  ↓','相对各自 90K 的 FID 变化  ↓']):
        ax.set_title(title,loc='left',pad=13,size=14,weight='bold')
        ax.spines[:].set_visible(False);ax.grid(axis='y',color='#dce5ec',lw=.85);ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
        ax.set_xticks(x,[str(t)+'K' for t in x]);ax.set_xlim(89,103)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'));ax.margins(y=.24)
    curve(a,'fixed_fid','固定 h = 0.36，seed 0',0,'s','--')
    curve(a,'seed0','逐权重搜索，seed 0',1,'o','-')
    for t,y in zip(x,series('seed0')):
        a.annotate(f'{y:.4f}',(t,y),xytext=(0,-18),textcoords='offset points',ha='center',color=colors[1],weight='bold')
    b.axhline(0,ls=':',color=muted,lw=1)
    curve(b,'seed0','搜索后，seed 0',1,'o','-',True)
    curve(b,'seed1','同一路径，seed 1',2,'D','--',True)
    for ax in axes:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=10.6)
    fig.text(.043,.043,'全程 XT，P = 0，LR = 3e-6，λ = 0.1。每份权重用 seed 19、8,192 张筛选九个候选点。锁定 h 后，每个正式种子各生成 50,000 张。',size=10.8,color=muted)
    fig.savefig(root/'B2-rollout-90-102K.png',dpi=165)
    plt.close(fig)
if __name__=='__main__':
    draw(json.loads((root/'confirmed.json').read_text(encoding='utf8')))
