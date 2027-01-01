"""Matched effects on B/2, full continuations and schedule checks in the appendix."""
from statistics import mean
from b2_curves import plt, Line2D, frame, save, INK, NAVY, SLATE, TEAL, BLUE, GOLD, PURPLE
from matplotlib.patches import Patch
from pairs import read, trunc
from beta_effect import paired_scores


def effects():
    """Compare positive beta with the matching pure-base run on the same grid."""
    a, _ = paired_scores()
    for r in read("imagenet"):
        if (r["model"], r["base"]) != ("B", "iMF") or float(r["p"]) != .5 or int(r["step"]) > 24000:
            continue
        assert int(r["samples"]) == 50000 and float(r["lr"]) == 3e-6
        for n,k in enumerate(["fid1","fixed_h036_fid2"], 1):
            key = .5, int(r["step"])//1000, n, float(r["beta"])
            assert key not in a
            a[key] = float(r[k])
    specs = [(.75, BLUE, r"MF, $P=75\%$"),
             (0., TEAL, r"MF, $P=0\%$"),
             (.5, PURPLE, r"iMF$_{\mathrm{sb}}$, $P=50\%$")]
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.14))
    fig.subplots_adjust(left=.086, right=.991, top=.767, bottom=.21, wspace=.214)
    for n, ax in enumerate(axs, 1):
        frame(ax, zero=True)
        ax.set_ylim(*[(-.116, .104), (-.011, .037)][n-1])
        ax.set_yticks([-.1, -.05, 0, .05, .1] if n==1 else [-.01, 0, .01, .02, .03])
        ax.set_xlim(2.5, 75)
        ax.set_xticks(range(6, 73, 6))
        ax.set_xlabel("Post-training updates (thousands)", labelpad=3)
        ax.set_title([r"\textbf{(a) NFE 1}", r"\textbf{(b) NFE 2} \enspace $h=0.36$"][n-1], pad=5)
        # Only P=75% has a control after 24k. Keep all bar centres within each group.
        ax.axvline(27, ls=(0,(2,2)), color="#8B98A4", lw=.62)
        for j,(p,c,_) in enumerate(specs):
            xs = list(range(6, 73 if p==.75 else 25, 6))
            ds = [a[p,t,n,.1] - a[p,t,n,0] for t in xs]
            assert all(ax.get_ylim()[0] < d < ax.get_ylim()[1] for d in ds)
            if p==.5:
                assert sum(d<0 for d in ds)==(2 if n==1 else 3)
            xx = [t+(j-1)*1.65 if t<=24 else t for t in xs]
            ax.bar(xx, ds, width=[1.4 if t<=24 else 2.5 for t in xs], color=c, lw=0, zorder=3)
            if p==.75:
                assert round(ds[3], 3) == (-.104 if n==1 else .005)
        lo,hi=ax.get_ylim()
        ax.axhspan(lo,0,color="#E5F4F1",zorder=-1)
        ax.axhspan(0,hi,color="#F9F2EB",zorder=-1)
        ax.text(52, -.079 if n==1 else -.006, r"$\beta=0.1$ better",
                ha="center", va="center", color=TEAL, fontsize=8.1)
        ax.text(48 if n==1 else 36, .085 if n==1 else .032, r"$\beta=0$ better",
                ha="center", va="center", color="#89471F", fontsize=8.1)
    axs[0].set_ylabel(r"$\Delta$FID vs. $\beta=0$", labelpad=3)
    fig.legend(handles=[Patch(facecolor=c,label=label) for _,c,label in specs],
               loc="center", bbox_to_anchor=(.527, .953), ncol=3, frameon=False,
               fontsize=8.9, handlelength=1.45, handletextpad=.5, columnspacing=2.3)
    save(fig, "matched.pdf")


def continuations():
    start, = [r for r in read("starts") if r["id"]=="B"]
    bb = [r for r in read("imagenet") if (r["model"],r["base"])==("B","MF")
          and float(r["p"])==0 and float(r["beta"])==.1 and float(r["lr"])==3e-6]
    assert len(bb)==34 and all(r["samples"]=="50000" for r in bb)
    series = [(0.,float(start["fid1"]),float(start["fid2"]),float(start["h"]))] + [
        (int(r["step"])/1000,float(r["fid1"]),float(r["fixed_h036_fid2"]),.36) for r in bb]
    ll = [(int(r["step"])/1000,float(r["fid1"]),float(r["fid2"]),float(r["h"])) for r in read("l2_120k")]
    assert len(ll)==42 and ll[0][3]==.2 and series[0][3]==.4
    assert [trunc(t) for row in [series,ll] for t in row[-1][1:3]]==["5.79","4.82","3.87","3.23"]
    assert [r[0] for r in ll if r[3]!=.297585]==[0,3,6,9,12,108]
    assert min(x for x,y,_,_ in ll if y < ll[0][1]) == 108
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.25), sharey=True)
    fig.subplots_adjust(left=.083, right=.985, bottom=.2, top=.786, wspace=.105)
    specs = [(1,NAVY,"-"), (2,TEAL,(0,(3.6,1.65)))]
    for pos,(ax,values) in enumerate(zip(axes,[series,ll])):
        frame(ax, zero=True)
        xx = [r[0] for r in values]
        assert xx==sorted(set(xx))
        ax.set_ylim(-.555,.261)
        ax.set_yticks([-.5,-.4,-.3,-.2,-.1,0,.1,.2])
        ax.set_xlim(0,xx[-1]*1.22)
        ax.set_xticks([0,40,80,120,160,200] if not pos else [0,24,48,72,96,120])
        ax.set_xlabel("Post-training updates (thousands)", labelpad=3)
        ax.set_title([r"\textbf{(a) SiT-B/2} \enspace MF, $P=0\%$",
                      r"\textbf{(b) SiT-L/2} \enspace iMF$_{\mathrm{sb}}$, $P=50\%$"][pos], pad=5)
        for j,c,ls in specs:
            dy = [v[j]-values[0][j] for v in values]
            assert all(ax.get_ylim()[0] < v < ax.get_ylim()[1] for v in dy)
            ax.plot(xx, dy, ls=ls, lw=1.34, color=c, zorder=2)
            ax.scatter(xx[-1],dy[-1],color=c,s=13,lw=0,zorder=4)
            yoff = 0 if pos else (3.6 if j==1 else -3.6)
            ax.annotate("$%+.3f$"%dy[-1], (xx[-1],dy[-1]), xytext=(4,yoff),
                        textcoords="offset points",color=c,fontsize=8.9,va="center")
        ax.scatter(0,0,s=15,lw=0,color="black",zorder=4,clip_on=False)
        if pos:
            t, y, _, _ = next(r for r in ll if r[0]==108)
            ax.annotate("108k", (t,y-ll[0][1]), xytext=(112,.125), ha="center", color=INK,
                        size=8.2, arrowprops=dict(arrowstyle="-",color=INK,lw=.55,shrinkB=2))
    axes[0].set_ylabel(r"$\Delta$FID from release", labelpad=3)
    fig.legend(handles=[Line2D([],[],color=c,lw=1.55,ls=ls,label=f"NFE {i}") for i,c,ls in specs],
               loc="center", bbox_to_anchor=(.523,.963), ncol=2, frameon=False, handlelength=2.2,
               handletextpad=.55)
    save(fig, "continuations.pdf")


def robustness():
    """Compare whole training settings at every common grid, then vary beta alone."""
    rows=read('b2_72k')
    q={(float(r['p']),float(r['beta']),int(r['nfe']),int(r['step'])//1000):float(r['fid']) for r in rows}
    assert len(q)==len(rows)==192
    assert all((int(r['samples']),int(r['eval_seed']),float(r['lr']))==(50000,0,3e-6) for r in rows)
    assert all(len({r['grid'] for r in rows if int(r['nfe'])==n})==1 for n in (1,2,4,6))
    colors=[NAVY, TEAL, BLUE, GOLD]
    styles=['-',(0,(4.5,1.7)),(0,(2.1,1.35)),(0,(1.,1.2))]
    fig,axes=plt.subplots(1,2,figsize=(6.75,2.38),sharey=True)
    fig.subplots_adjust(left=.091,right=.989,top=.716,bottom=.188,wspace=.11)
    tt=list(range(6,73,6))
    for j,(ax,ref,new,title) in enumerate(zip(axes,[(.75,0),(.75,.3)],[(0,.1),(.75,.1)],
            [r'\textbf{(a)} $(P,\beta): (75\%,0)\to(0\%,0.1)$',r'\textbf{(b)} $\beta: 0.3\to 0.1$ at $P=75\%$'])):
        frame(ax,zero=True)
        ax.set_xlim(4.5,73.5)
        ax.set_xticks(tt)
        ax.set_ylim(-.237,.075)
        ax.set_yticks([-.2,-.15,-.1,-.05,0,.05])
        ax.set_xlabel('Post-training updates (thousands)',labelpad=2)
        ax.set_title(title,pad=5)
        wins=[]
        for i,n in enumerate([1,2,4,6]):
            vals=[q[(*new,n,t)]-q[(*ref,n,t)] for t in tt]
            wins.append(sum(x<0 for x in vals))
            ax.plot(tt,vals,color=colors[i],lw=[1.22,1.4,1.22,1.36][i],ls=styles[i],
                    label=f'NFE {n}',zorder=4-i*.25)
        assert wins==[[12,12,12,12],[9,12,12,12]][j]
        ax.text(.95 if not j else .055,.855 if not j else .083,
                r'\textbf{%d/48} lower FIDs' % sum(wins),ha='right' if not j else 'left',
                transform=ax.transAxes,color=TEAL,fontsize=8.3)
    axes[0].set_ylabel(r'$\Delta$FID (lower is better)',labelpad=2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.535,.956),
               ncol=4,frameon=False,fontsize=8.6,handlelength=2.45,columnspacing=2,handletextpad=.55)
    save(fig,'robustness.pdf')


if __name__=='__main__':
    continuations()
    effects()
    robustness()
