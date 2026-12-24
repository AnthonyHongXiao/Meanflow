"""Replot the verified post-training assessments from current.json."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

root = Path(__file__).resolve().parent
data = json.loads((root / "current.json").read_bytes())
arms = data["arms"]
font_names = {x.name for x in fm.fontManager.ttflist}
font = next(x for x in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"] if x in font_names)
mpl.rcParams.update({"font.family": font, "font.size": 11, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False})
navy, gray, rule = "#152E45", "#52697A", "#DBE5ED"
colors = ["#066957", "#2752B3", "#AF421F"]
markers = ["o", "s", "^"]
styles = ["-", "--", "-."]
names = ["XT  P=50%", "VT  P=50%", "XT  P=0"]
asof = data["as_of_utc"][:16].replace("T", " ") + " UTC"

def label(fig, x, y, msg, sz=11, color=navy, bold=False, align="left"):
    fig.text(x, y, msg, color=color, fontsize=sz, va="center", ha=align,
             weight="bold" if bold else "normal")

def axis(ax):
    ax.tick_params(length=0, pad=6, colors=gray, labelsize=10.5)
    ax.grid(axis="y", color=rule, lw=.85)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(4))

def opts(i):
    return dict(color=colors[i], marker=markers[i], ls=styles[i], ms=8 if i == 0 else 6,
                lw=2.5 if i == 0 else 2, mec="white", mew=.6)

def draw_imf(size):
    xl, snap = size == "xl", size == "snap"
    if xl:
        group_colors = ["#0066C0", "#D04D14", "#078371"]
    else:
        group_colors = colors
    if snap:
        labels = ["XT  P=50%", "XT  P=0"]
        sub = [dict(metrics=arms[n]["metrics"],
                    eval=[dict(step=e["step"], **row) for e in data["snap"].get(n, []) for row in e["rows"]])
               for n in ("snap_xt_p50", "snap_xt_p0")]
        base = [r["selected"]["fid"] for r in data["snap"]["official"][0]["rows"]]
        title = "Snap XL/2     |     MF-BETA"
        subtitle = "发布 EMA    /    CFG，α=0    /    LR 3e-6    /    λ 0.1    /    每点 50,000 张，种子 0 至 49,999"
        mse = ("raw_mse", "原始 MSE")
        note = "两步先用 8,192 张独立选路，起始种子 950,000。发布起点与后训权重使用相同的正式评测种子。"
    else:
        labels = names
        sub = [arms[size + "_imf_" + s] for s in ["xt_w1_p50", "vt_w1_p50", "xt_w1_p0"][:3 if xl else 2]]
        base = data["source"][size]
        title = size.upper() + "/2     |     iMF-BETA 的两档 FID 与训练指标"
        subtitle = f"ZhuYu {200 if xl else 140} 轮起点    /    LR 3e-6    /    λ 0.1    /    评测 seed 0    /    每点 50,176 张"
        mse = ("raw_mse_nondiag", "非对角 MSE")
        note = "训练 seed 137。两种参数化共用速度主损失，XT 与 VT 只改变两跳误差的计算空间。"
    fig = plt.figure(figsize=(15.4, 9.35))
    label(fig, .034, .939, title, 20, bold=True)
    label(fig, .035, .878, subtitle + "    /    FID 越低越好", 12, gray)
    fig.legend(handles=[Line2D([], [], label=labels[i], **{**opts(i), "color": group_colors[i]}) for i in range(len(sub))],
               loc="upper right", bbox_to_anchor=(.98, .966), frameon=False, ncol=len(sub), fontsize=11.3)
    for j in range(2):
        left = [.071, .565][j]
        ax = fig.add_axes([left, .51, .322, .271])
        axis(ax)
        name = "一步    1 → 0" if j == 0 else "两步    1 → h → 0，逐权重选择 h"
        label(fig, left, .81, name, 13.2, bold=True)
        ax.axhline(base[j], ls=":", lw=1.35, color=gray)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        high = max(p["step"] for a in sub for p in a["eval"]) // 1000
        ticks = list(range(0, high + 1, (6 if snap else 3) * max(1, (high + (35 if snap else 17)) // (36 if snap else 18))))
        if high not in ticks: ticks.append(high)
        ax.set_xticks(ticks, ["发布起点"] + [f"{z}K" for z in ticks[1:]])
        ax.set_xlim(-.04*high, high*1.04)
        ax.margins(y=.175)
        for i, a in enumerate(sub):
            e = [p for p in a["eval"] if p["nfe"] == j+1]
            if not e:
                continue
            x = [0] + [v["step"] / 1000 for v in e]
            y = [base[j]] + [v["selected"]["fid"] for v in e]
            ax.plot(x, y, **{**opts(i), "color": group_colors[i]})
            label(fig, left+.341, .657-.074*i, f"{labels[i]} · {x[-1]:g}K", 9.9, group_colors[i])
            label(fig, left+.341, .629-.074*i, f"{y[-1]:.6f}", 11.5, group_colors[i], True)
        ax.scatter([0], [base[j]], color=navy, s=56, zorder=9, edgecolors="white")
        label(fig, left+.341, .733, "发布起点", 10.2, gray)
        label(fig, left+.341, .704, f"{base[j]:.6f}", 11.5, navy, True)
    for m, (key, title) in enumerate([("grad_norm", "裁剪前梯度范数"), ("jvp_norm", "JVP 范数"),
                                     mse, ("weighted_bellman_loss", "加权 BETA 损失  × 10⁴")]):
        left = .061 + .242*m
        ax = fig.add_axes([left, .153, .184, .216])
        axis(ax)
        label(fig, left, .411, title, 12.5, bold=True)
        maxbin = 0
        for i,a in enumerate(sub):
            vals = a["metrics"]
            t = [v["step"]//1000 for v in vals]
            maxbin = max(maxbin, *t)
            ax.plot(t, [v[key]*(10000 if m == 3 else 1) for v in vals], **{**opts(i), "color": group_colors[i]})
        ticks = list(range(1, maxbin+1, max(1, (maxbin+5)//6)))
        ax.set_xticks(ticks, [f"{u}K" for u in ticks])
        ax.margins(x=.07, y=.14)
    label(fig, .036, .072, "上排只画已完成的正式 FID。下排每点取完整 1K 步内每 10 步记录的中位数，前 750 步关闭辅助项，故首段该项的中位数为 0。", 11.5, gray)
    label(fig, .036, .032, note, 11, gray)
    label(fig, .97, .032, asof, 10.5, gray, align="right")
    fig.savefig(root / ("snap-xl.png" if snap else f"{size}-imf.png"), dpi=156)
    plt.close(fig)

def draw_b():
    b = arms["b_imf_xt_w1_p50"]
    fig = plt.figure(figsize=(15.4, 9.35))
    label(fig, .034, .94, "B/2     |     iMF 与原 MeanFlow 的同预算对照", 20, bold=True)
    label(fig, .035, .875, "ZhuYu 240 轮起点    /    XT    /    LR 3e-6    /    λ 0.1    /    P=50%    /    评测 seed 0    /    每档 50,000 张", 12, gray)
    label(fig, .965, .94, "两组均使用 BETA     ·     FID 越低越好", 12, gray, align="right")
    for j in range(2):
        left = [.039,.531][j]
        label(fig, left, .795, ["一步    /    1 → 0", "两步    /    1 → h → 0"][j], 13.3, bold=True)
        ax = fig.add_axes([left+.049,.504,.235,.24])
        axis(ax)
        x = [e["step"]//1000 for e in b["eval"] if e["nfe"] == j+1]
        for i, (key, title) in enumerate([("selected","iMF · 搜路"),("fixed_B","iMF · 固定"),("control","原 MF · 固定")]):
            if j == 0 and i == 1:
                continue
            entries = [e for e in (b["fixed_control"] if i == 2 else b["eval"]) if e["nfe"] == j+1]
            values = [e if i == 2 else e[key] for e in entries]
            assert x == [e["step"]//1000 for e in entries]
            y = [e["fid"] for e in values]
            style = opts(i)
            if i == 1:
                style.update(mfc="none", mec=colors[i], mew=1.2, ms=10)
            ax.plot(x,y,**style)
            if not j:
                title = "iMF" if not i else "原 MF"
            p = (.5*i if j == 0 else i)
            msg = title + (f' · {values[-1]["grid"][1]:g}' if j else "")
            label(fig, left+.305, .725-.088*p, msg, 10.8, colors[i])
            label(fig, left+.305, .693-.088*p, f"{y[-1]:.6f}", 12, colors[i], True)
        ax.set_xlim(min(x)-3,max(x)+3)
        ax.set_xticks(x,[str(k)+"K" for k in x])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.margins(y=.22)
    for m,(key,title,fac) in enumerate([("grad_norm","裁剪前梯度范数",1),("jvp_norm","JVP 范数",1),
                                        ("raw_mse_nondiag","非对角 MSE",1),("weighted_bellman_loss","加权 BETA 损失  × 10⁵",1e5)]):
        left = .061+.242*m
        ax = fig.add_axes([left,.15,.182,.208])
        label(fig,left,.408,title,12.5,bold=True)
        axis(ax)
        x = [u["step"]//1000 for u in b["metrics"]]
        ax.plot(x,[u[key]*fac for u in b["metrics"]],**opts(0))
        ticks = x[::max(1,(len(x)+5)//6)]
        ax.set_xticks(ticks,[str(z)+"K" for z in ticks])
        ax.margins(x=.07,y=.16)
    label(fig,.036,.074,"上排比较同一步数的固定路径。两步另列 iMF 独立搜路结果，右侧标注最近一次完整评测。",11.5,gray)
    label(fig,.036,.032,"下排仅展示 iMF 每千步的训练中位数。每 10 步记录一次，前 750 步关闭辅助项。",11.0,gray)
    label(fig,.97,.032,asof,10.5,gray,align="right")
    fig.savefig(root/"b-imf.png",dpi=156)
    plt.close(fig)

def draw_cifar(nfe):
    series = data["cifar"]
    start = data["cifar_source"][nfe-1]["fid"]
    ids = [f"xt_lr{lr}_w{w}_p{p}" for lr in ["3e-6", "1e-5"] for w in [1, 3] for p in [0, 50]]
    palette = ["#154FB5", "#2774B4", "#AF4A0F", "#BB6B04", "#026C58", "#0E8D88", "#81379C", "#BC5090"]
    longest = max(len(a["epochs"]) for a in series.values())
    common = min(len(a["epochs"]) for a in series.values())
    epochs = sorted(set([1, common, longest]))
    fig = plt.figure(figsize=(16, 8.4))
    label(fig, .035, .936, f"CIFAR-10     |     NFE = {nfe}     ·     八组 XT 的逐轮 FID", 21, bold=True)
    label(fig, .035, .868, "Gsunshine    /    训练 seed 11    /    评测 seed 67    /    50,000 张    /    " +
          ("1 → 0" if nfe == 1 else "Geometric Rollout · 逐权重选路"), 12, gray)
    label(fig, .964, .933, "目标 20 轮    /    越低越好", 12.5, gray, align="right")
    label(fig, .964, .87, f"官方起点   {start:.6f}", 12.5, bold=True, align="right")
    ax = fig.add_axes([.077, .18, .448, .60])
    axis(ax)
    ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.axhline(start, ls=":", lw=1.15, color=gray)
    ticks = list(range(0, longest+1, 1 if longest <= 6 else 2))
    ax.set_xticks(ticks, ["官方"] + [f"{k}" for k in ticks[1:]])
    ax.set_xlabel("后训练轮数", color=gray, labelpad=5)
    ax.set_xlim(-.04*longest, longest*1.03)
    ax.grid(axis="x", ls=":", lw=1, color=rule)
    ax.margins(y=.08)
    for x,t in [(.577,"组别"),(.630,"峰值 LR"),(.671,"λ"),(.706,"P")]:
        label(fig, x, .768, t, 11, gray, True, "center")
    for j,ep in enumerate(epochs):
        label(fig, .774+.094*j, .768, f"第 {ep} 轮", 11.4, gray, True, "right")
    for i, n in enumerate(ids):
        a=series[n]
        ep=a["epochs"]
        x = [0]+[u["epoch"] for u in ep]
        y = [start]+[u["selected"][nfe-1]["fid"] for u in ep]
        color = palette[i]
        style = dict(color=color, ls=(i%4*1.6, (3.3, 2.15)) if i%2 else "-", lw=2.4 if i<4 else 1.85,
                     marker=["o","s","D","^"][i//2], ms=7.5 if i<4 else 6.2,
                     mec=color, mfc="white" if i%2 else color, mew=1.1)
        ax.plot(x, y, markevery=list(range(1,len(x))), **style)
        yloc=.694-.066*i
        fig.add_artist(Line2D([.548,.562,.576],[yloc]*3,markevery=[1],transform=fig.transFigure,**style))
        label(fig, .584, yloc, "ABCDEFGH"[i], 11.7, color, True)
        label(fig, .63, yloc, ["3e-6","1e-5"][i//4], 11.5, align="center")
        label(fig, .671, yloc, f"{a['spec']['weight']:.1f}", 11.5, align="center")
        label(fig, .706, yloc, f"{a['spec']['p']:.0%}", 11.5, align="center")
        for j,k in enumerate(epochs):
            label(fig,.774+j*.094,yloc, f"{y[k]:.5f}" if k in x else "—", 11.1, color if k in x else gray, k==common,"right")
    ax.scatter([0],[start],s=63,c=navy,zorder=10,edgecolors="white")
    label(fig, .551, .151, f"八组共同测至第 {common} 轮，粗体为同轮读数。", 11, gray)
    label(fig, .035, .067, "实线表示 P=0，虚线表示 P=50%。每轮 781 步，部分曲线接近重合。未测轮次留空。", 11.5, gray)
    label(fig, .97, .067, asof, 10.5, gray, align="right")
    fig.savefig(root / f"cifar-nfe{nfe}.png", dpi=150)
    plt.close(fig)

def draw_batch(nfe):
    """Plot only real, confirmed pairs. Each series stops at its own last epoch."""
    idx = nfe - 1
    start = data["cifar_source"][idx]["fid"]
    entries = [(64, data["cifar"]["xt_lr3e-6_w1_p0"]["epochs"])]
    entries.extend((b, data["cifar_batch"][str(b)]["epochs"]) for b in (256, 1024))
    common = min(len(seq) for _, seq in entries)
    palette = ["#1760B4", "#B34615", "#007D67"]
    fig = plt.figure(figsize=(15.6, 7.6))
    label(fig, .041, .930, f"CIFAR-10    /    有效批量与{'一步' if nfe == 1 else '两步'}生成", 21.5, bold=True)
    label(fig, .96, .931, f"NFE = {nfe}     ·     FID 越低越好", 13.2, gray, True, "right")
    label(fig, .042, .862, "Gsunshine    /    MF-BETA · XT    /    LR 3e-6    /    λ 0.1    /    P = 0    /    训练 seed 11    /    评测 seed 67，每档 50,000 张", 12, gray)
    ax = fig.add_axes([.078, .228, .590, .524])
    axis(ax)
    ax.set_ylabel("FID", color=gray, labelpad=8)
    ax.set_xlabel("后训练轮数", color=gray, labelpad=6)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlim(-.4, 20.4)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.axhline(start, color="#8999A9", lw=1.4, ls=":")
    if common < 20:
        ax.axvspan(common, 20.4, color="#EEF3F8", zorder=-1)
    for i, (bs, seq) in enumerate(entries):
        steps = 50000 // bs
        xx = [0] + [e["epoch"] for e in seq]
        yy = [start] + [e["selected"][idx]["fid"] for e in seq]
        assert xx == list(range(len(seq)+1)) and all(e["step"] == e["epoch"] * steps for e in seq)
        color = palette[i]
        style = dict(color=color, marker=["o","s","^"][i], ms=6.6, lw=2.4,
                     ls=["-", "--", "-."][i], mfc="white" if i==1 else color,
                     mec=color if i==1 else "white", mew=1.25 if i==1 else .65)
        ax.plot(xx, yy, **style)
        best = min(range(1,len(yy)),key=yy.__getitem__)
        ax.scatter(best, yy[best], s=147, linewidth=1.55, facecolor="none", edgecolor=color, zorder=8)
        y = .691 - i*.168
        fig.add_artist(Line2D([.709,.729,.749], [y]*3, markevery=[1], transform=fig.transFigure, **style))
        label(fig,.761,y,f"Batch {bs:,}",13.3,color,True)
        label(fig,.965,y,f"每轮 {steps} 步",10.8,gray,align="right")
        label(fig,.709,y-.048,f"最低    {yy[best]:.6f}   ·   第 {best} 轮",11.6,navy,True)
        label(fig,.709,y-.092,f"第 {xx[-1]} 轮    {yy[-1]:.6f}   ·   {seq[-1]['step']:,} 步",10.8,gray)
    ax.scatter([0],[start],s=48,color=navy,edgecolor="white",zorder=11)
    ax.margins(y=.116)
    label(fig,.711,.778,f"发布起点    {start:.6f}",12.4,navy,True)
    suffix = f"   第 {common} 轮后仅显示已完成的评测。" if common < 20 else ""
    label(fig,.043,.100,"空心外圈标出各组后训最低值。每组预热 250 步，实际覆盖的轮数不同。" + suffix,11.5,gray)
    policy = ("一步统一走 1 → 0，初始噪声标准差为 1。" if nfe==1 else
              "两步用 Geometric Rollout 分别选择中间点和噪声标准差。Batch 256 在第 19 轮更换了两项参数。")
    label(fig,.043,.050,policy,11.3,gray)
    label(fig,.967,.050,asof,10.5,gray,align="right")
    fig.savefig(root / f"cifar-batch-nfe{nfe}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw_b()
    for size in ("l", "xl", "snap"):
        draw_imf(size)
    for nfe in (1, 2):
        draw_cifar(nfe)
        draw_batch(nfe)
