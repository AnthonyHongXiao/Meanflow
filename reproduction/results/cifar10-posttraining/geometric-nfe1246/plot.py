"""Draw CIFAR-10 Geometric Rollout from the validated holdout FID records."""
import json
from pathlib import Path
from statistics import mean
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

root = Path(__file__).resolve().parent
data = json.loads((root / "scored.json").read_bytes())
fonts = {f.name for f in font_manager.fontManager.ttflist}
options = ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "SimHei")
zh = next((s for s in options if s in fonts), None)
if not zh:
    raise RuntimeError("Install a simplified Chinese font, e.g. Noto Sans CJK SC.")
ink, muted = "#112D45", "#4B6379"
teal, red, blue, gold = "#00766A", "#B33A42", "#2657A2", "#AE5D03"
mpl.rcParams.update({"font.family": [zh, "DejaVu Sans"], "font.size": 11.5,
                     "text.color": ink, "axes.labelcolor": muted,
                     "xtick.color": muted, "ytick.color": muted, "axes.unicode_minus": False})
steps = [1, 2, 4, 6]
seeds = ["2237", "2621"]
values = {(arm, row["nfe"]): row["fid"] for arm, d in data.items() for row in d["results"]}
assert len(values) == 8 and all(set(x) == set(seeds) for x in values.values())
fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.75), dpi=155)
fig.subplots_adjust(left=.073, right=.969, top=.71, bottom=.22, wspace=.255)
fig.text(.045, .912, "CIFAR-10   /   Geometric Rollout 复测", fontsize=20, weight="bold")
fig.text(.045, .845, "Gsunshine SongUNet    ·    训练 seed 11    ·    每个留出 seed 使用 50,000 张生成图",
         color=muted, fontsize=11.5)
for ax in (left, right):
    ax.set_xticks(steps)
    ax.set_xlim(.66, 6.34)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE7EF", lw=.9)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("NFE", labelpad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
left.set_title("平均 FID   ·   越低越好", loc="left", weight="bold", pad=13, color=ink)
right.set_title("配对差值   ·   XT 减 VT", loc="left", weight="bold", pad=13, color=ink)
for arm, tag, color, line, size in [("velocity", "VT", red, "-", 10), ("x_t", "XT", teal, "--", 5)]:
    y = [mean(values[arm, n].values()) for n in steps]
    left.plot(steps, y, line, color=color, label=tag, marker="o",
              ms=size, lw=2.3, markeredgecolor=color, markerfacecolor="white" if size==10 else color)
left.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
left.margins(y=.13)
left.legend(loc="upper right", frameon=False, ncols=2)
right.axhline(0, color="#60788D", lw=1.3)
for seed, color, marker in [("2237", blue, "o"), ("2621", gold, "s")]:
    d = [values["x_t", n][seed] - values["velocity", n][seed] for n in steps]
    right.plot(steps, d, "-o" if marker == "o" else "--s", label=f"seed {seed}",
               ms=6.5, lw=1.8, markeredgecolor="white", markeredgewidth=.9, color=color)
right.margins(y=.17)
right.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
right.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1.025, 1.19), fontsize=10)
fig.text(.045, .054, "左图取两个 seed 的均值。右图零线以下表示 XT 的 FID 更低。不同 NFE 可使用不同轮次的权重，连线仅表示采样预算变化。", color=muted, fontsize=10.5)
fig.savefig(root / "geometric-fid.png", facecolor="white")
