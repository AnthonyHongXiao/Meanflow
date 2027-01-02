"""Plot the ZhuYu L/2 shared-boundary run. Use only full ADM scores."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

folder = Path(__file__).resolve().parent
data = folder.parents[3] / "paper" / "data"
arm = "l_imf_xt_w1_p50"
points = {}


def add(step, fid1, fid2, h, samples, source):
    assert int(samples) == 50176
    row = (float(fid1), float(fid2), float(h), int(samples), source)
    if step in points:
        assert row[:4] == points[step][:4]
    points[step] = row


with (data / "starts.csv").open(encoding="utf-8") as stream:
    r = next(v for v in csv.DictReader(stream) if v["id"] == "L")
    add(0, r["fid1"], r["fid2"], r["h"], r["samples"], "ZhuYu release, starts.csv")
with (data / "imagenet.csv").open(encoding="utf-8") as stream:
    for r in csv.DictReader(stream):
        if r["model"] == "L" and r["arm"] == arm and int(r["step"]) <= 51000:
            assert (r["base"], float(r["lr"]), float(r["beta"]), float(r["p"])) == ("iMF", 3e-6, .1, .5)
            add(int(r["step"]), r["fid1"], r["fid2"], r["h"], r["samples"], r["run"])
for path in sorted(folder.glob("step-*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    if d["step"] > 123000:
        continue
    assert d["arm"] == arm and d["scorer"] == "zhuyu-8x128x49-fp32-adm"
    a, b = [r["selected"] for r in sorted(d["rows"], key=lambda r: r["nfe"])]
    assert a["seed"] == b["seed"] == 0 and a["samples"] == b["samples"] == 50176
    assert a["grid"] == [1, 0] and b["grid"] == [1, b["grid"][1], 0]
    assert all(r["samples"] == 8192 and r["seed"] == 19 for r in d["rows"][1]["screen"])
    add(d["step"], a["fid"], b["fid"], b["grid"][1], a["samples"], path.name)
assert set(points) == set(range(0, 120001, 3000)) | {50040, 123000}
steps = sorted(points)
with (folder / "L2-continuation.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["step", "fid1", "fid2", "h", "samples_per_nfe", "source"])
    writer.writerows((s, *points[s]) for s in steps)

blue, ink, slate, gray, ochre = "#1257BD", "#102A48", "#425D78", "#8094AA", "#A05017"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
                     "axes.labelcolor": slate, "xtick.color": slate, "ytick.color": slate})
fig, axs = plt.subplots(2, 1, figsize=(11.6, 7.7), sharex=True)
fig.subplots_adjust(left=.088, right=.86, top=.815, bottom=.157, hspace=.37)
fig.text(.04, .932, "ZhuYu L/2   |   ImageNet-256", size=21, weight="bold")
fig.text(.04, .888, "MeanFlow (140 epochs)   +   shared-boundary iMF with Bellman state loss", size=12, color=slate)
fig.text(.958, .935, "FID  ↓   /   50,176 images", ha="right", weight="bold", color=blue, size=12)
fig.text(.958, .888, "LR 3e−6     β 0.1     P(r = t) 50%     Batch 256", ha="right", size=10, color=slate)
x = [s / 1000 for s in steps]
for j, ax in enumerate(axs):
    y = [points[s][j] for s in steps]
    ax.set_xlim(-1, x[-1]+1)
    ax.set_ylim(*[(3.80, 4.20), (3.19, 3.80)][j])
    ax.set_yticks([[3.8, 3.9, 4, 4.1, 4.2], [3.2, 3.4, 3.6, 3.8]][j])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xticks(range(0, 121, 12))
    ax.tick_params(length=0, pad=8, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(color="#E1E9F1", lw=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"NFE {j+1}", loc="left", pad=9, fontsize=13, weight="bold", color=blue)
    ax.text(1, 1.045, f"ZhuYu start   {y[0]:.4f}", ha="right", transform=ax.transAxes, color=slate, size=10)
    ax.axhline(y[0], ls=(0, (4, 4)), color=gray, lw=1.35)
    ax.plot(x, y, lw=2.5, color=blue, marker="o", ms=4.2, mec="white", mew=.55)
    ax.scatter([0,x[-1]], [y[0],y[-1]], color=blue, s=62, edgecolor="white", lw=1.4, zorder=5)
    ax.annotate(f"{y[-1]:.4f}", (x[-1], y[-1]), xytext=(13, 0), textcoords="offset points",
                color=blue, fontsize=15, weight="bold", va="center", annotation_clip=False)
    ax.scatter([120], [points[120000][j]], s=30, facecolors='white', edgecolors=blue, lw=1.5, zorder=4)
    ax.annotate(f"123K   {y[-1]-y[-2]:+.4f}", (x[-1], y[-1]), xytext=(13, 17), textcoords="offset points",
                color=slate, fontsize=9, va="center", annotation_clip=False)
    if not j:
        ax.axhline(3.84, color=ochre, lw=1.15, ls=(0, (2, 3)))
        ax.text(2, 3.852, "MeanFlow paper  3.84  (240 epochs)", color=ochre, size=10)
        ax.annotate(f"30K   {points[30000][0]:.4f}", (30, points[30000][0]), xytext=(0, 9),
                    textcoords="offset points", ha="center", size=10, color=slate)
    print(j + 1, "min", steps[y.index(min(y))], min(y), "change from start", y[-1]-y[0],
          "from 120k", y[-1]-y[-2], "first below start", next(s for s in steps if points[s][j]<y[0]))
axs[-1].set_xlabel("Post-training steps (thousands)", labelpad=10)
fig.text(.04, .036, f"NFE 2 uses a selected midpoint per checkpoint.   Start  h = {points[0][2]:.2f}     /     120K and 123K  h = {points[123000][2]}", size=10, color=slate)
fig.savefig(folder / "L2-continuation.png", dpi=160, facecolor="white")
