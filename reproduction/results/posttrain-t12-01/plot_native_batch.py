"""Paired native iMF FID at observed checkpoints, with no gap filling."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
rows = {}


def read(name):
    return json.loads((root / name).read_bytes())


def add(batch, scores, source):
    a, b = sorted(scores, key=lambda r: r["nfe"])
    assert [a["nfe"], b["nfe"]] == [1, 2]
    for field in ("model", "step", "ema_sha256", "epoch"):
        assert a[field] == b[field]
    assert a["grid"] == [1, 0] and b["grid"] == [1, .5, 0]
    assert all(s["samples"] == 50000 and s["seed"] == 99 for s in (a, b))
    model, step = a["model"], a["step"]
    key = (model, step, batch)
    row = [model, batch, a["epoch"], step, a["fid"], b["fid"], a["ema_sha256"], source]
    if key in rows:
        assert rows[key][:7] == row[:7]
    else:
        rows[key] = row


for sub in ("I-XL", "I-B"):
    first = sub + "/epoch-01-bs256.json"
    for name, scores in read(first)["scores"].items():
        add(name.removeprefix("batch"), scores, first)
    for file in sorted((root / sub).glob("epoch-*-bs*.json")):
        name = file.relative_to(root).as_posix()
        record = read(name)
        if isinstance(record.get("scores"), list):
            add(str(record["batch"]), record["scores"], name)

b10 = "I-B/epoch-10-bs256.json"
for group in ("epoch8_batch256", "batch256"):
    add("256", read(b10)["scores"][group], b10)
extra = "I-XL/step-1029237-bs256.json"
add("256", read(extra)["scores"], extra)
with (root / "native-batch-fid.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(("model", "train_batch", "epoch", "step", "fid_1", "fid_2", "ema_sha256", "source"))
    writer.writerows(sorted(rows.values(), key=lambda v: (v[0], v[2], v[1])))

ink, gray = "#142C42", "#516578"
styles = {"256": ("#1264B0", "o"), "1024": ("#C2490B", "D")}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
fig.subplots_adjust(left=.08, bottom=.14, right=.974, top=.812, hspace=.59, wspace=.19)
fig.text(.063, .933, "Native iMF-β    /    ImageNet-256", fontsize=19, weight="bold", color=ink)
fig.text(.063, .888, "FID-50K ↓     ·     Seed 99     ·     Two-step midpoint 0.5     ·     β = 0.1     ·     LR = 3e−6", color=gray)
legend = [Line2D([], [], color=c, marker=m, lw=0, label=f"Batch {b}") for b, (c, m) in styles.items()]
legend.append(Line2D([], [], color=gray, lw=1.3, ls="--", label="Official EMA retest"))
fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.985, .981), frameon=False, ncol=3,
           handletextpad=.5, columnspacing=1.3, fontsize=9)
for pair, model in zip(axes, ("iMF-XL/2", "iMF-B/2")):
    data = sorted((r for r in rows.values() if r[0] == model), key=lambda v: v[2])
    release = data[0]
    assert release[1] == "release"
    for n, ax in enumerate(pair, 1):
        fid = n + 3
        ax.set_title(f"{model}    /    NFE {n}", loc="left", color=ink, weight="bold", pad=10)
        ax.set_title(f"EMA  {release[fid]:.4f}", loc="right", color=gray, fontsize=10, pad=10)
        ax.axhline(release[fid], color=gray, ls="--", lw=1.25)
        ax.grid(axis="y", color="#E1E8EF", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=gray)
        ax.set_xlabel("Post-training epoch", color=gray, fontsize=9)
        epochs = sorted(set(r[2] for r in data))
        ax.set_xticks(epochs, [f"{e:.3f}".rstrip("0").rstrip(".") for e in epochs])
        ax.set_xlim(-.25, epochs[-1]+.65)
        ax.margins(y=.27)
        ax.plot(0, release[fid], marker="s", color=gray, markersize=5)
        for r in data[1:]:
            c, m = styles[r[1]]
            x, y = r[2], r[fid]
            ax.plot(x, y, color=c, marker=m, markersize=6)
            if x == 1:
                higher = y == max(s[fid] for s in data if s[2] == 1)
                offset = (8, 16 if higher else -15)
            else:
                offset = (0, -13 if (x == 10 or (x == 6 and n == 1) or (x == 7 and n == 2)) else 13)
            ax.annotate(f"{y:.4f}", (x, y), xytext=offset, textcoords="offset points",
                        bbox=dict(fc="white", ec="none", pad=.35, alpha=.94),
                        va="center", ha="left" if offset[0] else "center", fontsize=9, color=c)
fig.text(.064, .036, "Only measured points are shown. Each epoch uses 1,281,024 images, with 5,004 updates at batch 256 or 1,251 at batch 1024.",
         color=gray, fontsize=9)
fig.savefig(root / "native-batch-fid.png", dpi=155)
