"""Render uniform FID tables and figures from completed evaluation records."""

import argparse
import json
from pathlib import Path
import csv

from cifar10 import CONFIG as CIFAR_CONFIG, arms
from common import ROOT


def metric(path, seed, samples, nfe):
    file = path / f"fid_nfe{nfe}_seed{seed}_n{samples}.json"
    if not file.exists():
        return None
    row = json.loads(file.read_text())
    protocol = row["protocol"]
    if (protocol["sampler"], protocol["generated_samples"], protocol["seed"], row["nfe"]) != (
            "uniform", samples, seed, nfe):
        raise ValueError(f"Unexpected metric protocol at {file}")
    return row["fid"]


def display(value):
    return "Pending" if value is None else f"{value:.4f}"


def cifar_table(path, seed, train_seed, budget, samples):
    listed_nfe = CIFAR_CONFIG["nfe"]
    header = ["# CIFAR-10 uniform FID", "",
              f"Requested samples {samples:,}, training seed {train_seed}, sampling seed {seed}, {budget:,} optimizer steps.", "",
              "| Arm | LR | λ | " + " | ".join(f"NFE {n}" for n in listed_nfe) + " | ΔFID vs same-LR MeanFlow (1 / 2 / 4) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    base = [metric(path / "source", seed, samples, n) for n in listed_nfe]
    header.append("| Gsunshine EMA1 | — | — | " + " | ".join(map(display, base)) + " | — |")
    run = path / f"train_seed{train_seed}" / f"budget_{budget}"
    rows = []
    for name, arm in arms().items():
        result = [metric(run / name, seed, samples, n) for n in listed_nfe]
        control = [metric(run / f"meanflow_lr{arm['lr']:g}", seed, samples, n) for n in listed_nfe]
        deltas = ["—" if x is None or y is None else f"{x-y:+.4f}" for x, y in zip(result, control)]
        if arm["weight"] == 0:
            deltas = ["—"] * len(listed_nfe)
        row = [name, f"{arm['lr']:g}", str(arm["weight"]), *map(display, result), " / ".join(deltas)]
        header.append("| " + " | ".join(row) + " |")
        rows.append((name, result))
    return header, rows


def imagenet_table(path, seed, samples):
    from imagenet.table2 import CONFIG

    budgets = CONFIG["uniform_nfe"]
    header = ["# ImageNet-256 uniform FID", "", f"Evaluation uses {samples:,} samples with seed {seed}.", "",
              "| Release | Steps | " + " | ".join(f"NFE {n}" for n in budgets) + " |",
              "| --- | ---: | " + " | ".join("---:" for _ in budgets) + " |"]
    rows = []
    for model in CONFIG["source"]:
        for step in (0, *CONFIG["training_gates"]):
            dest = path / model / ("source" if step == 0 else f"step_{step:06d}")
            values = [metric(dest, seed, samples, nfe) for nfe in budgets]
            header.append("| " + " | ".join([model, str(step), *map(display, values)]) + " |")
            rows.append((f"{model} @ {step}", values))
    return header, rows


def draw(title, x, curves, labels, dest, x_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    for name, values in curves:
        axis.plot(x, [float("nan") if value is None else value for value in values],
                  marker="o", label=name)
    axis.set(title=title, ylabel="FID ↓", xlabel=x_label, xticks=x, xticklabels=labels)
    axis.grid(alpha=0.22)
    axis.legend(fontsize=8, frameon=False)
    figure.savefig(dest, dpi=160)
    plt.close(figure)


def archived(dest):
    with (ROOT / "results/archived_cifar_short.csv").open() as data:
        rows = list(csv.DictReader(data))
    steps = [int(row["steps"]) for row in rows]
    curves = [(name, [float(row[column]) for row in rows])
              for name, column in [("MeanFlow-only", "meanflow"), ("Bellman λ=0.1", "bellman_weight_0p1"),
                                   ("Bellman λ=1", "bellman_weight_1")]]
    draw("Gsunshine CIFAR-10 • archived one-step FID-50K", steps, curves, steps,
         dest / "archived_cifar_short.png", "Optimizer steps")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("study", choices=("cifar", "imagenet", "archived"))
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-seed", type=int, default=CIFAR_CONFIG["training_seed"])
    parser.add_argument("--budget", type=int, default=CIFAR_CONFIG["steps"])
    parser.add_argument("--samples", type=int, default=50000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.study == "archived":
        archived(args.output)
        return
    if args.study == "cifar":
        runs = args.runs or ROOT / "runs/cifar10"
        lines, rows = cifar_table(runs, args.seed, args.train_seed, args.budget, args.samples)
        nfes = CIFAR_CONFIG["nfe"]
        # Use only complete rows when ranking. Keep the matched controls in the table.
        curves = sorted((row for row in rows if None not in row[1]), key=lambda row: row[1][0])[:6]
    else:
        runs = args.runs or ROOT / "runs/imagenet"
        lines, rows = imagenet_table(runs, args.seed, args.samples)
        nfes = [1, 2, 4, 6, 10]
        curves = [(label, values) for label, values in rows if any(value is not None for value in values)]
    (args.output / "FID.md").write_text("\n".join(lines) + "\n")
    if curves:
        draw(f"{args.study.upper()} uniform FID", list(range(len(nfes))), curves, nfes,
             args.output / "FID.png", "NFE")


if __name__ == "__main__":
    main()
