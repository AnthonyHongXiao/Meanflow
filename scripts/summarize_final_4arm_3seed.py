#!/usr/bin/env python3
"""Build the paired summary for the long MeanFlow/Bellman 1/2/3 study."""

from __future__ import annotations

import json
import os
import re
import statistics
from pathlib import Path


ROOT = Path(os.environ.get("ROOT", Path(__file__).resolve().parents[1]))
WORK = ROOT / "work_dir"
EVAL = ROOT / "eval_50k" / "final_4arm_3seed"
OUT = EVAL / "paired_summary.json"
SEEDS = (11, 12, 13)
ENDPOINT = 412000
POST_STEPS = 12000
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
LOG_RE = re.compile(
    rf"Step (\d+): total_loss=({FLOAT}), main_loss=({FLOAT}) \(weight=({FLOAT})\), "
    rf"relax_loss=({FLOAT}) \(weight=({FLOAT})\), relax_mask_rate=({FLOAT}), "
    rf"dist_t2r=({FLOAT}), dist_m2r=({FLOAT}), edge_m2t=({FLOAT}), "
    rf"dist_update=({FLOAT}), target_disagreement=({FLOAT}), "
    rf"graph_age_steps=({FLOAT}), graph_refresh_count=({FLOAT}), "
    rf"grad_norm=({FLOAT}), lr=({FLOAT}), elapsed_seconds=({FLOAT}), eta_seconds=({FLOAT})"
)
CONFIG = {
    "meanflow": {
        "label": "original MeanFlow",
        "bellman_version": "bellman1 (inactive because relax_weight=0)",
        "main_weight": 1.0,
        "relax_weight": 0.0,
        "midpoints": 1,
        "target_mix": 0.0,
        "graph_refresh_steps": 0,
    },
    "bellman1": {
        "label": "Bellman 1.0: direct live-EMA complete two-step rollout",
        "bellman_version": "bellman1",
        "main_weight": 1.0,
        "relax_weight": 0.125,
        "midpoints": 1,
        "target_mix": 0.0,
        "graph_refresh_steps": 0,
    },
    "bellman2": {
        "label": "Bellman 2.0: genuine ShortDF three-model decomposition",
        "bellman_version": "bellman2",
        "main_weight": 1.0,
        "relax_weight": 5.0,
        "midpoints": 1,
        "target_mix": 0.0,
        "graph_refresh_steps": 0,
    },
    "bellman3": {
        "label": "Bellman 3.0: two-midpoint robust target plus graph refresh",
        "bellman_version": "bellman3",
        "main_weight": 1.0,
        "relax_weight": 7.5,
        "midpoints": 2,
        "target_mix": 0.25,
        "graph_refresh_steps": 1000,
    },
}
TAIL = 20


def metric(run_name: str) -> dict:
    paths = list((EVAL / run_name).glob("**/metrics.json"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one metrics file for {run_name}, got {paths}")
    return json.loads(paths[0].read_text())


def records(run_name: str) -> list[dict]:
    text = (WORK / run_name / "stdout.log").read_text(errors="replace").replace("\r", "\n")
    names = (
        "step", "total_loss", "main_loss", "main_weight", "relax_loss",
        "relax_weight", "active_mask_rate", "dist_t2r", "dist_m2r",
        "edge_m2t", "dist_update", "target_disagreement", "graph_age_steps",
        "graph_refresh_count", "grad_norm", "lr", "elapsed_seconds", "eta_seconds",
    )
    by_step = {}
    for values in LOG_RE.findall(text):
        row = {name: float(value) for name, value in zip(names, values)}
        row["step"] = int(row["step"])
        by_step[row["step"]] = row
    return [by_step[step] for step in sorted(by_step)]


def arm(method: str, seed: int) -> dict:
    run_name = f"final_{method}_s{seed}"
    values = metric(run_name)
    rows = [row for row in records(run_name) if row["step"] <= ENDPOINT]
    if not rows or rows[-1]["step"] != ENDPOINT:
        raise RuntimeError(f"missing synchronized endpoint {ENDPOINT} for {run_name}")
    tail = rows[-TAIL:]
    keys = (
        "total_loss", "main_loss", "relax_loss", "active_mask_rate", "dist_t2r",
        "dist_m2r", "edge_m2t", "dist_update", "target_disagreement", "grad_norm",
    )
    seconds_file = WORK / run_name / "train_seconds.txt"
    train_seconds = float(seconds_file.read_text().strip())
    result = {
        "run_name": run_name,
        "seed": seed,
        "fid": values["fid"],
        "inception_score": values["inception_score_mean"],
        "inception_score_std": values["inception_score_std"],
        "num_samples": values["num_samples"],
        "start_step": 400000,
        "endpoint_step": ENDPOINT,
        "post_training_steps": POST_STEPS,
        "train_seconds": train_seconds,
        "steps_per_second": POST_STEPS / train_seconds,
        "final_logged": rows[-1],
    }
    result.update({f"tail{TAIL}_mean_{key}": statistics.mean(row[key] for row in tail) for key in keys})
    return result


def aggregate(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "sample_stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


per_seed = []
for seed in SEEDS:
    arms = {method: arm(method, seed) for method in CONFIG}
    deltas = {
        method: {
            "fid": arms[method]["fid"] - arms["meanflow"]["fid"],
            "inception_score": arms[method]["inception_score"] - arms["meanflow"]["inception_score"],
        }
        for method in ("bellman1", "bellman2", "bellman3")
    }
    per_seed.append({"seed": seed, "arms": arms, "paired_delta_vs_meanflow": deltas})

aggregate_arms = {}
for method in CONFIG:
    rows = [item["arms"][method] for item in per_seed]
    aggregate_arms[method] = {
        "fid": aggregate([row["fid"] for row in rows]),
        "inception_score": aggregate([row["inception_score"] for row in rows]),
        "train_seconds": aggregate([row["train_seconds"] for row in rows]),
        "steps_per_second": aggregate([row["steps_per_second"] for row in rows]),
    }

paired = {}
for method in ("bellman1", "bellman2", "bellman3"):
    rows = [item["paired_delta_vs_meanflow"][method] for item in per_seed]
    paired[method] = {
        "fid": aggregate([row["fid"] for row in rows]),
        "inception_score": aggregate([row["inception_score"] for row in rows]),
        "fid_wins": sum(row["fid"] < 0 for row in rows),
        "is_wins": sum(row["inception_score"] > 0 for row in rows),
    }

b3_minus_b2 = [
    {
        "fid": item["arms"]["bellman3"]["fid"] - item["arms"]["bellman2"]["fid"],
        "inception_score": item["arms"]["bellman3"]["inception_score"] - item["arms"]["bellman2"]["inception_score"],
    }
    for item in per_seed
]
paired["bellman3_minus_bellman2"] = {
    "fid": aggregate([row["fid"] for row in b3_minus_b2]),
    "inception_score": aggregate([row["inception_score"] for row in b3_minus_b2]),
    "fid_wins": sum(row["fid"] < 0 for row in b3_minus_b2),
    "is_wins": sum(row["inception_score"] > 0 for row in b3_minus_b2),
}

b1_fid = paired["bellman1"]["fid"]["mean"]
b2_fid = paired["bellman2"]["fid"]["mean"]
b3_fid = paired["bellman3"]["fid"]["mean"]
b3_b2_fid = paired["bellman3_minus_bellman2"]["fid"]["mean"]
summary = {
    "study": "long matched MeanFlow versus Bellman 1.0, 2.0, and 3.0",
    "date": "2026-09-01",
    "architecture": "CNN SongUNet",
    "dataset": "CIFAR-10 train split: 50,000 RGB images stored as 32x32 PNGs",
    "starting_checkpoint": "/18T/ahong/MeanFlow-cifar10/work_dir/cifar_unet_single_h100_b128/checkpoints/0400000.pt",
    "starting_checkpoint_step": 400000,
    "training_seeds": list(SEEDS),
    "common_post_training_steps": POST_STEPS,
    "evaluation": {"requested_samples": 50000, "nfe": 1, "sample_seed": 0},
    "method_configurations": CONFIG,
    "pilot_selection_evidence": {
        "seed9_bellman3_w7.5_minus_bellman2_w5": {"fid": -0.010378191649408, "inception_score": 0.004841680041503},
        "seed10_bellman3_w5_minus_meanflow": {"fid": -0.007453808769185, "inception_score": -0.002497539205857},
        "seed10_bellman3_w7.5_minus_meanflow": {"fid": -0.009713386813246, "inception_score": 0.008151015853960},
        "seed10_repaired_bellman1_minus_meanflow": {"fid": 0.072875835083153, "inception_score": -0.009964026294272},
    },
    "per_seed": per_seed,
    "aggregate": aggregate_arms,
    "paired_deltas": paired,
    "reasoned_conclusion": {
        "why_bellman2_improved": "The truth-anchored three-model decomposition avoids using a complete recursively rolled-out trajectory as the target; its delayed graph edge supplies a stable lower-variance correction while the live EMA estimates only the remaining segment.",
        "old_structural_defect_is_principal": b1_fid >= b2_fid,
        "evidence_on_bellman1": f"Bellman 1.0 mean paired FID delta is {b1_fid:+.6f}; the separate two-midpoint delayed-teacher repair regressed seed-10 FID by +0.072876.",
        "bellman2_beats_meanflow": b2_fid < 0,
        "bellman3_beats_meanflow": b3_fid < 0,
        "bellman3_beats_bellman2": b3_b2_fid < 0,
        "bellman3_minus_bellman2_mean_fid": b3_b2_fid,
    },
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(summary, indent=2) + "\n")
print(OUT)
print(json.dumps(summary["aggregate"], indent=2))
print(json.dumps(summary["paired_deltas"], indent=2))
print(json.dumps(summary["reasoned_conclusion"], indent=2))
