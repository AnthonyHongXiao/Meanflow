#!/usr/bin/env python3
"""Aggregate paired no-OT MeanFlow/control metrics across seeds and checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def checkpoint_step(metrics: dict) -> int:
    return int(Path(metrics["checkpoint"]).stem)


def load_metrics(eval_root: Path, experiment: str) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for path in sorted((eval_root / experiment).glob("**/metrics.json")):
        with path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        result[checkpoint_step(metrics)] = metrics
    return result


def mean_std(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paired: dict[int, list[dict]] = {}
    missing: list[str] = []
    for seed in args.seeds:
        control_name = f"mf_control_{args.tag}_s{seed}"
        treatment_name = f"mfsplit_compare_{args.tag}_s{seed}"
        control = load_metrics(args.eval_root, control_name)
        treatment = load_metrics(args.eval_root, treatment_name)
        for step in sorted(set(control) | set(treatment)):
            if step not in control or step not in treatment:
                missing.append(f"seed={seed} step={step}")
                continue
            control_metrics = control[step]
            treatment_metrics = treatment[step]
            paired.setdefault(step, []).append(
                {
                    "seed": seed,
                    "control_fid": control_metrics["fid"],
                    "treatment_fid": treatment_metrics["fid"],
                    "fid_delta": treatment_metrics["fid"] - control_metrics["fid"],
                    "control_is": control_metrics["inception_score_mean"],
                    "treatment_is": treatment_metrics["inception_score_mean"],
                    "is_delta": (
                        treatment_metrics["inception_score_mean"]
                        - control_metrics["inception_score_mean"]
                    ),
                }
            )

    summary: dict[str, object] = {
        "tag": args.tag,
        "seeds": args.seeds,
        "missing_pairs": missing,
        "checkpoints": {},
    }
    for step, rows in sorted(paired.items()):
        summary["checkpoints"][str(step)] = {
            "num_paired_seeds": len(rows),
            "control_fid": mean_std([row["control_fid"] for row in rows]),
            "treatment_fid": mean_std([row["treatment_fid"] for row in rows]),
            "paired_fid_delta_treatment_minus_control": mean_std(
                [row["fid_delta"] for row in rows]
            ),
            "control_is": mean_std([row["control_is"] for row in rows]),
            "treatment_is": mean_std([row["treatment_is"] for row in rows]),
            "paired_is_delta_treatment_minus_control": mean_std(
                [row["is_delta"] for row in rows]
            ),
            "per_seed": rows,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
