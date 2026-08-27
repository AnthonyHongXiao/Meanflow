#!/usr/bin/env python3
"""Summarize paired OT versus independent-coupling v1 comparison runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev


def load_one(eval_root: Path, experiment: str) -> dict:
    paths = sorted((eval_root / experiment).glob("**/metrics.json"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one metrics file for {experiment}, found {len(paths)}")
    with paths[0].open("r", encoding="utf-8") as handle:
        return json.load(handle)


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

    rows: list[dict] = []
    missing: list[str] = []
    for seed in args.seeds:
        ot_name = f"otsplit_{args.tag}_s{seed}"
        noot_name = f"indsplit_{args.tag}_s{seed}"
        try:
            ot = load_one(args.eval_root, ot_name)
            noot = load_one(args.eval_root, noot_name)
        except RuntimeError as error:
            missing.append(str(error))
            continue
        rows.append(
            {
                "seed": seed,
                "ot_fid": ot["fid"],
                "no_ot_fid": noot["fid"],
                "fid_delta_no_ot_minus_ot": noot["fid"] - ot["fid"],
                "ot_is": ot["inception_score_mean"],
                "no_ot_is": noot["inception_score_mean"],
                "is_delta_no_ot_minus_ot": (
                    noot["inception_score_mean"] - ot["inception_score_mean"]
                ),
            }
        )

    summary: dict[str, object] = {
        "tag": args.tag,
        "requested_seeds": args.seeds,
        "num_paired_seeds": len(rows),
        "missing": missing,
        "per_seed": rows,
    }
    if rows:
        summary.update(
            {
                "ot_fid": mean_std([row["ot_fid"] for row in rows]),
                "no_ot_fid": mean_std([row["no_ot_fid"] for row in rows]),
                "paired_fid_delta_no_ot_minus_ot": mean_std(
                    [row["fid_delta_no_ot_minus_ot"] for row in rows]
                ),
                "ot_is": mean_std([row["ot_is"] for row in rows]),
                "no_ot_is": mean_std([row["no_ot_is"] for row in rows]),
                "paired_is_delta_no_ot_minus_ot": mean_std(
                    [row["is_delta_no_ot_minus_ot"] for row in rows]
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
