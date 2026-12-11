"""Calibrate a six-step time grid and sample with a Gsunshine MeanFlow checkpoint."""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

SCREEN = (1319, 4096)
RERANK = (1601, 16384)
HOLDOUT = (2237, 2621)
HEADS = (0.26, 0.32, 0.38)
RATIOS = (0.45, 0.55, 0.65)
INITIAL_STD = 1.014
ARCHIVE = Path(__file__).resolve().parent / (
    "results/cifar10-posttraining/metrics/cifar-geometric-rollout"
)


@dataclass(frozen=True)
class Schedule:
    times: tuple[float, ...]
    initial_std: float = 1.0

    def __post_init__(self):
        times = tuple(round(float(t), 6) for t in self.times)
        if (
            len(times) < 2
            or times[0] != 1
            or times[-1] != 0
            or not all(left > right for left, right in zip(times, times[1:]))
        ):
            raise ValueError("Expected strictly decreasing time points from 1 to 0")
        if not math.isfinite(self.initial_std) or self.initial_std <= 0:
            raise ValueError("Initial noise standard deviation must be finite and positive")
        object.__setattr__(self, "times", times)


def geometric_grid(head, ratio, nfe=6, initial_std=INITIAL_STD):
    """Place the first intermediate time at head and geometrically decay the rest."""
    return Schedule((1.0, *(head * ratio**i for i in range(nfe - 1)), 0.0), initial_std)


def refine(schedule):
    head, ratio = schedule.times[1], schedule.times[2] / schedule.times[1]
    yield from (geometric_grid(head + offset, ratio) for offset in (-0.023, 0.023))
    yield from (geometric_grid(head, ratio + offset) for offset in (-0.045, 0.045))
    yield from (replace(schedule, initial_std=std) for std in (1.010, 1.018))
    for index, direction in product((2, 4), (-1, 1)):
        times = list(schedule.times)
        times[index] += 0.24 * (times[index + direction] - times[index])
        yield Schedule(tuple(times), schedule.initial_std)


def calibrate_six_step(score):
    """Return the selected schedule and the number of candidates scored.

    The score(schedule, seed, count) callback runs FID with the same checkpoint,
    reference set, and seeded input stream for all schedules in a stage.
    """
    coarse = [geometric_grid(h, q) for h, q in product(HEADS, RATIOS)]
    screen = {path: score(path, *SCREEN) for path in coarse}
    centers = sorted(coarse, key=screen.__getitem__)[:2]
    fine = dict.fromkeys(path for center in centers for path in refine(center) if path not in screen)
    screen.update((path, score(path, *SCREEN)) for path in fine)
    finalists = sorted(screen, key=screen.__getitem__)[:3]
    return min(finalists, key=lambda path: score(path, *RERANK)), len(screen)


def rollout(net, noise, schedule):
    """Generate samples from unit Gaussian noise, using one network call per interval.

    net uses the Gsunshine interface net(z, (current_time, time_span), condition).
    Both tested Bellman objectives retain this average-velocity output interface.
    """
    state = noise * schedule.initial_std
    batch = noise.shape[0]
    for t, r in zip(schedule.times, schedule.times[1:]):
        now = noise.new_full((batch,), t)
        goal = noise.new_full((batch,), r)
        state = state - (t - r) * net(state, (now, now - goal), None)
    return state


def replay(score_path, reference_path):
    """Verify the archived candidate ranking and held-out means without a GPU."""
    scores = {}
    for row in json.loads(score_path.read_text(encoding="utf-8")):
        schedule = Schedule(tuple(row["times"]), row["initial_std"])
        key = (schedule, row["seed"], row["samples"])
        model_scores = scores.setdefault(row["model"], {})
        if key in model_scores or not math.isfinite(row["fid"]):
            raise ValueError(f"Duplicate or invalid FID record for {row['model']}: {key}")
        model_scores[key] = row["fid"]

    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    for row in reference["rows"]:
        model = f"{row['arm']}-e{row['epoch']:02d}"
        spec = row["sampler"]
        expected = Schedule(tuple(spec["times"]), spec["initial_std"])
        values = scores[model]
        if row["method"] == "compact":
            selected, count = calibrate_six_step(lambda path, seed, n: values[path, seed, n])
            if (selected, count) != (expected, row["screened"]):
                raise ValueError(f"The candidate ranking did not reproduce {model}")
        held_out = {str(seed): values[expected, seed, reference["samples"]] for seed in HOLDOUT}
        if held_out != row["fid"] or not math.isclose(fmean(held_out.values()), row["mean"]):
            raise ValueError(f"Held-out FID does not match {model} {row['method']}")
        print(f"{model:<14} {row['method']:<9} FID {row['mean']:.6f}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Replay the measured six-step CIFAR-10 calibration.")
    parser.add_argument("--scores", type=Path, default=ARCHIVE / "scored-rollouts.json")
    parser.add_argument("--reference", type=Path, default=ARCHIVE / "final-result.json")
    args = parser.parse_args()
    replay(args.scores, args.reference)
