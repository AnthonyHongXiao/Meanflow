"""Fixed-NFE time grids and bounded local rollout search for MeanFlow."""
import numpy as np


def valid_grid(values):
    """Return strictly descending, reproducibly rounded time nodes."""
    grid = tuple(round(float(value), 6) for value in values)
    if grid[0] != 1 or grid[-1] != 0 or any(a <= b for a, b in zip(grid, grid[1:])):
        raise ValueError(f"Invalid time grid {grid}")
    return grid


def quantile_grid(times, interval_weights, nfe):
    weights = np.asarray(interval_weights, dtype=np.float64)
    if len(weights) + 1 != len(times) or not np.isfinite(weights).all():
        raise ValueError("Expected one finite weight per time interval.")
    weights = np.maximum(weights, max(1e-12, float(np.mean(weights)) * 0.05))
    cdf = np.r_[0.0, np.cumsum(weights)]
    grid = np.interp(np.linspace(0, cdf[-1], nfe + 1), cdf, times)
    return valid_grid(grid)


def candidates(nfe, geometry_grids):
    u = np.linspace(0, 1, nfe + 1)
    yield "uniform", valid_grid(1 - u)
    yield from geometry_grids.items()
    if nfe == 2:
        for middle in (0.06, 0.12, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.88, 0.94):
            yield f"middle-{middle:g}", valid_grid((1, middle, 0))
    else:
        for power in (1.5, 2.5):
            yield f"power-near-noise-{power}", valid_grid(1 - u ** power)
            yield f"power-near-data-{power}", valid_grid((1 - u) ** power)
        yield "cosine", valid_grid((1 + np.cos(np.pi * u)) / 2)


def refine(grid):
    nfe = len(grid) - 1
    if nfe == 2:
        center = grid[1]
        for offset in (-0.07, -0.035, 0.035, 0.07):
            yield valid_grid((1, min(0.99, max(0.01, center + offset)), 0))
        return
    for index in sorted({1, nfe // 2, nfe - 1}):
        for neighbor in (index - 1, index + 1):
            changed = list(grid)
            changed[index] += 0.35 * (changed[neighbor] - changed[index])
            yield valid_grid(changed)
