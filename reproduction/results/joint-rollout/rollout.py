"""Reproduce two-step calibration and the joint NFE 1/2 decision, using Python 3.

The evaluate callback accepts a time grid, seed and image count, in that order.
It must return a positive scalar FID on a fixed model and class distribution.
Only scores obtained with the confirmation seed enter model selection.
"""
import json
import math
from pathlib import Path

COARSE = (0.12, 0.20, 0.25, 0.35, 0.50, 0.68)
SCREEN = (19, 8192)
CONFIRM = (0, 50176)


def refine(h):
    """Bisect the two adjacent intervals in log odds."""
    bracket = (0.055,) + COARSE + (0.83,)
    i = bracket.index(h)

    def mid(a, b):
        v = math.sqrt(a * b / ((1 - a) * (1 - b)))
        return round(v / (1 + v), 6)

    return mid(bracket[i-1], h), mid(h, bracket[i+1])


def rollout(evaluate):
    """Select one interior node without using the final seed for tuning."""
    def measure(grid, protocol):
        value = float(evaluate(grid, *protocol))
        if not math.isfinite(value) or value <= 0:
            raise ValueError('invalid FID')
        return value

    losses = {}

    def best():
        return min(losses, key=lambda h: (losses[h], h))

    one = measure([1., 0.], CONFIRM)
    for h in COARSE:
        losses[h] = measure([1., h, 0.], SCREEN)
    for h in refine(best()):
        losses[h] = measure([1., h, 0.], SCREEN)
    h = best()
    two = measure([1., h, 0.], CONFIRM)
    return dict(fid1=one, fid2=two, h=h, screen=list(losses.items()))


def joint(point, baseline):
    ratios = [point[k] / baseline[k] for k in ('fid1', 'fid2')]
    return max(ratios), math.sqrt(math.prod(ratios))


def rank_key(records, baseline, offset=0):
    """Rank the last two pairs of the 12K pilot. Smaller is better."""
    pairs = [joint(records[offset+i], baseline) for i in (3000, 6000, 9000, 12000)]
    return tuple((x+y)/2 for x, y in zip(*pairs[-2:]))


def schedule(recipe, step, end_step):
    """Training LR, Bellman coefficient and P(r=t) for a cumulative update."""
    if recipe == 'l_vt_cool9':
        assert 9000 < step <= end_step == 500400
        peak, weight, p = 1e-6, .3, .75
    else:
        assert recipe in ('l_xt_ramp', 'xl_xt_ramp')
        assert 0 < step <= end_step == (500400 if recipe == 'l_xt_ramp' else 200160)
        peak, weight = 1.5e-6, .1
        p = .5 * min(1., max(0., (step-3000)/9000))
    u = min(1., max(0., (step-12000)/24000))
    lr = peak * (2+math.cos(math.pi*u))/3
    if step > .8 * end_step:
        v = (step/end_step - .8) / .2
        lr *= .55 + .45 * math.cos(math.pi*v)
    return lr, weight, p


def audit(record):
    """Replay path selection from the saved eight probes and two final FIDs."""
    scores = {(h, *SCREEN): v for h, v in record['screen']}
    scores[(None, *CONFIRM)] = record['fid1']
    scores[(record['h'], *CONFIRM)] = record['fid2']

    def read(grid, seed, count):
        return scores.pop((grid[1] if len(grid) == 3 else None, seed, count))

    found = rollout(read)
    assert len(record['screen']) == 8 and not scores
    assert all(record[k] == found[k] for k in ('fid1', 'fid2', 'h'))
    return found


if __name__ == '__main__':
    for h in COARSE:
        a, b = refine(h)
        assert 0 < a < h < b < 1
        result = rollout(lambda grid, seed, n: 3.0 + (grid[1]-h)**2)
        assert audit(result)['h'] == h
    path = Path(__file__).with_name('confirmed.json')
    if path.exists():
        verified = json.loads(path.read_text(encoding='utf8'))
        for k, record in verified.items():
            p = audit(record)
            base = verified[k.split('_')[0]+'_source-0']
            print(k, p['fid1'], p['fid2'], p['h'], joint(p, base))
