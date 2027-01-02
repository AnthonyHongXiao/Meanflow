"""Independent second round for Snap XL/2 P=50%, NFE 2.

The native driver owns the original screen, generation and scores. Read its
frozen screen, lock a validation winner, then join the original results.
No model updates and no writes to the training directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ARM = 'snap_xt_p50'
STEPS = (96000, 144000, 200160)
ANCHOR = .593122
SCREEN = (950000, 8192)
VALIDATION = (1200000, 50000)
TEST = (0, 50000)
COARSE = [.12, .20, .25, .35, .50, .68]
SOURCE = 'f112e13e238ff708c6846697f0dcde56e56efd666100dbd273266330593fb36d'
EVALUATOR = 'e32b1acc1f12356838d997db5ca4d515334a6ebe26065f18000c45db2bfcb5c3'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pin(path, data):
    """Create a record once under the run lock. Resumes must match it."""
    if path.exists():
        require(read(path) == data, f'Conflicting record {path.name}')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def checked(row, split, expected=None):
    one, h, zero = row['grid']
    require(one == 1 and zero == 0 and 0 < h < 1, 'Bad two-step grid')
    require(expected is None or h == expected, 'Wrong midpoint')
    require((row['seed_start'], row['samples']) == split, 'Wrong seed block or sample count')
    require(0 < row['fid'] < math.inf, 'Invalid FID')
    return h


def shortlist(frozen):
    rows = frozen['screen']
    grid = [checked(r, SCREEN) for r in rows]
    require(len(set(grid)) == len(grid) == 8 and grid[:6] == COARSE, 'Bad coarse grid')
    h = min(rows[:6], key=lambda r: (r['fid'], r['grid']))['grid'][1]
    bracket = [.055, *COARSE, .83]
    i = bracket.index(h)
    for b, actual in zip((bracket[i-1], bracket[i+1]), grid[6:]):
        odds = math.sqrt(h*b / ((1-h)*(1-b)))
        require(actual == round(odds / (1+odds), 6), 'Bad refinement')
    ranked = sorted(rows, key=lambda r: (r['fid'], r['grid']))
    top = [r['grid'][1] for r in ranked[:2]]
    require(top[0] == frozen['h'], 'Frozen midpoint differs from original screen')
    return list(dict.fromkeys([*top, ANCHOR]))


def select(candidates, rows):
    hs = [checked(row, VALIDATION) for row in rows]
    require(len(rows) == len(set(hs)) and set(hs) == set(candidates), 'Incomplete validation')
    scores = {h: r['fid'] for h, r in zip(hs, rows)}
    return min(candidates, key=lambda h: (scores[h], h != ANCHOR, candidates.index(h)))


def evaluate(out, plan, score, load_original):
    """The selector never receives final FIDs. Keep the original result intact."""
    pin(out / 'plan.json', plan)

    def cached(h, split):
        key = f'{split[0]}-{h:.6f}.json'
        path = out / key
        row = read(path) if path.exists() else score(h, split)
        checked(row, split, h)
        pin(path, row)
        return row

    candidates = plan['candidates']
    rows = [cached(h, VALIDATION) for h in candidates]
    winner = select(candidates, rows)
    decision = dict(validation=rows, h=winner)
    pin(out / 'decision.json', decision)
    # No access to the native confirmation file above this line.
    native = load_original()
    first = checked(native, TEST, candidates[0])
    formal = {first: native}
    for h in (ANCHOR, winner):
        if h not in formal:
            formal[h] = cached(h, TEST)
    report = dict(plan=plan, decision=decision, geometric_rollout=native,
                  fixed=formal[ANCHOR], validated=formal[winner])
    pin(out / 'comparison.json', report)
    return report


def verify_source(root):
    checks = read(root / 'code_40e.json')
    require(checks['eval_snap.py'] == EVALUATOR, 'Unexpected native evaluator')
    for name in ('eval_snap.py', 'sncommon.py', 'code/src/inference.py',
                 'code/src/training/networks.py', 'paths181.json', 'protocol.json'):
        require(digest(root / name) == checks[name], f'Changed source {name}')
    cfg = read(root / 'protocol.json')
    require(cfg['sha256'] == SOURCE and cfg['arms'][ARM]['p'] == .5, 'Wrong Snap release')
    return cfg


def native_scorer(root, step, ema, cfg):
    # Import the same generator, preprocessing and FID functions as eval_snap.py.
    lib = read(root / 'paths181.json')['lib']
    sys.path[:0] = [str(root / p) for p in ('', 'code', 'deps311', 'pins', 'deps', 'py310')] + [lib]
    import eval_snap as api
    import numpy as np
    import torch

    require(Path(api.__file__).resolve() == root / 'eval_snap.py' and api.R == root, 'Wrong Snap code')
    require(torch.cuda.device_count() == 1, 'Expected one assigned GPU')
    net, _ = api.loadnet()
    q = torch.load(ema, map_location='cpu', mmap=True, weights_only=False)
    require(q['arm'] == ARM and q['step'] == step and q['source'] == SOURCE
            and q['spec'] == cfg['arms'][ARM], 'Mismatched EMA')
    net.model.load_state_dict(q['ema'], strict=True)
    del q
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    inc = api.create_feature_extractor('inception-v3-compat', ['2048'], cuda=True, verbose=False).eval()
    ref = api.load_fid_statistics(api.BASE['fid_stats'])

    @torch.inference_mode()
    def score(h, split):
        start, count = split
        grid = [1., h, 0.]
        sc = api.configs(2, grid)
        features = []
        begin = time.monotonic()
        for lo in range(start, start+count, 32):
            seeds = list(range(lo, min(lo+32, start+count)))
            labels = torch.tensor([int(np.random.RandomState(s).choice(1000, size=1)[0])
                                   for s in seeds], device='cuda')
            arr = api.sample(net, sc, [seeds], [api.cond(net, labels)], device=torch.device('cuda'))
            require(arr.dtype == torch.uint8 and arr.shape == (len(seeds), 1, 256, 256, 3), 'Bad images')
            features.append(inc(arr[:, 0].permute(0, 3, 1, 2).contiguous().cuda())[0].cpu())
            if (lo-start) % 6400 == 0:
                print('scoring', step, start, h, lo-start, flush=True)
        f = torch.cat(features)
        require(f.shape == (count, 2048) and torch.isfinite(f).all().item(), 'Bad features')
        stats = api.fid_featuresdict_to_statistics({'2048': f}, '2048')
        gen = {k: np.asarray(v, dtype=np.float64) for k, v in stats.items() if k in ('mu', 'sigma')}
        fid = float(api.fid_statistics_to_metric(gen, ref, False)['frechet_inception_distance'])
        return dict(grid=grid, samples=count, seed_start=start, fid=fid, seconds=time.monotonic()-begin)

    return score


def gpu_idle(uuid):
    require(uuid.startswith('GPU-') and ',' not in uuid and os.environ.get('CUDA_VISIBLE_DEVICES') == uuid,
            'Set CUDA_VISIBLE_DEVICES to the assigned physical GPU UUID')

    def query(fields):
        return subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-' + fields,
                                        '--format=csv,noheader,nounits'], text=True).strip()

    actual, used, busy = query('gpu=uuid,memory.used,utilization.gpu').split(', ')
    require(actual == uuid and int(used) < 150 and int(busy) == 0
            and not query('compute-apps=pid'), 'GPU is occupied or changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snap-root', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--uuid')
    parser.add_argument('--preview', action='store_true', help='Read only, including historical screens')
    args = parser.parse_args()
    root, step = args.snap_root.resolve(), args.step
    cfg = verify_source(root)
    arm = root / ARM
    frozen = read(arm / f'frozen-{step:07d}.json')
    require(frozen['step'] == step, 'Wrong screen step')
    candidates = shortlist(frozen)
    if args.preview:
        print(json.dumps(dict(step=step, candidates=candidates)))
        return

    import fcntl
    require(step in STEPS and args.uuid and args.output, 'Missing assignment or unplanned checkpoint')
    out = args.output.resolve() / f'{step:07d}'
    require(not out.is_relative_to(root), 'Keep the extra comparison outside the training directory')
    out.mkdir(parents=True, exist_ok=True)
    with (out.parent / 'eval.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ema = arm / f'ema-{step:07d}.pt'
        formal = arm / f'fid-{step:07d}.json'
        require(formal.is_file(), 'Wait for the native evaluation')
        plan = dict(arm=ARM, step=step, nfe=2, source=SOURCE, ema_sha256=digest(ema),
                    evaluator_sha256=EVALUATOR, script_sha256=digest(Path(__file__)),
                    reference_sha256=digest(Path(read(root / 'paths181.json')['fid_stats'])),
                    screen=frozen['screen'], candidates=candidates, fixed_h=ANCHOR,
                    validation=list(VALIDATION), confirmation=list(TEST))
        scorer = None

        def score(h, split):
            nonlocal scorer
            if scorer is None:
                gpu_idle(args.uuid)
                scorer = native_scorer(root, step, ema, cfg)
            return scorer(h, split)

        def original():
            data = read(formal)
            row = data['rows'][1]
            require(data['arm'] == ARM and data['sha'] == SOURCE and data['step'] == step
                    and row['nfe'] == 2 and row['screen'] == frozen['screen'], 'Wrong formal record')
            return row['selected']

        result = evaluate(out, plan, score, original)
        print(json.dumps({k: result[k] for k in ('geometric_rollout', 'fixed', 'validated')}))


if __name__ == '__main__':
    main()
