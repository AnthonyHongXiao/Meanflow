"""181 B/2 XT, P=.75, 72k. Paired 50k screen followed by a locked replication."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'results/B2-sampler-benchmark'
ARCHIVE = SOURCE / 'verified-2-4-20261218.json'
EXTRA = [(seed, h) for h in (.41, .44) for seed in (0, 1, 2)] + [(3, .42), (4, .42)]
HOLDOUT = (41001, 41002)
ARMS = {'xt0': ('mf', 'lr3e-6_w0_state'), 'xt1': ('bf', 'lr3e-6_w0p1_official_state')}


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def checked(row, seed, h):
    if (not math.isfinite(row['delta']) or row['grid'] != [1., h, 0.] or row['seed'] != seed or row['samples'] != 50000
            or not 0 < h < 1 or not all(0 < row[k] < math.inf for k in ('bf', 'mf'))
            or abs(row['delta'] - (row['bf'] - row['mf'])) > 1e-10):
        raise ValueError(f'Invalid pair at seed={seed}, h={h}')
    return dict(row, delta=row['bf'] - row['mf'], rng_seed=seed * 1_000_003)


def historical():
    data = json.loads(ARCHIVE.read_text())
    hashes = {tag: data[f'results/b_xt_{arm}_72k_n2/pair-0.json']['checkpoint_sha256']
              for tag, (arm, _) in ARMS.items()}
    rows = []
    for seed in range(3):
        table = data[f'tables/2-{seed}.json']
        if not table['complete'] or (table['step'], table['nfe'], table['lr']) != (72000, 2, 3e-6):
            raise ValueError('Unexpected historical protocol')
        for method, row in table['methods'].items():
            rows.append(dict(checked(row, seed, row['grid'][1]), source=method))
    if len(rows) != 21:
        raise ValueError('Expected 21 historical pairs')
    return rows, hashes


def select(rows):
    keys = {(r['seed'], r['grid'][1]) for r in rows}
    if len(keys) != len(rows) or any(seed in HOLDOUT for seed, _ in keys):
        raise ValueError('Duplicate or held-out pair in selection')
    best = min(rows, key=lambda r: (r['delta'], r['bf'], r['seed'], r['grid'][1]))
    return dict(pairs=len(rows), wins=sum(r['delta'] < 0 for r in rows),
                exploratory_min_delta=best, min_beta_fid=min(rows, key=lambda r: r['bf']),
                held_out_seeds=HOLDOUT, frozen_h=best['grid'][1])


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def weights(runs, hashes):
    chosen = {}
    for tag, (stem, arm) in ARMS.items():
        paths = [runs / 'imagenet-b2-bellman-sampler-20261216' / (stem + '72.pt'),
                 runs / 'imagenet-b2-ablation-72k-20261216/arms' / arm / 'checkpoints/checkpoint-step0072000.pt']
        override = os.environ.get(stem.upper() + '72')
        if override:
            paths.insert(0, Path(override).resolve())
        for path in paths:
            if path.is_file() and digest(path) == hashes[tag]:
                chosen[tag] = path
                break
        else:
            raise FileNotFoundError(f'No matching {stem}72 checkpoint. Expected SHA256 {hashes[tag]}')
    return chosen


def worker(device, folder, ckpts, jobs, phase, physical):
    # Keep both models for a pair on the same GPU. No legacy progress files or scores are written.
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    sys.path[:0] = [str(folder), str(folder.parent.parent / 'source')]
    import tournament as t
    t.CK.update(ckpts)
    t.P = folder / f'gpu{physical}'
    t.prior = lambda _: None
    if t.torch.cuda.device_count() != 1 or t.tags != ('xt0', 'xt1'):
        raise RuntimeError('Expected one visible GPU and the two archived XT arms')
    print(phase, physical, device, os.getpid(), jobs, flush=True)
    result = []
    for seed, h in jobs:
        row = checked(t.pair([1., h, 0.], seed, 50000), seed, h)
        row.update(source=phase, gpu=physical, device=device)
        save(folder / phase / f'{seed}-{h}.json', row)
        result.append(row)
    return result


def evaluate(devices, folder, ckpts, jobs, phase):
    with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(worker, device, folder, ckpts, jobs[i::2], phase, physical)
                   for i, (device, physical) in enumerate(zip(devices, (0, 3)))]
        return [row for future in futures for row in future.result()]


def run(runs):
    rows, hashes = historical()
    if runs is None:
        print(json.dumps(select(rows), indent=2))
        return
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    requested = [subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=uuid',
                                          '--format=csv,noheader'], text=True).strip() for index in (0, 3)]
    if devices != requested or len(set(devices)) != 2 or not all(d.startswith('GPU-') for d in devices):
        raise ValueError('Pass the two allocated GPU UUIDs in physical order 0,3')
    folder = runs / 'b2-nfe2-pre01'
    folder.mkdir(exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ckpts = weights(runs, hashes)
        # The archived mechanism reads its protocol relative to the parent of its code directory.
        for file in ('mechanism.py', 'tournament.py', 'readout_plan.py'):
            shutil.copyfile(SOURCE / file, folder / file)
        rows.extend(evaluate(devices, folder, ckpts, EXTRA, 'screen'))
        plan = dict(select(rows), sha256=hashes, rows=rows, training_seed=137, step=72000,
                    lr=3e-6, p=.75, beta=[0., .1], nfe=2)
        frozen = folder / 'selection.json'
        if frozen.exists() and json.loads(frozen.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError('Selection changed after freeze. Inspect the stored pairs before resuming.')
        if not frozen.exists():
            save(frozen, plan)
        tests = [(seed, plan['frozen_h']) for seed in HOLDOUT]
        test = evaluate(devices, folder, ckpts, tests, 'holdout')
        summary = {k: mean(r[k] for r in test) for k in ('mf', 'bf', 'delta')}
        summary.update(wins=sum(r['delta'] < 0 for r in test), rows=test,
                       frozen_h=plan['frozen_h'], selection_sha256=digest(frozen))
        save(folder / 'holdout.json', summary)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, help='181 runs root. Omit to inspect the archive on CPU.')
    args = parser.parse_args()
    run(args.runs.resolve(strict=True) if args.runs else None)
