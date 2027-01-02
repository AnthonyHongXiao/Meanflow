"""Schedule only the existing Snap P=50% trainer and evaluator on their original device."""
from pathlib import Path
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'blue-12k-20270102'))
import snap_rollout_check as check


TARGETS = (204000, 216000, 228000, 240000, 252000, 264000, 276000, 288000, 300000, 300240)
GPU = 1


def remaining(step, is_scored):
    check.require(200160 <= step <= TARGETS[-1], "Unexpected starting step")
    for target in TARGETS:
        if is_scored(target):
            check.require(step >= target, "The saved state predates a formal score")
            continue
        check.require(step <= target, "Missing earlier measurement, inspect before resuming")
        yield target
        step = target


def verify(root, uuid):
    orig = check.verify_source(root)
    cfg = check.read(Path(__file__).resolve().parent/'protocol60.json')
    assert cfg == dict(orig, epochs=60, end=300240, targets=sorted(set(orig['targets'])|set(TARGETS)))
    assert check.digest(root/'train_snap_60e.py')=='a67e8bed183fe1752a13ee288154550b9a49a79dfb5e5e2a7b150bad7c1ea522'
    for name, sha in check.read(root / 'code_40e.json').items():
        check.require(check.digest(root / name) == sha, f"Changed source {name}")
    spec = cfg['arms'][check.ARM]
    check.require((spec['lr'], spec['weight'], spec['p'], cfg['batch']) == (3e-6, .1, .5, 256),
                  "Changed training setup")
    check.require(cfg['end'] == TARGETS[-1] and set(TARGETS) <= set(cfg['targets']), "Bad cadence")
    check.require(tuple(s for s in TARGETS if s in check.STEPS) == (),
                  "Unexpected independent validation schedule")
    check.require(uuid.startswith('GPU-') and uuid == query('gpu=uuid'), "GPU 1 changed")


def query(fields):
    return subprocess.check_output(['nvidia-smi', '-i', str(GPU), '--query-' + fields,
                                    '--format=csv,noheader,nounits'], text=True, timeout=15).strip()


def verify_pair(folder, target):
    pair = check.read(folder / f'fid-{target:07d}.json')
    check.require((pair['arm'], pair['step'], pair['sha']) == (check.ARM, target, check.SOURCE),
                  "Wrong score record")
    a, b = pair['rows']
    check.require([a['nfe'], b['nfe']] == [1, 2], "Wrong NFE")
    one, two = a['selected'], b['selected']
    check.require(one['grid'] == [1, 0] and (one['seed_start'], one['samples']) == check.TEST
                  and 0 < one['fid'] < math.inf, "Invalid NFE 1")
    frozen = check.read(folder / f'frozen-{target:07d}.json')
    check.require(frozen['step'] == target and frozen['screen'] == b['screen'], "Screen changed")
    check.checked(two, check.TEST, check.shortlist(frozen)[0])
    return one, two


def run(root, uuid):
    import fcntl
    os.chdir(root)
    folder = root / check.ARM
    lock = (folder / 'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify(root, uuid)
    step = check.read(folder / 'saved.json')['step']
    target = None

    def status(phase, **extra):
        record = dict(phase=phase, arm=check.ARM, step=step, target=target, gpus=[GPU],
                      pid=os.getpid(), time=time.time(), cadence=12000, **extra)
        path = folder / 'status.tmp'
        path.write_text(json.dumps(record, indent=2))
        path.replace(folder / 'status.json')
        print(record, flush=True)

    def launch(task, args):
        while True:
            check.require(not (folder / 'pause.request').exists(), 'pause requested')
            check.require(query('gpu=uuid') == uuid, 'Wrong physical card')
            if not query('compute-apps=pid') and int(query('gpu=memory.used')) < 150:
                break
            status('waiting_GPU', waiting_for=task)
            time.sleep(10)
        check.require(shutil.disk_usage(root).free > 100 * 2**30, 'Insufficient disk space')
        if task == 'train':
            with (folder / 'gpu_segments.jsonl').open('a') as fp:
                print(json.dumps(dict(time=time.time(), host='181', arm=check.ARM, begin=step,
                                      target=target, gpus=[GPU], global_batch=256, microbatches=[8])), file=fp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, SNAP_GPU_INDICES=str(GPU))
        log = folder / f'{task}-{target:07d}.log'
        with log.open('a') as fp:
            proc = subprocess.Popen([sys.executable, '-B', '-u', *args], cwd=root, stdout=fp,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True, env=env, pass_fds=(lock.fileno(),))
            status(task, child=proc.pid, log=log.name, active_gpus=[GPU])
            if proc.wait():
                raise RuntimeError(f'Worker exited, see {log.name}')

    try:
        for target in remaining(step, lambda t: (folder / f'fid-{t:07d}.json').is_file()):
            if step < target:
                launch('train', ['-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
                                 '--nproc-per-node=1', 'train_snap_60e.py', check.ARM, str(step), str(target)])
            step = check.read(folder / 'saved.json')['step']
            check.require(step == target and (folder / f'ema-{step:07d}.pt').is_file(), "Missing target EMA")
            launch('fid', ['eval_snap.py', check.ARM, str(step)])
            one, two = verify_pair(folder, step)
            print('formal', step, one['fid'], two['fid'], flush=True)
            if two['grid'][1] != check.ANCHOR and step not in check.STEPS:
                launch('fixed', [str(Path(__file__).resolve()), str(root), uuid, '--fixed', str(step)])
        status('complete')
    except Exception as exc:
        step = check.read(folder / 'saved.json')['step']
        status('stopped', reason=str(exc))
        raise


def fixed(root, uuid, step):
    """For non-audit steps only. Keep the native choice intact."""
    check.require(step in TARGETS and step not in check.STEPS, 'Unexpected step')
    folder = root / check.ARM
    _, native = verify_pair(folder, step)
    check.require(native['grid'][1] != check.ANCHOR, 'Reuse the original result')
    dest = folder / f'fixed-{step:07d}.json'
    check.require(not dest.exists(), 'Already measured')
    ema = folder / f'ema-{step:07d}.pt'
    cfg = check.verify_source(root)
    check.require(query('gpu=uuid') == os.environ['CUDA_VISIBLE_DEVICES'] == uuid and
                  not query('compute-apps=pid'), 'Wrong or occupied device')
    score = check.native_scorer(root, step, ema, cfg)(check.ANCHOR, check.TEST)
    check.checked(score, check.TEST, check.ANCHOR)
    check.pin(dest, dict(step=step, arm=check.ARM, ema_sha256=check.digest(ema),
                         selected=score, geometric_rollout=native))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('uuid')
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--verify', action='store_true')
    action.add_argument('--fixed', type=int)
    opts = cli.parse_args()
    root = opts.root.resolve()
    if opts.verify:
        verify(root, opts.uuid)
        verify_pair(root / check.ARM, 96000)
        print(TARGETS)
    elif opts.fixed:
        fixed(root, opts.uuid, opts.fixed)
    else:
        run(root, opts.uuid)
