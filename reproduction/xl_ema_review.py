"""One native XL/2 review at epoch 7, two paired EMA controls on the same GPUs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ORIGINAL = '684a29f52ef459d9deb09bbf570702bce2d8f81000bab68bb8b656a3dee5fa5d'
CONTROL = '953fa29d31c6f5ca3b1fa39a5db80fd6e570daa6872ff0b801d32d03b396d168'
MODES = ('frozen_online', 'update_only')
STEP = 1035828
EPOCH = 7


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check_scores(directory, mode, main):
    scores = []
    for n in (1, 2):
        f = directory / mode / 'epoch-07' / f'nfe-{n}'
        z = read(f / 'score.json')
        w = read(f / 'construction.json')
        src = main[n-1]
        assert w['mode'] == mode and w['step'] == STEP and w['diagnostic_only']
        assert w['actual'] == src['ema_sha256'] and w['derived'] == z['ema_sha256']
        assert w['max_reconstruction_error'] < 1e-5
        assert w['online'] == '8fcfa1789f7a9fcfeba5d07dc7d431f9c7dcf1034ac091190c00b47eb1bbcc81'
        assert z['nfe'] == n and z['step'] == STEP and z['samples'] == 50000 and z['seed'] == 99
        assert all(z[k] == src[k] for k in ('model', 'epoch', 'nfe', 'batch', 'omega', 'interval',
                                           'grid', 'reference', 'evaluator', 'samples', 'seed'))
        assert 0 < z['fid'] < 10000 and (f / 'paired-first-batch.npz').stat().st_size > 0
        scores.append(z)
    assert scores[0]['ema_sha256'] == scores[1]['ema_sha256']
    return scores


def controls(folder, review_lock, ids, site, primary):
    base = folder.parent
    out = folder / 'I-XL'
    root = folder / 'XL-ema-control'
    script = folder / 'xl_ema_control.py'
    assert primary['epoch'] == EPOCH and primary['model'] == 'XL'
    assert Path.cwd() == base and digest(script) == CONTROL
    status = read(out / 'status.json')
    assert status['phase'] == 'evaluating' and status['step'] == STEP
    assert status['child'] == os.getpid() and status['gpus'] == [0, 2]
    root.mkdir(exist_ok=True)
    main = [read(out / 'native-fid' / 'epoch-07' / f'nfe-{n}' / 'score.json') for n in (1, 2)]
    assert [v['fid'] for v in main] == primary['fid']
    assert main[0]['ema_sha256'] == main[1]['ema_sha256']
    result = dict(diagnostic_only=True, phase='starting', epoch=EPOCH, standard=main, controls={})

    def save(phase):
        result.update(phase=phase, updated=time.time())
        tmp = root / 'progress.tmp'
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        tmp.replace(root / 'progress.json')

    save('starting')
    try:
        for mode in MODES:
            if any(f.exists() for f in (root/'skip.request', out/'pause.request',
                                        out/'native-fid'/'hold.request')):
                save('held')
                return
            assert shutil.disk_usage(base).free > 165*2**30
            save(mode)
            jobs = []
            try:
                for n, gpu in ((1, 0), (2, 2)):
                    dest = root / mode / 'epoch-07' / f'nfe-{n}'
                    if (dest / 'score.json').exists():
                        continue
                    def query(flag):
                        return subprocess.check_output(['nvidia-smi', '-i', str(gpu), flag,
                                                        '--format=csv,noheader'], text=True, timeout=15).strip()
                    assert query('--query-gpu=uuid') == ids[gpu]
                    for _ in range(20):
                        if not query('--query-compute-apps=pid'):
                            break
                        time.sleep(2)
                    else:
                        raise RuntimeError('Device unavailable')
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=ids[gpu], JAX_PLATFORMS='cuda,cpu',
                               XLA_PYTHON_CLIENT_MEM_FRACTION='.85', TRAIN_BS='256', SCORE_SEED='99',
                               EVAL_TORCH_SITE=site, PYTHONPATH=':'.join(str(base / p) for p in
                               ['eval_inputs/deps', 'imf-src', 'eval_inputs']))
                    with (root / f'{mode}-nfe{n}.log').open('a') as log:
                        cmd = ['env/bin/python', '-B', '-u', str(script), mode, '7', str(n), '--score']
                        jobs.append(subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                     stderr=subprocess.STDOUT, pass_fds=(review_lock.fileno(),)))
                deadline = time.monotonic() + 2700
                for job in jobs:
                    if job.wait(timeout=max(1, deadline - time.monotonic())):
                        raise RuntimeError(f'{mode} worker failed')
            finally:
                for job in jobs:
                    if job.poll() is None:
                        job.terminate()
                        try:
                            job.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            job.kill()
                            job.wait()
            result['controls'][mode] = check_scores(root, mode, main)
        save('complete')
    except Exception as error:
        result['error'] = repr(error)
        save('attention')
        raise


def patched(source):
    if hashlib.sha256(source).hexdigest() != ORIGINAL:
        raise ValueError('Unexpected native review version')
    before = b' put(dest,result)\n'
    assert source.count(before) == 1
    hook = b""" if k==7 and model=='XL' and bs==256:
  try:
   from xl_ema_review import controls
   controls(N,lock,ids,site,result)
  except Exception as err:
   print('Independent EMA audit needs review',repr(err),flush=True)
"""
    return source.replace(before, hook + before)

def install(folder):
    """Install only the epoch-7 evaluation hook, preserving the pinned review."""
    source = folder / "review_XL_epoch.py"
    assert digest(folder / "xl_ema_control.py") == CONTROL
    original = source.read_bytes()
    changed = patched(original)
    compile(changed, str(source), "exec")
    backup = folder / "review_XL_epoch.before_ema"
    if not backup.exists():
        with backup.open("xb") as f:
            f.write(original)
    if backup.read_bytes() != original:
        raise ValueError("Review backup differs")
    temp = folder / "review_XL_epoch.ema.tmp"
    with temp.open("xb") as f:
        f.write(changed)
    if source.read_bytes() != original:
        raise RuntimeError("Review changed during install")
    temp.replace(source)
    assert source.read_bytes() == changed
