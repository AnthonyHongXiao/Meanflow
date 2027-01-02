"""One-off paired XL diagnostic. Does not write to official FID directories."""
from pathlib import Path
import math
import json
import os
import subprocess as sp
import sys
import time

N = Path(__file__).resolve().parent
D = N.parent
X = N / 'XL-extra-20270102'
OUT = X / 'seed100-10k'
STEPS = {3: 1000800, 4: 1029237}
SHA = {3: 'd4dde967d5d5dc31ac90cc9e2b9d474b16054c4c163bd12db834c82eef21f8d2',
       4: '48a50b76afcabba7cd52640c8eef036de89ce31bd9004a0b1cf85d7f17b97b1a'}
GRIDS = [(1., 0.), (1., .5, 0.), (1., .4, 0.), (1., .6, 0.)]
SEED = 100
COUNT = 10000


def put(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def diagnostic(device, cpu=False):
    import numpy as np
    import jax
    import jax.numpy as jnp
    import score
    sys.path.insert(0, str(X))
    import additional_score
    assert Path.cwd() == D and device in STEPS
    if not cpu:
        assert jax.default_backend() == 'gpu' and jax.device_count() == 1
        assert os.environ['CUDA_VISIBLE_DEVICES'] == (D/'gpu.ids').read_text().splitlines()[device]
    else:
        assert jax.default_backend() == 'cpu'
    # The two original checkpoint readers verify the archived EMA. Their sample loops are unused.
    model, ema, step, sha = (score.load('XL', 0) if device == 3 else additional_score.load('XL', 1029237))
    assert step == STEPS[device] and sha == SHA[device]

    @jax.jit
    def sample(params, idx, grid, seed):
        n = grid.shape[0]-1
        w, lo, hi = (8., .42, .62) if n == 1 else (4., .36, .64)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), idx)
        noise = jax.random.split(key, 3)[1]
        x = jax.random.normal(noise, (80,32,32,4), dtype=model.dtype)
        labels = (jnp.arange(80, dtype=jnp.int32)+idx*80) % 1000
        def update(i, z):
            return model.apply({'params':params}, z, labels, i, grid, w, lo, hi, method=model.sample_one_step)
        return jax.lax.fori_loop(0, n, update, x)

    for g in GRIDS:
        z = jax.eval_shape(sample, ema, jnp.int32(0), jnp.array(g, dtype=jnp.float32), jnp.int32(SEED))
        assert z.shape == (80, 32, 32, 4)
    if cpu:
        print('CPU verified', step, sha, GRIDS, flush=True)
        return
    resize = score.resize_func()
    decode, vae = score.decoder()
    extract, inception = score.inception_net()
    mu, sigma = [np.asarray(q, dtype='float64') for q in score.reference()]
    vae, inception, ema = [jax.device_put(t, jax.devices('gpu')[0]) for t in (vae, inception, ema)]
    def pixels(i, grid, seed):
        z = sample(ema, jnp.int32(i), jnp.array(grid, dtype=jnp.float32), jnp.int32(seed))
        assert bool(jnp.isfinite(z).all())
        batches = []
        for j in range(0,80,8):
            x, ok = decode(vae, z[j:j+8])
            assert bool(ok)
            batches.append(np.asarray(x))
        return np.concatenate(batches)

    # The default sampler should reproduce the archived first batch on the old seed.
    archive = (D/'I-XL/native-fid/epoch-00' if device == 3 else X/'I-XL/native-fid/step-1029237')
    checks = {}
    for grid in GRIDS[:2]:
        n = len(grid)-1
        with np.load(archive/f'nfe-{n}/paired-first-batch.npz', allow_pickle=False) as old:
            ref = old['images'].astype(np.float32)
            assert int(old['seed']) == 99
        test = pixels(0, grid, 99).astype(np.float32)
        err = float(np.abs(test-ref).mean())
        print('seed 99 replay', n, err, flush=True)
        assert err < .1
        checks[n] = err
    rows = []
    for grid in GRIDS:
        f = np.empty((COUNT,2048), np.float32)
        for i in range(COUNT//80):
            if i % 25 == 0:
                print('grid', grid, 'generated', i*80, time.time(), flush=True)
            arr = pixels(i, grid, SEED)
            assert arr.shape == (80,256,256,3) and arr.std() > 1
            f[i*80:(i+1)*80] = np.asarray(extract(inception, resize(arr)))
        assert np.isfinite(f).all()
        v = f.astype('float64')
        s = np.cov(v, rowvar=False)
        cross = np.sqrt(np.linalg.eigvals(s.dot(sigma)).astype('complex128')).real.sum()
        delta = v.mean(0)-mu
        fid = float(delta.dot(delta)+np.trace(s)+np.trace(sigma)-2*cross)
        assert math.isfinite(fid) and fid > 0
        rows.append(dict(grid=grid, nfe=len(grid)-1, fid=fid))
        print('diagnostic only', step, rows[-1], flush=True)
        put(OUT/f'{step}.json', dict(samples=COUNT, seed=SEED, ema_sha256=sha, step=step,
                                      replay_error=checks, rows=rows, diagnostic_only=True))


def run(lock_fd):
    """Use physical devices 3 and 4 only after the L/2 hold is verified."""
    OUT.mkdir(exist_ok=True)
    if (OUT/'comparison.json').exists():
        return
    ids = (D/'gpu.ids').read_text().splitlines()
    procs = []
    try:
        for card, step in STEPS.items():
            def query(q):
                return sp.check_output(['nvidia-smi', '-i', str(card), '--query-'+q,
                                       '--format=csv,noheader,nounits'], text=True, timeout=15).strip()
            assert query('gpu=uuid') == ids[card] and not query('compute-apps=pid')
            assert not (N/'I-XL/pause.request').exists()
            assert not (N/'I-XL/native-fid/hold.request').exists()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=ids[card], XLA_PYTHON_CLIENT_MEM_FRACTION='.85',
                       JAX_PLATFORMS='cuda,cpu', TRAIN_BS='256', SCORE_SEED='99',
                       EVAL_TORCH_SITE=(N/'torch-site.txt').read_text().strip(),
                       PYTHONPATH=':'.join(str(D/f) for f in ['eval_inputs/deps','imf-src','eval_inputs']))
            with (OUT/f'{step}.log').open('a') as fp:
                procs.append(sp.Popen(['env/bin/python','-B','-u',str(Path(__file__).resolve()),str(card)],
                                       cwd=D, env=env, stdin=sp.DEVNULL, stdout=fp,
                                       stderr=sp.STDOUT, pass_fds=(lock_fd,)))
        deadline = time.monotonic()+1800
        for p in procs:
            assert p.wait(timeout=max(1,deadline-time.monotonic())) == 0
        a,b = [json.loads((OUT/f'{s}.json').read_bytes()) for s in STEPS.values()]
        assert a['seed'] == b['seed'] == SEED and a['samples'] == b['samples'] == COUNT
        assert len(a['rows']) == len(b['rows']) == len(GRIDS)
        diffs = []
        for grid,x,y in zip(GRIDS,a['rows'],b['rows']):
            assert list(grid) == x['grid'] == y['grid']
            diffs.append(dict(grid=grid, delta=y['fid']-x['fid']))
        put(OUT/'comparison.json',dict(diagnostic_only=True,release=a,post=b,contrasts=diffs))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=20)


if __name__ == '__main__':
    diagnostic(int(sys.argv[1]), '--cpu' in sys.argv)
