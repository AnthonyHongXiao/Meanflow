"""Offline checks of the archived aggregate data. Requires Python 3 and NumPy."""
import csv
import json
from pathlib import Path

import numpy as np

from feature_step import distribution_step, factor, root

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, atol=1e-10):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=atol, equal_nan=False)


def half(weights):
    w = np.array(weights, dtype=float)
    assert w.ndim == 1 and np.all(w > 0)
    return np.interp(w.sum() / 2, np.r_[0, np.cumsum(w)], np.linspace(0, 1, len(w) + 1))


def strain(blocks):
    return half(np.sqrt(np.mean(np.square(blocks), axis=0)))


def check_schedules():
    cal = json.loads((ROOT / 'calibration.json').read_text())
    l2 = cal['L2_strain_only']
    close(strain([x['clock'] for x in l2['groups']]), l2['schedule'][1])
    scores = rows('paired_fid.csv')
    assert len(scores) == 24
    for arm in ('release', 'bellman_6k'):
        data = cal[arm]
        initial = data['initial']
        q = initial['strain']
        close(strain(q['clocks']), q['h'])
        pair = {x['method']: x for x in scores if x['checkpoint'] == arm}
        assert len(pair) == 12
        close(initial['fid']['uniform_2'], float(pair['uniform']['fid_seed0']))
        close(initial['fid']['fixed_0.36'], float(pair['fixed_B']['fid_seed0']))
        choices = data['rollout']
        assert len(choices) == 9 and all(x['seed'] == 19 and x['n'] == 8192 for x in choices)
        h = {'uniform': .5, 'fixed_B': .36, 'euler_uniform': .5,
             'rollout': min(choices, key=lambda x: x['fid'])['h']}
        for method, power in data['power32'].items():
            assert len(power) == 32
            h[method] = half(np.power(power, .25))
        for mode, costs in data['boss'].items():
            curve = np.array(costs['left']) + np.array(costs['right'])
            assert curve.shape == (99,) and np.all(curve >= 0.)
            h[mode + '_plan'] = (1 + curve.argmin()) / 100
        h['transfer'] = h['euler_plan']
        assert set(h) == set(pair)
        for method, record in pair.items():
            close(h[method], float(record['h']))
            assert record['nfe'] == '2' and record['samples_per_seed'] == '4096'
            assert record['solver'] == ('euler' if method.startswith('euler_') else 'native')
            seeds = [float(record['fid_seed' + str(i)]) for i in range(3)]
            close(np.mean(seeds), float(record['mean_fid']))
        for tag, method in [('QCB', 'qc_previous'), ('Rollout', 'rollout')]:
            obs = data['finite_step_check']['metrics'][tag]
            close(obs['h'], h[method])
            rms = obs['rms']
            a, b = rms['hop1_terminal'], rms['hop2_terminal']
            close(a / rms['hop1_local'], obs['finite_gain'])
            close(a*a + b*b + 2*a*b*obs['cosine'], rms['two_minus_four']**2, 2e-7)
        print(arm, '12 paired schedules, initial QC and 4-step diagnostics OK')


def check_propagation():
    rec = json.loads((ROOT / 'propagation.json').read_text())
    records = rows('propagation.csv')
    assert len(records) == 128
    for name in ('fit', 'test'):
        group = [r for r in records if r['split'] == name]
        assert [int(r['index']) for r in group] == list(range(64))
        x = {k: np.array([float(r[k]) for r in group])
             for k in group[0] if k not in ('split', 'index') and group[0][k]}
        for k, a in x.items():
            close(a.mean(), rec[name][k])
        for a, b, c in [('p2', 'b2', 'cross'), ('direct', 'defect', 'align')]:
            close(x[a] + x[b] + x[c], x['uniform'], 2e-7)
        close(x['cross'].mean() / (2 * np.sqrt(x['p2'].mean() * x['b2'].mean())),
              rec[name]['cross_cos'])
        assert (x['cross'] < 0).sum() == rec[name]['negative_cross_count']
        if name == 'fit':
            close(np.clip(rec['h0'] - x['num'].mean() / x['den'].mean(), *rec['clip']),
                  rec['locked'])
        else:
            diff = x['step'] - x['uniform']
            close(diff.mean(), rec[name]['delta'])
            close(diff.std(ddof=1) / np.sqrt(len(diff)), rec[name]['paired_se'])
            assert (diff < 0).sum() == rec[name]['wins']
            print(f"locked h={rec['locked']:.6f}, held-out paired MSE change={diff.mean():+.6f}")


def check_feature_step():
    rng = np.random.default_rng(908)
    for n, d in [(22, 6), (6, 22), (6, 6), (2, 1)]:
        f, df = rng.normal(size=(2, n, d))
        mu = rng.normal(size=d)
        raw = rng.normal(size=(d, d))
        cov = raw @ raw.T / d
        b = root(cov)

        def distance(s):
            m, u = factor(f + s * df)
            return ((m - mu) @ (m - mu) + np.sum(u*u) + np.trace(cov)
                    - 2 * np.linalg.svd(b @ u, compute_uv=False).sum())

        result = distribution_step(f, df, mu, cov)
        close(distance(0), result['distance_at_h0'])
        assert distance(result['h'] - .5) <= result['linearized_upper_bound'] + 1e-9
        assert result['linearized_upper_bound'] <= distance(0) + 1e-9
        eps = 1e-5
        close((distance(eps) - distance(-eps)) / (2*eps), 2*result['numerator'], 1e-7)
    print('Synthetic feature update OK. No new image FID was calculated.')


def check_gram():
    data = json.loads((ROOT / 'projected_gram.json').read_text())
    for arm, negative, ratio in [('release', 137, 2.76907013), ('bellman_6k', 66, 3.54735190)]:
        gram = np.asarray(data[arm])
        assert gram.shape == (32, 32) and np.linalg.eigvalsh(gram).min() >= -1e-14
        close(gram, gram.T)
        frozen = json.loads((ROOT.parent / 'samplers' / arm / 'frozen.json').read_text())
        np.testing.assert_allclose(gram.diagonal(), frozen['methods']['QC']['power'], atol=1e-17, rtol=1e-9)
        assert (gram[np.triu_indices(32, 1)] < 0).sum() == negative
        close(gram.sum() / gram.trace(), ratio, 1e-8)
        print(arm, 'signed projection check OK')


if __name__ == '__main__':
    check_schedules()
    check_propagation()
    check_feature_step()
    check_gram()
