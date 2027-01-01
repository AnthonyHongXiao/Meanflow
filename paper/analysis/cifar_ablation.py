"""Construct the CIFAR-10 short-run ablations from the 220 stored evaluations.

Run without arguments to write the inputs for LaTeX, or pass --check to compare.
No scoring of images or new model evaluations is performed.
"""
import csv
import sys
from decimal import Decimal as D, ROUND_DOWN
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
EPOCHS = range(1, 11)
RATES = (3, 10)
SETTINGS = (('XT', 0), ('VT', 25), ('XT', 25), ('XT', 50))
PAIRS = [(lr, s, p) for lr in RATES for s, p in SETTINGS if (s, p) != ('XT', 25)]
LR = {3: r'$3\times 10^{-6}$', 10: r'$10^{-5}$'}
BUDGETS = ('fid1', 'fid2')


def read():
    out = {}
    with (ROOT / 'data/cifar.csv').open() as f:
        for r in csv.DictReader(f):
            e = int(r['epoch'])
            if r['base'] != 'MF' or r['batch'] != '64' or e not in EPOCHS:
                continue
            key = (int(D(r['lr'])*10**6), r['space'], int(D(r['p'])*100), int(D(r['beta'])*10))
            assert (r['eval_seed'], r['samples'], int(r['step'])) == ('67', '50000', e*781)
            run = out.setdefault(key, {})
            assert e not in run
            run[e] = {k: D(r[k]) for k in (*BUDGETS, 'h', 'sigma')}
    assert len(out) == 22
    assert all(sorted(v) == list(EPOCHS) for v in out.values())
    assert {k[:3] for k in out if k[3] == 0} == set(PAIRS)
    assert all((lr, s, p, b) in out for lr in RATES for s, p in SETTINGS for b in (1, 3))
    for e in EPOCHS:
        grids = {(v[e]['h'], v[e]['sigma']) for v in out.values()}
        assert (grids == {(D('0.32'), D('1.01'))}) == (e >= 8)
    for n in BUDGETS:
        def score(lr, s, p, b, e):
            return out[lr, s, p, b][e][n]
        for e in (8, 10):
            gains = sum(score(3, s, p, 1, e) < score(10, s, p, 1, e) for s, p in SETTINGS)
            assert gains == (0 if e == 8 and n == 'fid2' else 4)
        assert sum(score(3, s, p, 1, 10) < score(3, s, p, 3, 10) for s, p in SETTINGS) == 3
    return out


def line(*xs):
    return ' & '.join(xs) + r' \\'


def abs_score(x):
    return str(x.quantize(D('0.000001'), rounding=ROUND_DOWN))


def delta(x):
    return f'${x*10**3:+.3f}$'


def compare(records, key, e):
    a, b = [records[key + (j,)][e] for j in (0, 1)]
    matched = (a['h'], a['sigma']) == (b['h'], b['sigma'])
    return b['fid1']-a['fid1'], b['fid2']-a['fid2'] if matched else None


def controls(records):
    rows, changes = [], []
    for i, k in enumerate(PAIRS):
        if i == 3:
            rows.append(r'\midrule')
        cells = [LR[k[0]], k[1], str(k[2])+r'\%']
        vals = []
        for j, n in enumerate(BUDGETS):
            scores = [records[k + (b,)][8][n] for b in (0, 1)]
            cells += [r'\textbf{'+abs_score(x)+'}' if x == min(scores) else abs_score(x)
                      for x in scores]
            pair = [compare(records, k, e)[j] for e in (8, 10)]
            vals.extend(pair)
            cells.extend(map(delta, pair))
        changes.append(vals)
        rows.append(line(*cells))
    count = [sum(x < 0 for x in col) for col in zip(*changes)]
    avg = [mean(col) for col in zip(*changes)]
    assert count == [5, 0, 4, 3]
    assert max(abs(x) for row in changes for x in row) < D('.001')
    rows.append(r'\midrule')
    for label, values in [('Mean change', list(map(delta, avg))),
                          (r'Lower with $\beta=0.1$', [f'{n}/6' for n in count])]:
        rows.append(line(r'\multicolumn{5}{@{}l}{'+label+'}', *values[:2],
                         r'\multicolumn{2}{c}{}', *values[2:]))
    return rows


def scores(records, minima):
    """P=25 has a single stored unregularized run per rate, logged as VT."""
    def choice(k, n):
        window = EPOCHS if minima else (10,)
        return min((records[k][e][n], e) for e in window)
    best = {(n, pos): min((choice(k, n), k) for k in records if not pos or k[3])
            for n in BUDGETS for pos in (False, True)}
    if minima:
        assert best['fid1', False][1] == (3, 'XT', 0, 1)
        assert best['fid2', False][1] == (10, 'XT', 50, 0)
        assert [best[n, False][0][1] for n in BUDGETS] == [8, 7]
    else:
        for n in BUDGETS:
            assert best[n, True][1] == (3, 'XT', 0, 1)
            assert best[n, False][1] == (3, 'XT', 0, 0)
    rows = []
    for lr in RATES:
        if lr == 10:
            rows.append(r'\midrule')
        for s, p in SETTINGS:
            cells = [LR[lr], s, str(p)+r'\%']
            for n in BUDGETS:
                for b in (0, 1, 3):
                    k = (lr, s, p, b)
                    if k not in records:
                        assert s == 'XT' and p == 25 and b == 0
                        cells.append(r'\textit{shared}')
                        continue
                    v, e = choice(k, n)
                    cell = abs_score(v)
                    if k == best[n, True][1]:
                        cell = r'\topscore{' + cell + '}'
                    elif k == best[n, False][1]:
                        cell = r'\textbf{' + cell + '}'
                    if minima:
                        cell += r'\,(' + str(e) + ')'
                    cells.append(cell)
            rows.append(line(*cells))
    return rows


def counts(records):
    columns = []
    for e in EPOCHS:
        d = [compare(records, k, e) for k in PAIRS]
        m = [(a,b) for a,b in d if b is not None]
        columns.append([f'{sum(a<0 for a,b in d)}/6',
                        f'{sum(b<0 for a,b in m)}/{len(m)}',
                        f'{sum(a<0 and b<0 for a,b in m)}/{len(m)}'])
    assert columns[7:] == [['5/6','4/6','3/6'], ['2/6','3/6','1/6'], ['0/6','3/6','0/6']]
    for n in BUDGETS:
        def best(k, b):
            return min(r[n] for r in records[k+(b,)].values())
        assert sum(best(k,1)<best(k,0) for k in PAIRS) == 3
    return [line(t, *seq) for t, seq in zip(('NFE 1', 'NFE 2', 'Both'), zip(*columns))]


def summary(records):
    """Main-paper summary at the Table 2 budget and the common final epoch."""
    rows = []
    for e in (8, 10):
        diffs = [compare(records, k, e) for k in PAIRS]
        assert len(diffs) == 6 and all(y is not None for x,y in diffs)
        cells = [str(e)]
        for d in zip(*diffs):
            cells.extend([str(sum(x < 0 for x in d)) + '/6', delta(mean(d))])
        cells.append(str(sum(x < 0 and y < 0 for x, y in diffs)) + '/6')
        rows.append(line(*cells))
    return rows


def generate_cifar():
    records = read()
    return {f'tables/cifar_{name}.tex': '\n'.join(rows)+'\n'
            for name, rows in [('summary', summary(records)), ('paired8', controls(records)), ('final', scores(records, False)),
                               ('minima', scores(records, True)), ('history', counts(records))]}


def run(check):
    for path, text in generate_cifar().items():
        if check:
            assert (ROOT/path).read_text() == text, path
        else:
            (ROOT/path).write_text(text)
    print('Checked all 22 CIFAR runs, ten epochs, common grids, matched contrasts and budget-wise minima.')


if __name__ == '__main__':
    run('--check' in sys.argv)
