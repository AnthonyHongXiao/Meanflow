"""Replay real shortlists. The validation scores below are synthetic."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import snap_rollout_check as check


ROOT = Path(__file__).resolve().parents[1] / 'results/posttrain-t12-01'


def screen(arm):
    row = check.read(ROOT / arm / 'fid-0048000.json')['rows'][1]
    return dict(h=row['selected']['grid'][1], screen=row['screen'])


def row(h, split, fid):
    return dict(grid=[1., h, 0.], seed_start=split[0], samples=split[1], fid=fid)


class SnapTest(unittest.TestCase):
    def test_real_shortlist(self):
        self.assertEqual(check.shortlist(screen('Snap-XL-p50')), [.5, .593122])
        f = screen('Snap-XL-p0')
        self.assertEqual(check.shortlist(f)[0], .593122)
        self.assertEqual(len(check.shortlist(f)), 2)
        # The historical 50K values cannot be used to select a new winner.
        pair = check.read(ROOT / 'Snap-XL-p50/fid-0048000-h0593122.json')
        with self.assertRaises(ValueError):
            check.select([.5, .593122], [pair['adaptive_48'], pair['selected']])

    def test_two_finalists_and_anchor(self):
        f = screen('Snap-XL-p50')
        f['screen'][-1]['fid'] = 10.
        self.assertEqual(check.shortlist(f), [.5, .68, check.ANCHOR])
        for change in ({'seed_start': 0}, {'samples': 8000}, {'grid': [1., .6, 0.]},
                       {'fid': float('nan')}):
            bad = copy.deepcopy(f)
            bad['screen'][-1].update(change)
            with self.assertRaises(ValueError):
                check.shortlist(bad)

    def test_reject_bad_validation(self):
        a, b = [row(h, check.VALIDATION, 2.) for h in (.5, check.ANCHOR)]
        self.assertEqual(check.select([.5, check.ANCHOR], [a, b]), check.ANCHOR)
        for rows in ([a], [a, a], [a, dict(b, fid=float('inf'))],
                     [a, dict(b, seed_start=950000)], [a, dict(b, samples=8192)]):
            with self.assertRaises(ValueError):
                check.select([.5, check.ANCHOR], rows)
        splits = [set(range(s, s+n)) for s, n in (check.SCREEN, check.VALIDATION, check.TEST)]
        self.assertEqual(len(set.union(*splits)), sum(map(len, splits)))

    def test_freeze_before_test_and_resume(self):
        checks = [([.5, check.ANCHOR], check.ANCHOR, 1),
                  ([.5, .68, check.ANCHOR], .68, 2),
                  ([check.ANCHOR, .5], check.ANCHOR, 0)]
        for candidates, wanted, n_extra in checks:
            with self.subTest(h=wanted), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                calls = []
                plan = dict(candidates=candidates, ema_sha256='fixture')

                def confirm():
                    self.assertEqual(check.read(out / 'decision.json')['h'], wanted)
                    return row(candidates[0], check.TEST, 1.)

                def score(h, split):
                    calls.append((h, split))
                    if split == check.TEST:
                        self.assertTrue((out / 'decision.json').exists())
                        return row(h, split, 3.)
                    return row(h, split, 2. if h == wanted else 2.5)

                first = check.evaluate(out, plan, score, confirm)
                self.assertEqual(first['validated']['grid'][1], wanted)
                self.assertEqual(first['geometric_rollout']['fid'], 1.)
                again = check.evaluate(out, plan, score, confirm)
                self.assertEqual(first, again)
                self.assertEqual(len(calls), len(candidates) + n_extra)
                with self.assertRaises(ValueError):
                    check.evaluate(out, dict(plan, ema_sha256='different'), score, confirm)


if __name__ == '__main__':
    unittest.main()
