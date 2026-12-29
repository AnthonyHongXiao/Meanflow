"""CPU checks for the fixed B/2 sampler search."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b2_nfe2_screen as screen


class ScreenTest(unittest.TestCase):
    def setUp(self):
        self.rows, self.hashes = screen.historical()

    def test_replay(self):
        plan = screen.select(self.rows)
        best = plan['exploratory_min_delta']
        self.assertEqual((plan['pairs'], plan['wins']), (21, 1))
        self.assertEqual((best['seed'], best['rng_seed'], plan['frozen_h']), (1, 1000003, .42))
        self.assertAlmostEqual(best['delta'], -.004168081253624223)
        self.assertEqual(plan['min_beta_fid']['grid'][1], .375)
        self.assertEqual(len(set(self.hashes.values())), 2)

    def test_partition(self):
        existing = {(r['seed'], r['grid'][1]) for r in self.rows}
        self.assertEqual(len(existing | set(screen.EXTRA)), 29)
        self.assertTrue(set(screen.HOLDOUT).isdisjoint(s for s, _ in existing | set(screen.EXTRA)))
        self.assertEqual(len(set(screen.HOLDOUT)), 2)
        with self.assertRaises(ValueError):
            screen.select(self.rows + [dict(self.rows[0], seed=screen.HOLDOUT[0])])
        with self.assertRaises(ValueError):
            screen.select(self.rows * 2)

    def test_reject_corrupt_scores(self):
        row = self.rows[0]
        for change in (dict(samples=4096), dict(delta=float('nan')), dict(seed=99),
                       dict(delta=row['delta'] + .0001), dict(grid=[1., .01, 0.])):
            with self.assertRaises(ValueError):
                screen.checked(dict(row, **change), row['seed'], row['grid'][1])


if __name__ == '__main__':
    unittest.main()
