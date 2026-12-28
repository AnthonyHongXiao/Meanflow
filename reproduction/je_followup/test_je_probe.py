"""Run from this directory with python3 -B -m unittest -v test_je_probe."""
import unittest

import torch

from je_probe import native_edge, observe


class ProbeTests(unittest.TestCase):
    def test_diagonal_signed_cancellation(self):
        z = torch.tensor([[1., -1.], [2., 3.]], dtype=torch.float64)
        # u=x. At t=1 the direct map is constant; use u=x/2 instead.
        edge = native_edge(lambda x, r, t: .5 * x)
        with torch.no_grad():
            rows = observe(edge, z, .5, sample_ids=[7, 8])
        for name, expect in dict(je_one=.5**2, je_two=.75**4, je_first=.75**2,
                                 je_second=.75**2, je_residual=.0625**2, cross=.0625).items():
            torch.testing.assert_close(rows[name], torch.full_like(rows[name], expect))
        rows = observe(lambda x, t, r: x if t - r == 1 else .5 * x,
                       z, .5, sample_ids=[7, 8])
        self.assertTrue((rows["cross"] == -1.5).all())
        self.assertTrue((rows["je_two"] == .25**2).all())

    def test_chain_order_and_output_units(self):
        # A swaps coordinates and scales the first; B rescales asymmetrically.
        def step(x, t, r):
            if t == 1 and r == 0:
                return x
            if t == 1:
                return torch.stack([2*x[:, 1], x[:, 0]], 1)
            return x * x.new_tensor([3., 5.])
        z = torch.tensor([[1., 2.], [3., 4.]])
        rows = observe(step, z, .4, sample_ids=[0, 1], probes=1,
                       readout=lambda x: x[:, :1])
        for name, value in dict(je_first=2.5, je_second=9., je_two=36., je_one=1.,
                                je_residual=37., cross=-2.).items():
            # Direct row [1,0], composed row [0,6], orthogonal => zero cross
            # between final maps; D=[-1,6] has cross -2 with the direct row.
            torch.testing.assert_close(rows[name], torch.full_like(rows[name], value))

    def test_nonlinear_midpoint(self):
        z = torch.tensor([[1.], [2.]])
        rows = observe(lambda x, t, r: x.square(), z, .4, sample_ids=[4, 8])
        torch.testing.assert_close(rows["je_two"], (4*z[:, 0]**3).double().square())
        torch.testing.assert_close(rows["je_second"], (2*z[:, 0]**2).double().square())

    def test_paired_probes_and_sharding(self):
        z = torch.arange(18, dtype=torch.float64).reshape(3, 6) / 20
        ids = [23, 24, 11]
        state = torch.random.get_rng_state()
        edge = lambda x, t, r: x + (t-r)*x.roll(1, 1)**2
        rows = observe(edge, z, .25, sample_ids=ids)
        torch.testing.assert_close(rows["je_one"] + rows["je_residual"] + rows["cross"],
                                   rows["je_two"])
        # Same map on both paths, with a dense Jacobian and just one probe.
        def identical(x, t, r):
            return x if r > 0 else x + x.roll(1, 1)
        same = observe(identical, z, .5, sample_ids=ids, probes=1)
        self.assertTrue((same["je_residual"] == 0).all())
        sub = observe(edge, z[[2, 0]], .25, sample_ids=[11, 23])
        for name in rows:
            torch.testing.assert_close(sub[name], rows[name][[2, 0]])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_bad_inputs(self):
        z = torch.zeros(2, 3)
        for ids, h in [([1, 1], .5), ([1, 2], 0), ([1], .5)]:
            with self.assertRaises(ValueError):
                observe(lambda x, t, r: x, z, h, sample_ids=ids)
        with self.assertRaises(ValueError):
            observe(lambda x, t, r: x.detach(), z, .5, sample_ids=[0, 1])


if __name__ == "__main__":
    unittest.main()
