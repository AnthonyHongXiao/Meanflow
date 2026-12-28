"""Exercise real CLI parsing, safe EMA loading and paired reporting on CPU."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_pair


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coeff = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, r, t, y=None):
        assert not self.training and not self.coeff.requires_grad
        assert x.dtype == torch.float32 and r.shape == t.shape == y.shape == (len(x),)
        return self.coeff * x


class PairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a, self.b = self.root / "early_secret.pt", self.root / "late_secret.pt"
        torch.save({"coeff": torch.tensor(.25)}, self.a)
        torch.save({"ema": {"coeff": torch.tensor(.5)}}, self.b)
        mock = patch.object(run_pair, "_make_sit", side_effect=lambda name: Toy())
        mock.start()
        self.addCleanup(mock.stop)

    def trial(self, cross=True, batch=2):
        out = self.root / str(batch) / "summary.json"
        args = ["--model", "XL", "--early", str(self.a), "--late", str(self.b),
                "--h", ".25", "--out", str(out), "--batch", str(batch), "--samples", "5",
                "--device", "cpu", "--probes", "2"]
        run_pair.main(args + (["--cross-hop"] if cross else []))
        text = out.read_text()
        self.assertNotIn("secret", text)
        self.assertNotIn(str(self.root), text)
        return json.loads(text)

    def test_paired_standard_error(self):
        diff = torch.tensor([-1., 2., 3., -2.], dtype=torch.float64)
        result = run_pair._paired(diff)
        self.assertEqual(result["mean"], .5)
        self.assertAlmostEqual(result["se"], (17/12)**.5)

    def test_signed_paired_contrasts(self):
        data = self.trial()
        self.assertEqual(data["sha256"]["A"], hashlib.sha256(self.a.read_bytes()).hexdigest())
        self.assertEqual((data["seed"], data["probe_seed"]), (800121, 800073))
        coeff = {"A": .25, "B": .5}
        true = {}
        for arm in ("AA", "AB", "BA", "BB"):
            first, second = map(coeff.get, arm)
            true[arm] = ((1-.75*first)*(1-.25*second))**2
            for key in ("mean", "median", "p90"):
                self.assertAlmostEqual(data["arms"][arm]["je_one"][key], (1-first)**2)
                self.assertAlmostEqual(data["arms"][arm]["je_two"][key], true[arm])
            self.assertLess(data["max_abs_closure"][arm], 1e-10)
        for contrast in ("BA-AA", "AB-AA", "BB-AA", "BB-BA-AB+AA"):
            v = data["paired"][contrast]["je_two"]
            expected = true[contrast[:2]] - true["AA"] if len(contrast) == 5 else (
                true["BB"] - true["BA"] - true["AB"] + true["AA"])
            self.assertAlmostEqual(v["mean"], expected)
            self.assertEqual(v["se"], 0.)

    def test_default_arms_and_strict_ema(self):
        data = self.trial(cross=False)
        self.assertEqual(set(data["arms"]), {"AA", "BB"})
        self.assertEqual(set(data["paired"]), {"BB-AA"})
        torch.save({"model": {"coeff": torch.tensor(1.)}}, self.b)
        with self.assertRaises(ValueError):
            self.trial(batch=3)
        torch.save({"ema": {"other": torch.tensor(1.)}}, self.b)
        with self.assertRaises(RuntimeError):
            self.trial(batch=4)


if __name__ == "__main__":
    unittest.main()
