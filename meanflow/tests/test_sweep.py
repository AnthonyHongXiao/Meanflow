import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_bellman_sweep import CONFIG_PATH, accepted_metrics, grid, train_command
from train_arg_parser import get_args_parser


class SweepTest(unittest.TestCase):
    def test_all_twelve_commands_parse_and_keep_requested_protocol(self):
        config = json.loads(CONFIG_PATH.read_text())
        jobs = list(grid(config))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({name for name, _, _ in jobs}), 12)
        for name, lr, weight in jobs:
            command = train_command(config, Path("init.pth"), Path("data"), Path(name), lr, weight)
            args = get_args_parser().parse_args(command[6:])
            self.assertEqual(args.batch_size * 4, 128)
            self.assertEqual(args.lr, lr)
            self.assertGreater(args.relax_weight, 0)
            self.assertEqual(args.relax_weight, weight)
            self.assertEqual(args.max_steps, 4000)
            self.assertEqual(args.warmup_epochs, 0)
            self.assertEqual(args.ema_decays, [])
            self.assertEqual(args.init_weights, "net_ema1")
            self.assertEqual(args.eval_weights, "net_ema")
            self.assertEqual(args.ema_decay, 0.99995)
            self.assertFalse(args.compile)
        resume = train_command(config, Path("init.pth"), Path("data"), Path("out"),
                               1e-5, 0.01, resume=Path("last.pth"))
        args = get_args_parser().parse_args(resume[6:])
        self.assertEqual(args.init_checkpoint, "")
        self.assertEqual(args.resume, "last.pth")

    def test_gate_refuses_bad_initial_fid_wrong_counts_and_partial_evaluations(self):
        config = json.loads(CONFIG_PATH.read_text())
        # Artificial fixture values, not experimental FID measurements.
        fixture = dict(fid=2.85, generated_samples=50000, real_samples=50000,
                       nfe=1, world_size=4, eval_weights="net_ema", ema_decay=0.99995,
                       init_weights="net_ema1", eval_seed=0, eval_batch_size_per_gpu=128,
                       step=0, partial=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            path.write_text(json.dumps(fixture))
            self.assertEqual(accepted_metrics(path, config, 0)["fid"], fixture["fid"])
            for key, value in [("fid", 5.8), ("fid", float("nan")), ("generated_samples", 50176),
                               ("partial", True), ("init_weights", "net"), ("step", 4000)]:
                with self.subTest(key=key, value=value):
                    path.write_text(json.dumps(dict(fixture, **{key: value})))
                    with self.assertRaises(ValueError):
                        accepted_metrics(path, config, 0)


if __name__ == "__main__":
    unittest.main()
