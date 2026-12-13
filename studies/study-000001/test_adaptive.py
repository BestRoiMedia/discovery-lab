import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import adaptive as a
import numpy as np


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cycle = 83_021

    def read_log(self, folder):
        db = sqlite3.connect(self.root / folder / "history.sqlite3")
        try:
            return list(db.execute("SELECT * FROM log ORDER BY method, seed, idx"))
        finally:
            db.close()

    def test_interrupted_and_fresh_runs_agree(self):
        # Interrupt inside an adaptive trial, past the random warm-up.
        measure = a.d.measure
        def interrupted(*args):
            if mock.call_count == 2 * a.BUDGET // a.STRIDE + 10:
                raise InterruptedError("interrupted")
            return measure(*args)
        def run(folder):
            return a.run_cycle(self.root / folder, self.cycle, None, lambda: None, 1, 1)
        with patch.object(a.d, "measure", side_effect=interrupted) as mock:
            with self.assertRaises(InterruptedError):
                run("paused")
        partial = self.read_log("paused")
        self.assertEqual(sum(r[1] == "adaptive" for r in partial), 9 * a.STRIDE)
        resumed = run("paused")
        fresh = run("fresh")
        self.assertEqual(resumed, fresh)
        self.assertTrue(resumed["verified"])
        self.assertEqual(resumed["verification_evaluations"], 2)
        self.assertEqual(resumed["training_evaluations"], a.BUDGET)
        self.assertEqual(resumed["test_evaluations_per_method"], a.BUDGET)
        rows = self.read_log("paused")
        self.assertEqual(rows, self.read_log("fresh"))
        self.assertEqual(len(rows), 3 * a.BUDGET)
        for method in ("train", "keep", "adaptive"):
            words = [r[3] for r in rows if r[1] == method]
            self.assertEqual(len(set(words)), a.BUDGET)
            self.assertTrue(all((x ^ y).bit_count() == 1 for x, y in zip(words[::2], words[1::2])))
        keep, adaptive = ([r[3] for r in rows if r[1] == m] for m in ("keep", "adaptive"))
        n = 2 * a.d.CONF["warmup_pairs"]
        self.assertEqual(keep[:n], adaptive[:n])
        self.assertNotEqual(keep[n:], adaptive[n:])
        with (self.root / "paused" / "trials.csv").open(newline="") as f:
            self.assertEqual([r["method"] for r in csv.DictReader(f)], ["train", "keep", "adaptive"])
        with self.assertRaises(ValueError):
            a.run_cycle(self.root / "paused", self.cycle, None, lambda: None, 1, 2)
        with self.assertRaises(ArithmeticError):
            a._verify(dict(resumed["best"], best_routing=-1.))

    def test_frozen_confirmation_and_persistence(self):
        check = lambda: None
        first = a.run_cycle(self.root / "first", self.cycle, None, check, 1, 1)
        longer = a.run_cycle(self.root / "longer", self.cycle, None, check, 1, 2)
        self.assertEqual(first["model"], longer["model"])
        self.assertEqual(first["model"]["training_pairs"], a.BUDGET // 2)
        frozen = json.loads(json.dumps(first["model"], allow_nan=False))
        with patch.object(a, "_fit", side_effect=AssertionError("unexpected training")):
            confirm = a.confirm(self.root / "confirm", self.cycle, frozen, check, 1)
        self.assertEqual(frozen, first["model"])
        self.assertEqual(confirm["training_evaluations"], 0)
        self.assertNotIn("model", confirm)
        self.assertEqual({r[1] for r in self.read_log("confirm")}, {"keep", "adaptive"})
        next_run = a.run_cycle(self.root / "second", self.cycle + 1, frozen, check, 1, 1)
        self.assertTrue(first["train_seed_start"] < first["test_seed_start"] <
                        confirm["test_seed_start"] < next_run["train_seed_start"])
        self.assertEqual(next_run["model"]["cycles"], 2)
        self.assertEqual(next_run["model"]["training_pairs"], a.BUDGET)
        self.assertNotEqual(next_run["model"]["coefficients"], frozen["coefficients"])
        self.assertEqual(frozen, first["model"])
        with self.assertRaises(ValueError):
            a.run_cycle(self.root / "repeat", self.cycle, frozen, check, 1, 1)
        with self.assertRaises(ValueError):
            a.confirm(self.root / "wrong", self.cycle + 1, frozen, check, 1)

    def test_invariant_features_and_paired_test(self):
        words = [1182, 944, 0x1FFFFFF]
        x = a._features(words)
        np.testing.assert_array_equal(x, a._features([i ^ ((1 << a.WIDTH) - 1) for i in words]))
        for bit in range(a.WIDTH):
            other = a._features([i ^ (1 << bit) for i in words])
            np.testing.assert_array_equal(x * a.MASK[bit], other * a.MASK[bit])
        def rows(n):
            return [dict(seed=i, qualified_pairs=int(i < n)) for i in range(10)]
        self.assertEqual(a._paired(rows(2), rows(8)),
                         dict(both=2, neither=2, keep_only=0, adaptive_only=6, p=0.03125))
        self.assertEqual(a._paired(rows(0), rows(0))["p"], 1.)


if __name__ == "__main__":
    unittest.main(verbosity=2)
