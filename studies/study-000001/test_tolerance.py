import json
import math
import unittest

import numpy as np

from physics import Grid
from tolerance import assess, compare_robustness


# A qualifying example from the distributed random-pair replication (seed 2098).
EXAMPLE = dict(Y1_state="0011101011000110100110000",
               Y2_state="0011101011000110100010000", flip_from_left=20,
               Y1_state_throughput=0.2590713936022568,
               Y2_state_throughput=0.2604872429565425,
               best_routing=0.9205891197283675)

RECORD = dict(Y1_state="0001100011110110110010000",
              Y2_state="0001100011100110110010000", flip_from_left=12,
              Y1_state_throughput=0.27603339966626117,
              Y2_state_throughput=0.26900052019785897,
              best_routing=0.9701722018887675)


class ToleranceTests(unittest.TestCase):
    def test_shared_offsets_match_original_solver(self):
        r = assess(EXAMPLE, 9, 32)
        self.assertEqual(r, assess(EXAMPLE, 9, 32))
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))
        self.assertTrue(r["nominal_pass"] and r["nominal_verified"])
        self.assertEqual([level["percent"] for level in r["levels"]], [1, 3, 5])
        draws = np.random.default_rng(r["seed"]).uniform(-1, 1, (32, 25))
        words = [int(EXAMPLE[key], 2) for key in ("Y1_state", "Y2_state")]
        for level in r["levels"]:
            count = 0
            for draw in draws:
                grid = Grid(5)
                grid._base += np.diag(0.55j * level["percent"] * draw / 100)
                power = np.abs(grid.solve(words)[:, :, 0]) ** 2
                totals = power.sum(axis=1)
                if totals.min() >= 0.25 and (power.diagonal() / totals).min() >= 0.90:
                    count += 1
            self.assertEqual(count, level["passes"])
            self.assertEqual(count / 32, level["pass_rate"])
            lo, hi = level["ci95"]
            self.assertTrue(0 <= lo <= count / 32 <= hi <= 1)
            self.assertLess(lo, hi)

    def test_nominal_miss(self):
        row = dict(Y1_state="1110001100111110101100011",
                   Y2_state="1110001100111110111100011", flip_from_left=18,
                   Y1_state_throughput=0.30899133158742237,
                   Y2_state_throughput=0.3200543081565224,
                   best_routing=0.828406989551346)
        r = assess(row, 0, 257)
        self.assertTrue(r["nominal_verified"])
        self.assertFalse(r["nominal_pass"])
        self.assertEqual(r["levels"][0]["passes"], 0)
        self.assertEqual(r["levels"][0]["ci95"][0], 0)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            assess(EXAMPLE, 1, 0)
        with self.assertRaises(ValueError):
            assess(dict(EXAMPLE, flip_from_left=1), 1)
        with self.assertRaises(ValueError):
            assess(dict(EXAMPLE, Y1_state=None), 1)
        with self.assertRaises(ArithmeticError):
            assess(dict(EXAMPLE, best_routing=1.0), 1)
        with self.assertRaises(ArithmeticError):
            assess(dict(EXAMPLE, Y1_state_throughput=0.28), 1)

    def test_paired_comparison_against_original_solver(self):
        r = compare_robustness(EXAMPLE, RECORD, 1, 128)
        self.assertTrue(r["nominal_pass"] and r["nominal_verified"])
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))
        self.assertNotEqual(r["seed"], assess(EXAMPLE, 1, 1)["seed"])
        self.assertEqual(r, compare_robustness(EXAMPLE, RECORD, 1, 128))
        draws = np.random.default_rng(r["seed"]).uniform(-1, 1, (128, 25))
        words = [int(row[key], 2) for row in (EXAMPLE, RECORD)
                 for key in ("Y1_state", "Y2_state")]
        observed = [0] * 4
        for draw in draws:
            grid = Grid(5)
            grid._base += np.diag(0.055j * draw)
            power = np.abs(grid.solve(words)[:, :, 0]) ** 2
            totals = power.sum(axis=1)
            routed = power[np.arange(4), [0, 1, 0, 1]] / totals
            valid = (totals >= 0.25) & (routed >= 0.90)
            observed[int(valid[:2].all()) + 2 * int(valid[2:].all())] += 1
        self.assertEqual(observed, [r["neither"], r["candidate_only"],
                                    r["reference_only"], r["both"]])
        _, a, b, both = observed
        self.assertEqual(r["candidate_rate"], (a + both) / 128)
        self.assertEqual(r["reference_rate"], (b + both) / 128)
        tail = sum(math.comb(a + b, i) for i in range(min(a, b) + 1))
        self.assertEqual(r["p"], min(1.0, 2 * tail / 2**(a + b)))
        self.assertFalse(r["p_underflow"])

    def test_paired_defaults_and_nominal_checks(self):
        r = compare_robustness(RECORD, RECORD, 3)
        self.assertEqual((r["samples"], r["percent"]), (4096, 10))
        self.assertEqual(r["candidate_only"] + r["reference_only"], 0)
        self.assertEqual(r["both"] + r["neither"], 4096)
        self.assertEqual(r["p"], 1.0)
        self.assertNotEqual(r["seed"], compare_robustness(RECORD, RECORD, 4, 3)["seed"])
        for bad in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                compare_robustness(EXAMPLE, RECORD, 1, percent=bad)
        with self.assertRaises(ArithmeticError):
            compare_robustness(EXAMPLE, dict(RECORD, best_routing=0.99), 1)
        with self.assertRaises(ArithmeticError):
            compare_robustness(dict(EXAMPLE, best_routing=0.99), RECORD, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
