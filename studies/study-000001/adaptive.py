"""Persistent, simulation-only training and paired evaluation for Discovery Lab.

Each cycle reserves disjoint blocks of training, screening and confirmation seeds.
Training uses the original keep policy and all its deliberately measured pairs.
We predict flip utility from the surrounding grid, fit only on training data,
then freeze the coefficients for every test. The control is the original
keep policy, with the same initial 128 random pairs and simulation budget.
Training and verification costs are reported separately. Seeds are held out,
but physical patterns can recur across searches of the same finite grid.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import sqlite3
import statistics
from typing import Callable

import discover as d  # Configures linear algebra thread limits before NumPy.
import numpy as np


VERSION = "grid-flip-ridge-v1"
BLOCK = 10_000
SIDE = d.CONF["side"]
WIDTH = d.SIZE
BUDGET = d.CONF["words_per_method_per_seed"]
STRIDE = 2 * d.BATCH
# Each edge is a pair of adjacent bit indices, counted from the right.
EDGES = [(i, j) for i in range(WIDTH) for j in (i + 1, i + SIDE)
         if j < WIDTH and (j == i + SIDE or j % SIDE != 0)]
FEATURES = 1 + len(EDGES)
MASK = np.array([[1] + [int(flip not in e) for e in EDGES]
                 for flip in range(WIDTH)], dtype=np.int64)
LEFT, RIGHT = np.asarray(EDGES).T
RIDGE = 128.0


def _features(words):
    """Intercept and +/-1 agreement across each link, invariant to global inversion."""
    code = np.asarray(words, dtype=np.int64)[:, None]
    x = np.ones((len(code), FEATURES), dtype=np.int64)
    x[:, 1:] -= 2 * (((code >> LEFT) ^ (code >> RIGHT)) & 1)
    return x


def _fit(db, cycle, previous, start, seeds):
    """Accumulate exact sample counts and sufficient statistics for 25 ridge models."""
    gram = np.zeros((WIDTH, FEATURES, FEATURES), dtype=np.int64)
    rhs = np.zeros((WIDTH, FEATURES))
    cycles = pairs = 0
    if previous is not None:
        gram[:] = previous["gram"]
        rhs[:] = previous["rhs"]
        cycles, pairs = previous["cycles"], previous["training_pairs"]
        if int(gram[:, 0, 0].sum()) != pairs or not np.isfinite(rhs).all():
            raise ValueError("Inconsistent previous training statistics")

    # This transfer objective gives information even when no pair meets both thresholds.
    trained = 0
    for seed in range(start, start + seeds):
        rows = db.execute("""SELECT word,transmission_a,share_a1 FROM log
                             WHERE method='train' AND seed=? ORDER BY idx""", (seed,)).fetchall()
        if len(rows) != BUDGET:
            raise RuntimeError("Incomplete training trial")
        words = [r[0] for r in rows]
        delta = [u ^ v for u, v in zip(words[::2], words[1::2])]
        if any(n.bit_count() != 1 for n in delta):
            raise RuntimeError("Invalid one-bit training pair")
        flips = np.array([n.bit_length() - 1 for n in delta])
        # Ignore links touching the switched bit for invariance to edge direction.
        x = _features(words[::2]) * MASK[flips]
        target = np.array([abs(u[2] - v[2]) * min(1., min(u[1], v[1]) / d.FLOOR)
                           for u, v in zip(rows[::2], rows[1::2])])
        for bit in range(WIDTH):
            use = flips == bit
            a = x[use]
            gram[bit] += a.T @ a
            rhs[bit] += a.T @ target[use]
        trained += len(flips)
    penalty = np.eye(FEATURES) * RIDGE
    penalty[0, 0] = 1.0
    weights = np.linalg.solve(gram + penalty, rhs[..., None])[..., 0] * MASK
    if not np.isfinite(weights).all():
        raise ArithmeticError("Nonfinite fitted policy")
    return dict(version=VERSION, cycles=cycles + 1, last_cycle=cycle,
                training_pairs=pairs + trained, gram=gram.tolist(), rhs=rhs.tolist(),
                coefficients=weights.tolist())


class AdaptiveSearch(d.Search):
    """Use keep's anchors and substitute a predicted flip after the matched start."""

    def __init__(self, seed, weights):
        super().__init__(seed, "adaptive")
        self.weights = weights
        self.explore = random.Random(seed ^ 0x41D4E)

    def propose(self):
        # The original generator supplies fresh pairs and a safe fallback per anchor.
        batch = super().propose()
        if len(self.seen) < 2 * d.CONF["warmup_pairs"]:
            return batch
        blocked = set(batch)
        scores = _features(batch[::2]) @ self.weights.T
        for i, order in enumerate(np.argsort(-scores, axis=1, kind="stable")):
            if self.explore.random() < d.CONF["random_learned_flip_rate"]:
                continue
            anchor, fallback = batch[2 * i:2 * i + 2]
            for bit in order:
                word = anchor ^ (1 << int(bit))
                if word == fallback:
                    break
                if word not in self.seen and word not in blocked:
                    batch[2 * i + 1] = word
                    blocked.add(word)
                    break
        return batch


def _adaptive_trial(db, grid, seed, weights):
    """Replay committed batches using the same RNG and record new batches atomically."""
    search = AdaptiveSearch(seed, weights)
    prior = db.execute("""SELECT word,transmission_a,transmission_b,share_a1,share_b1
                         FROM log WHERE seed=? AND method='adaptive' ORDER BY idx""",
                       (seed,)).fetchall()
    if len(prior) > BUDGET or len(prior) % STRIDE:
        raise RuntimeError("Invalid adaptive checkpoint length")
    for offset in range(0, BUDGET, STRIDE):
        words = search.propose()
        if offset < len(prior):
            rows = prior[offset:offset + STRIDE]
            if words != [row[0] for row in rows]:
                raise RuntimeError("Adaptive checkpoint replay differed")
            obs = [d.Observation(*row) for row in rows]
        else:
            measured = list(d.measure(grid, words))
            obs = [o for o, _ in measured]
            with db:
                db.executemany("INSERT INTO log VALUES(?,?,?,?,?,?,?,?,?)",
                               [(seed, "adaptive", offset + i + 1, o.word, o.a, o.b,
                                 o.x, o.y, z) for i, (o, z) in enumerate(measured)])
        for i in range(0, STRIDE, 2):
            search.pair(obs[i], obs[i + 1])
    return search.summary()


def _summary(rows):
    return dict(runs=len(rows), successful_runs=sum(r["qualified_pairs"] > 0 for r in rows),
                total_qualifying_pairs=sum(r["qualified_pairs"] for r in rows),
                median_qualifying_pairs=statistics.median(r["qualified_pairs"] for r in rows),
                median_best_routing=statistics.median(r["best_routing"] or 0. for r in rows),
                best_example=max(rows, key=lambda r: r["best_routing"] or 0.))


def _paired(keep, adaptive):
    """Two-sided exact McNemar test on paired trial successes."""
    k, a = ({r["seed"] for r in rows if r["qualified_pairs"]} for rows in (keep, adaptive))
    b, c = len(k - a), len(a - k)
    n = b + c
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (1 << n))
    return dict(both=len(k & a), neither=len(keep) - len(k | a),
                keep_only=b, adaptive_only=c, p=p)


def _verify(best):
    """Fresh solve of the strongest held-out pair. This is a repeat of the same physics."""
    if best["best_routing"] is None:
        return False
    words = [int(best[key], 2) for key in ("Y1_state", "Y2_state")]
    u, v = [o for o, _ in d.measure(d.Grid(SIDE), words)]
    score = min(u.x, 1. - v.x)
    if ((u.word ^ v.word).bit_count() != 1 or min(u.a, v.a) < d.FLOOR
            or abs(score - best["best_routing"]) > 1e-9
            or abs(u.a - best["Y1_state_throughput"]) > 1e-9
            or abs(v.a - best["Y2_state_throughput"]) > 1e-9
            or (best["qualified_pairs"] > 0) != (score >= d.TARGET)):
        raise ArithmeticError("Top held-out result did not reproduce")
    return True


def _run(folder, cycle, supplied, check, train_seeds, test_seeds, confirmation):
    if type(cycle) is not int or not 0 <= cycle < 10**12:
        raise ValueError("Invalid cycle number")
    if any(type(n) is not int or not 1 <= n <= BLOCK for n in
           ((test_seeds,) if confirmation else (train_seeds, test_seeds))):
        raise ValueError("Invalid seed count")
    if confirmation and supplied is None:
        raise ValueError("Confirmation requires a frozen model")
    expected = cycle if confirmation else cycle - 1
    if supplied is not None and (supplied["version"] != VERSION or supplied["last_cycle"] != expected):
        raise ValueError(f"A compatible model from cycle {expected} is required")
    train_start = 1_000_000 + 3 * BLOCK * cycle
    test_start = train_start + (2 if confirmation else 1) * BLOCK
    code = hashlib.sha256(b"".join((d.HERE / name).read_bytes() for name in
                                  ("adaptive.py", "discover.py", "physics.py", "protocol.json")))
    prior = json.dumps(supplied, sort_keys=True, allow_nan=False, separators=(",", ":"))
    spec = dict(protocol=d.CONF, mode="confirm" if confirmation else "adaptive", version=VERSION,
                cycle=cycle, train_seed_start=None if confirmation else train_start, test_seed_start=test_start,
                train_seeds=train_seeds, test_seeds=test_seeds, code=code.hexdigest(),
                supplied_model_sha256=hashlib.sha256(prior.encode()).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, sqlite=sqlite3.sqlite_version,
                os=platform.system(), cpu_arch=platform.machine())
    check()
    db = d.open_log(folder, spec)
    training, keep, adaptive = [], [], []
    try:
        grid = d.Grid(SIDE)
        for seed in range(train_start, train_start + train_seeds):
            check()
            # discover.Search uses keep proposals for methods other than random and learn.
            training.append(d.trial(db, grid, seed, "train", BUDGET)[0])
        check()
        model = supplied if confirmation else _fit(db, cycle, supplied, train_start, train_seeds)
        weights = np.asarray(model["coefficients"], dtype=np.float64)
        if weights.shape != MASK.shape or not np.isfinite(weights).all():
            raise ValueError("Invalid model coefficients")
        weights.setflags(write=False)
        for seed in range(test_start, test_start + test_seeds):
            check()
            keep.append(d.trial(db, grid, seed, "keep", BUDGET)[0])
            check()
            adaptive.append(_adaptive_trial(db, grid, seed, weights))
        check()
        best = max(keep + adaptive, key=lambda r: r["best_routing"] or 0.)
        verified = _verify(best)
        table = io.StringIO()
        writer = csv.DictWriter(table, fieldnames=list(best))
        writer.writeheader()
        writer.writerows(training + keep + adaptive)
        d.atomic(folder / "trials.csv", table.getvalue())
        result = dict(cycle=cycle, train_seeds=train_seeds, test_seeds=test_seeds,
                      train_seed_start=spec["train_seed_start"], test_seed_start=test_start,
                      training_evaluations=train_seeds * BUDGET, test_evaluations_per_method=test_seeds * BUDGET,
                      verification_evaluations=2 if verified else 0, keep=_summary(keep),
                      adaptive=_summary(adaptive), best=best, verified=verified, paired=_paired(keep, adaptive))
        if not confirmation:
            result["model"] = model
        return result
    finally:
        db.close()


def run_cycle(folder: Path, cycle: int, previous_model: dict | None, check: Callable[[], None],
              train_seeds: int = 4, test_seeds: int = 12) -> dict:
    """Resume or run one cycle. Persist the returned model only after the cycle succeeds."""
    return _run(folder, cycle, previous_model, check, train_seeds, test_seeds, False)


def confirm(folder: Path, cycle: int, model: dict, check: Callable[[], None], test_seeds: int = 480) -> dict:
    """Evaluate a frozen model on fresh confirmation seeds. Never train in this stage."""
    return _run(folder, cycle, model, check, 0, test_seeds, True)
