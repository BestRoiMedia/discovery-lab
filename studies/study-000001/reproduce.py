"""Replay one Discovery Lab physics evidence packet offline.

Run python reproduce.py alongside the published modules and evidence/ directory.
The replay retrains this cycle, repeats all matched tests and the applicable
decision rules, and verifies the measured values, individual trials and model.
It needs about 1 GiB of temporary space if confirmation is required.

For cycles after the first, the previous model and prior decision history are
inputs. A single packet cannot prove earlier studies or historical maxima.
This replays a simulation with the supplied solver, not physical hardware.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import adaptive
import gates
import tolerance


EVIDENCE = Path(__file__).resolve().parent / "evidence"
ATOL = 1e-9
MEASUREMENTS = {"best_routing", "Y1_state_throughput", "Y2_state_throughput"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items), "Duplicate JSON key in evidence")
    return obj


def _number(text):
    value = float(text)
    _require(math.isfinite(value), "Nonfinite measurement in evidence")
    return value


def _decode(data):
    return json.loads(data, object_pairs_hook=_unique, parse_float=_number, parse_constant=_number)


def _compare(saved, fresh, key):
    """Exact structures, counts, bits and statistical cutoffs. Allow solver roundoff."""
    _require(type(saved) is type(fresh), f"Type mismatch at {key}")
    if isinstance(fresh, dict):
        _require(saved.keys() == fresh.keys(), f"Fields differ at {key}")
        for name, value in fresh.items():
            _compare(saved[name], value, f"{key}.{name}")
    elif isinstance(fresh, list):
        _require(len(saved) == len(fresh), f"Length differs at {key}")
        for i, (stored, value) in enumerate(zip(saved, fresh)):
            _compare(stored, value, f"{key}[{i}]")
    elif isinstance(fresh, float) and not key.endswith((".p", ".alpha")):
        _require(math.isclose(saved, fresh, rel_tol=0., abs_tol=ATOL), f"Measurement differs at {key}")
    else:
        _require(saved == fresh, f"Value differs at {key}")


def _trial_table(saved, fresh):
    """Check every row, retaining leading zeroes in the binary settings."""
    with saved.open(newline="", encoding="utf-8") as left, fresh.open(newline="", encoding="utf-8") as right:
        old, new = csv.reader(left, strict=True), csv.reader(right, strict=True)
        header = next(new)
        _require(next(old, None) == header, f"Header differs in {saved.name}")
        for line, (a, b) in enumerate(itertools.zip_longest(old, new), 2):
            _require(a is not None and b is not None and len(a) == len(b) == len(header),
                     f"Missing or malformed row in {saved.name} at line {line}")
            for field, x, y in zip(header, a, b):
                if field in MEASUREMENTS and y:
                    x, y = _number(x), _number(y)
                _compare(x, y, f"{saved.name}[{line}].{field}")


def _prior(folder, cycle, decision, version):
    """Recover only the inputs to the gates, never a claimed test outcome."""
    history = folder / "previous-decision.json"
    if cycle == 1:
        _require(not history.exists(), "Cycle one cannot have a previous decision")
        return None
    if history.is_file():
        prior = _decode(history.read_bytes())
    else:
        # The worker records the incoming benchmark and maximum separately.
        # Successful new policies are appended after confirmation.
        versions = list(decision["accepted_versions"])
        if "search" in decision["types"]:
            _require(versions and versions[-1] == version, "Missing accepted policy version")
            versions.pop()
        prior = dict(record=decision["benchmark"], high=decision["high_before"],
                     accepted_versions=versions)
    reference, high, versions = prior["record"], prior["high"], prior["accepted_versions"]
    _require(type(versions) is list and len(set(versions)) == len(versions),
             "Invalid history of accepted versions")
    _require(gates.REFERENCE["best_routing"] <= reference["best_routing"] <= high <= 1.,
             "Invalid historical routing benchmark")
    if reference != gates.REFERENCE:
        _require(adaptive._verify(reference), "Unverified prior benchmark")
    return prior


def reproduce(folder=EVIDENCE):
    folder = Path(folder)
    packet = _decode((folder / "result.json").read_bytes())
    cycle, decision = packet["cycle"], packet["decision"]
    _require(type(cycle) is int and 1 <= cycle < 10**12, "Invalid cycle")
    _require(decision["types"] in (["search"], ["design"], ["search", "design"]),
             "The packet does not claim a qualifying result")
    _require(decision["policy"] == gates.POLICY, "Wrong policy")
    _require(packet["train_seeds"] == gates.MIN_TRAIN and packet["test_seeds"] == gates.SCREEN,
             "Wrong train or screening budget")
    model_bytes = (folder / "model.json").read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    _require(digest == packet["model_sha256"], "Frozen model SHA-256 mismatch")
    model = _decode(model_bytes)
    _require(model["version"] == adaptive.VERSION and model["cycles"] == model["last_cycle"] == cycle,
             "Frozen model version or cycle mismatch")
    prior_file = folder / "previous-model.json"
    _require(prior_file.is_file() == (cycle > 1), "Unexpected or missing previous model")
    previous = _decode(prior_file.read_bytes()) if cycle > 1 else None
    if cycle > 1:
        _require(previous["cycles"] == previous["last_cycle"] == cycle - 1,
                 "Previous model is from the wrong cycle")
    prior = _prior(folder, cycle, decision, model["version"])
    confirmed_csv = folder / "confirmation.csv"
    _require(confirmed_csv.is_file() == (decision["confirmation"] is not None),
             "Unexpected or missing confirmation table")

    def check():
        pass

    with tempfile.TemporaryDirectory(prefix="discovery-replay-") as path:
        root = Path(path)
        print("Retraining and replaying all screening trials…", file=sys.stderr, flush=True)
        fresh = adaptive.run_cycle(root, cycle, previous, check, gates.MIN_TRAIN, gates.SCREEN)
        trained = fresh.pop("model")
        _compare(model, trained, "model")
        _compare(packet["model"], {k: trained[k] for k in ("cycles", "training_pairs")}, "summary.model")
        _compare({k: packet[k] for k in fresh}, fresh, "screen")
        _require(fresh["verified"], "Strongest held-out pair did not reproduce")
        _trial_table(folder / "trials.csv", root / "trials.csv")
        _compare(packet["tolerance"], tolerance.assess(fresh["best"], cycle), "tolerance")

        print("Reapplying the statistical gates and any required confirmation…",
              file=sys.stderr, flush=True)
        # Use the exact supplied model for new confirmation seeds. The gates
        # recompute the two-sided paired tests, effect sizes and cycle cutoff.
        ruling = gates.evaluate(fresh, model, prior, root, check)
        _compare(decision, ruling, "decision")
        _require(ruling["types"], "No finding qualifies for release")
        if ruling["confirmation"] is not None:
            _trial_table(confirmed_csv, root / "confirmation" / "trials.csv")
    return dict(verified=True, cycle=cycle, policy=gates.POLICY, types=ruling["types"],
                model_sha256=digest, screening_seeds=gates.SCREEN,
                confirmation_seeds=gates.CONFIRM if ruling["confirmation"] is not None else 0,
                prior_history_supplied=cycle > 1, simulation_only=True)


if __name__ == "__main__":
    try:
        print(json.dumps(reproduce(), allow_nan=False, sort_keys=True))
    except Exception as exc:
        sys.exit(f"Reproduction failed. {type(exc).__name__} {exc}")
