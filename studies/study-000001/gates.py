"""Prospective rules for sharing 5x5 simulation findings. This module has no network access."""
import adaptive
import tolerance

POLICY = "resonator-01"
CONFIRM = 480
MIN_TRAIN = 24
SCREEN = 120
ROBUST_OFFSET = 100_000_000

# The strongest of the three historical 120-trial controls in the starter.
REFERENCE = dict(method="keep", seed=2095, best_routing=0.9701722018887675,
                 Y1_state="0001100011110110110010000", Y2_state="0001100011100110110010000",
                 Y1_state_throughput=0.27603339966626117, Y2_state_throughput=0.26900052019785897,
                 flip_from_left=12)


def cutoff(cycle):
    # Split 0.05 between the two families. Sum 1/(n(n+1)) over all n >= 1 equals one.
    return 0.025 / (cycle * (cycle + 1))


def improved(result, n, alpha):
    a, b = (result[key]["successful_runs"] for key in ("adaptive", "keep"))
    paired = result["paired"]
    return bool(result["verified"] and result["test_seeds"] == n and
                result["test_evaluations_per_method"] == n * 4096 and
                sum(paired[k] for k in ("both", "neither", "adaptive_only", "keep_only")) == n and
                a == paired["both"] + paired["adaptive_only"] and b == paired["both"] + paired["keep_only"] and
                (a - b) * 20 >= n and 0 <= paired["p"] <= alpha)


def robust(result, alpha):
    return bool(result["nominal_verified"] and result["nominal_pass"] and
                result["samples"] == 4096 and result["percent"] == 10 and
                (result["candidate_only"] - result["reference_only"]) * 20 >= 4096 and
                0 < result["p"] <= alpha)


def is_record(best, reference, high):
    return (best["best_routing"] > high + 1e-12 and
            best["best_routing"] >= reference["best_routing"] + .005)


def evaluate(result, model, prior, folder, check):
    prior = prior or {}
    cycle = result["cycle"]
    alpha = cutoff(cycle)
    reference = prior.get("record", REFERENCE)
    high = prior.get("high", REFERENCE["best_routing"])
    best = result["best"]
    accepted = list(prior.get("accepted_versions", []))
    types = []
    decision = dict(policy=POLICY, types=types, alpha=alpha, accepted_versions=accepted,
                    record=reference, high=high, high_before=high, benchmark=reference,
                    confirmation=None, robustness=None)
    if (not result["verified"] or not best or best["best_routing"] is None or
            result["train_seeds"] != MIN_TRAIN or result["test_seeds"] != SCREEN):
        return decision
    if model["version"] not in accepted and improved(result, SCREEN, .05):
        check()
        replication = adaptive.confirm(folder / "confirmation", cycle, model, check, CONFIRM)
        decision["confirmation"] = replication
        if improved(replication, CONFIRM, alpha):
            types.append("search")
            accepted.append(model["version"])
    check()
    if is_record(best, reference, high):
        comparison = tolerance.compare_robustness(best, reference, cycle + ROBUST_OFFSET)
        decision["robustness"] = comparison
        if robust(comparison, alpha):
            types.append("design")
            decision["record"] = best
    decision["high"] = max(high, best["best_routing"])
    return decision
