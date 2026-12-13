"""Static detuning stress test for one 5x5 simulated resonator switch.

Checks the fixed output assignment chosen in the original search. Pass rates
are conditional on this design and the stated error distribution. Wilson
intervals quantify Monte Carlo sampling uncertainty at each level only.
"""

import math
import statistics

import numpy as np


def _responses(tunings, offsets):
    """Solve probe A for both states, with one shared offset vector per draw."""
    # Form the open square lattice using two independent chain operators.
    chain = np.eye(5, k=1) + np.eye(5, k=-1)
    coupling = np.kron(chain, np.eye(5)) + np.kron(np.eye(5), chain)
    damping = np.full(25, 0.035)
    damping[[0, 4, 20, 24]] += 0.5
    base = np.diag(damping) + 0.55j * coupling
    matrix = np.broadcast_to(base, (len(offsets), 2, 25, 25)).copy()
    sites = np.arange(25)
    matrix[:, :, sites, sites] += 1j * (tunings + offsets[:, None, :])
    drive = np.zeros((25, 1), dtype=complex)
    drive[0] = 1
    state = np.linalg.solve(matrix, drive)[..., 0]
    powers = np.abs(state) ** 2
    delivered = powers[..., 4] + powers[..., 24]
    total = (delivered + powers[..., 20] + np.abs(1 - state[..., 0]) ** 2
             + 2 * 0.035 * powers.sum(axis=-1))
    if not np.allclose(total, 1.0, atol=1e-10, rtol=0):
        raise ArithmeticError("Stress test failed power conservation")
    desired = np.stack((powers[:, 0, 4], powers[:, 1, 24]), axis=1)
    share = np.divide(desired, delivered, out=np.zeros_like(desired), where=delivered > 0)
    return delivered, share


def _wilson(passes, n):
    z = statistics.NormalDist().inv_cdf(0.975)
    p = passes / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / scale
    return [0.0 if passes == 0 else center - half,
            1.0 if passes == n else center + half]


def _check_inputs(cycle, samples):
    if type(samples) is not int or samples < 1 or type(cycle) is not int or cycle < 0:
        raise ValueError("Use a nonnegative integer cycle and a positive sample count")


def _nominal(row):
    words = [row["Y1_state"], row["Y2_state"]]
    if any(not isinstance(w, str) or len(w) != 25 or set(w) - {"0", "1"} for w in words):
        raise ValueError("Expected two 25-bit settings")
    flips = [i for i, (a, b) in enumerate(zip(*words), 1) if a != b]
    if flips != [row["flip_from_left"]]:
        raise ValueError("Expected a single change at the reported position")
    tunings = np.array([[0.55 if b == "1" else -0.55 for b in w] for w in words])
    power, share = _responses(tunings, np.zeros((1, 25)))
    transmitted, routed = float(power.min()), float(share.min())
    if (not np.allclose([*power[0], routed],
                        [row["Y1_state_throughput"], row["Y2_state_throughput"],
                         row["best_routing"]], rtol=0, atol=1e-10)
            or transmitted < 0.25 - 1e-10):
        raise ArithmeticError("Could not reproduce the nominal switch")

    return tunings, {
        "nominal_verified": True,
        "nominal_pass": transmitted >= 0.25 and routed >= 0.90,
        "min_routing": routed, "min_transmission": transmitted,
    }


def _passes(tunings, offsets):
    power, share = _responses(tunings, offsets)
    return ((power >= 0.25) & (share >= 0.90)).all(axis=1)


def assess(row, cycle: int, samples: int = 512) -> dict:
    """Reproduce a Search.summary result and stress-test it with fixed errors."""
    _check_inputs(cycle, samples)
    tunings, nominal = _nominal(row)
    seed = (0x544F4C << 24) + cycle
    rng = np.random.default_rng(seed)
    counts = {1: 0, 3: 0, 5: 0}
    for start in range(0, samples, 256):
        # Reuse normalized draws across error levels so comparisons are paired.
        draws = rng.uniform(-1, 1, (min(256, samples - start), 25))
        for percent in counts:
            hits = _passes(tunings, draws * (0.55 * percent / 100))
            counts[percent] += int(hits.sum())
    return {
        "simulation": True, **nominal,
        "samples": samples, "seed": seed,
        "error_model": ("Independent uniform static offsets per site within ±p% of 0.55, "
                        "shared between states and rescaled across levels. "
                        "Pointwise 95% Wilson intervals cover Monte Carlo uncertainty."),
        "levels": [
            {"percent": p, "passes": hits, "pass_rate": hits / samples,
             "ci95": _wilson(hits, samples)} for p, hits in counts.items()
        ],
    }


def _mcnemar(a, b):
    """Two-sided exact binomial test conditional on the discordant count."""
    n = a + b
    term = total = 1
    for i in range(1, min(a, b) + 1):
        term = term * (n - i + 1) // i
        total += term
    return min(1.0, (2 * total) / (1 << n))


def compare_robustness(candidate, reference, cycle, samples=4096, percent=10) -> dict:
    """Compare two preselected designs on one fresh, paired set of static errors.

    This tests equal pass probability under the specified noise model. Use only
    one prespecified comparison per cycle and account for repeated tests before
    interpreting p. No material or physical-device measurements are involved.
    """
    _check_inputs(cycle, samples)
    if type(percent) not in (int, float) or not math.isfinite(percent) or percent <= 0:
        raise ValueError("Expected a positive finite error percentage")
    a, a_nominal = _nominal(candidate)
    b, b_nominal = _nominal(reference)
    # Independent of the exploratory draws in assess(), reproducible on retry.
    seed = (0x524F42 << 24) + cycle
    rng = np.random.default_rng(seed)
    a_only = b_only = both = 0
    for start in range(0, samples, 256):
        draws = rng.uniform(-1, 1, (min(256, samples - start), 25))
        offsets = draws * (0.55 * percent / 100)
        ca = _passes(a, offsets)
        rb = _passes(b, offsets)
        a_only += int((ca & ~rb).sum())
        b_only += int((rb & ~ca).sum())
        both += int((ca & rb).sum())
    p = _mcnemar(a_only, b_only)
    return {
        "simulation": True, "nominal_verified": True,
        "nominal_pass": a_nominal["nominal_pass"] and b_nominal["nominal_pass"],
        "candidate_nominal": a_nominal, "reference_nominal": b_nominal,
        "samples": samples, "seed": seed, "percent": percent,
        "error_model": ("Independent uniform static offsets per site within ±p% of "
                        "0.55, shared between both states and both designs."),
        "candidate_rate": (a_only + both) / samples,
        "reference_rate": (b_only + both) / samples,
        "candidate_only": a_only, "reference_only": b_only, "both": both,
        "neither": samples - both - a_only - b_only,
        # Return a conservative upper bound if the positive tail rounds to 0.
        "p": p if p else math.nextafter(0.0, 1.0), "p_underflow": p == 0.0,
    }
