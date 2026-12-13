"""Steady-state resonator experiments for Discovery Lab.

Read each word from the most significant bit across consecutive grid rows.
Each site selects one of two detunings (-0.55 or +0.55 in normalized units).
The four corner ports are A (top left), B (bottom left), Y1 (top right),
and Y2 (bottom right). Unit power is supplied at A and B in separate probes.
The model omits switching dynamics, noise, fabrication and readout circuitry.
Importing this module does no searches and creates no experiment database.
"""

import numpy as np


class Grid:
    """A passive, linear square array of coupled oscillators with four ports."""

    def __init__(self, side: int):
        if isinstance(side, bool) or not isinstance(side, (int, np.integer)) or side not in (4, 5):
            raise ValueError("side must be 4 or 5")
        self.side = int(side)
        self.bits = self.side ** 2
        self._loss = 0.035
        self._ports = [0, self.bits - self.side, self.side - 1, self.bits - 1]
        self._shifts = np.arange(self.bits - 1, -1, -1, dtype=np.int64)
        # M = loss I + P P^T / 2 + i (K + diag(detuning)).
        # P couples sites to ports. K only connects horizontal and vertical neighbors.
        ports = np.eye(self.bits, dtype=np.float64)[:, self._ports]
        self._drive = ports[:, :2].astype(np.complex128)
        self._base = np.asarray(0.5 * (ports @ ports.T), dtype=np.complex128)
        self._diag = np.arange(self.bits)
        self._base[self._diag, self._diag] += self._loss
        for site in range(self.bits):
            if site % self.side < self.side - 1:
                self._base[site, site + 1] = self._base[site + 1, site] = 0.55j
            if site + self.side < self.bits:
                self._base[site, site + self.side] = self._base[site + self.side, site] = 0.55j

    def solve(self, words: list[int]) -> np.ndarray:
        """Return complex128 amplitudes with axes [word, output Y1/Y2, input A/B].

        Supply a nonempty sequence of unsigned, in-range integer patterns. For
        each input separately, abs(amplitude)**2 gives the fraction of input
        power at that output. Every batch checks reflected, transmitted and
        dissipated power against the unit drive to within 1e-10.
        """
        codes = np.asarray(words)
        if (codes.ndim != 1 or codes.size == 0 or codes.dtype.kind not in "iu"
                or np.any(codes < 0) or np.any(codes >= 1 << self.bits)):
            raise ValueError(f"Provide one or more integers in [0, {(1 << self.bits) - 1}].")
        codes = codes.astype(np.int64, copy=False)
        result = np.empty((len(codes), 2, 2), dtype=np.complex128)
        for start in range(0, len(codes), 1024):
            chunk = codes[start:start + 1024]
            n = len(chunk)
            bits = (chunk[:, None] >> self._shifts) & 1
            matrix = np.broadcast_to(self._base, (n, self.bits, self.bits)).copy()
            matrix[:, self._diag, self._diag] += 0.55j * (2 * bits - 1)
            drive = np.broadcast_to(self._drive, (n, self.bits, 2))
            state = np.linalg.solve(matrix, drive)
            scattered = np.eye(4, 2) - state[:, self._ports, :]
            emitted = (np.abs(scattered) ** 2).sum(axis=1)
            dissipated = 2 * self._loss * (np.abs(state) ** 2).sum(axis=1)
            error = np.max(np.abs(emitted + dissipated - 1.0))
            if not np.isfinite(error) or error > 1e-10:
                raise ArithmeticError(f"Power balance failed in batch at {start} (error {error}).")
            result[start:start + n] = scattered[:, 2:, :]
        return result


def verify_reference() -> dict:
    """Independently verify the full 4x4 pilot and return JSON-compatible scalars.

    For a one-bit switch, both patterns must deliver at least 25% of input A.
    Its score is the smaller desired output share in the two states. Accept
    equally strong switches arising from symmetry. This offline regression
    test writes no files and provides no candidate data to the search.
    """
    codes = np.arange(1 << 16, dtype=np.int64)
    power = np.abs(Grid(4).solve(codes)) ** 2
    delivered = power.sum(axis=1)
    if not np.all(delivered > 1e-12):
        raise ArithmeticError("A reference probe had negligible transmission.")
    shares = power[:, 0, :] / delivered
    x, y = np.minimum(9, (10 * shares).astype(int)).T
    bins = len(np.unique(10 * y + x))
    if bins != 100:
        raise ArithmeticError(f"Expected 100 occupied bins, observed {bins}.")

    a, b = 0x0C9D, 0x049D
    transmission = delivered[[a, b], 0]
    purity = np.array([shares[a, 0], 1.0 - shares[b, 0]])
    expected = [0.29065784364739167, 0.2655749953389338,
                0.9755989232577147, 0.9692958127238935]
    if not np.allclose(np.r_[transmission, purity], expected, atol=1e-8, rtol=0):
        raise ArithmeticError("The reference switch transmission or output share changed.")

    count = 0
    best = 0.0
    eligible = delivered[:, 0] >= 0.25
    for bit in range(16):
        # Start each undirected edge at the endpoint with this bit cleared.
        mask = 1 << bit
        left = codes[(codes & mask) == 0]
        right = left | mask
        count += len(left)
        valid = eligible[left] & eligible[right]
        u = shares[left[valid], 0]
        v = shares[right[valid], 0]
        # Test both possible assignments of the endpoints to Y1 and Y2.
        scores = np.maximum(np.minimum(u, 1.0 - v), np.minimum(v, 1.0 - u))
        best = max(best, float(scores.max(initial=0.0)))
    if count != 524_288 or abs(best - expected[-1]) > 1e-8:
        raise ArithmeticError(f"Reference edge scan failed ({count} edges, best {best}).")
    return {
        "verified": True,
        "patterns": len(codes),
        "bins": bins,
        "pairs": count,
        "best_switch_score": best,
        "reference_words_hex": ["0C9D", "049D"],
        "transmission": transmission.tolist(),
        "purity": purity.tolist(),
    }
