# Can a learned change improve the odds of finding a switch?

**13 December 2026 · Best ROI Media · Simulation study 1**

In a fixed 5 × 5 grid of coupled resonators, we changed how a search chooses a single site to flip. We held the physical model, archive rule, warm-up, success criteria and per-trial simulation budget constant. The frozen learner succeeded in **23.75%** of confirmation trials, compared with **5.83%** for the baseline, a gain of **17.92 percentage points**. The method used additional training data.

## Reproduce the study

Use standard CPython 3.12 with NumPy 2.3.5. From this directory on macOS or Linux, run

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m unittest discover -v
.venv/bin/python -B reproduce.py
```

Allow at least 1.5 GiB of free temporary space. Only dependency installation needs a network connection. The replay verifies the recorded model digest, trains the models again, repeats screening, rechecks the tolerance estimates, runs the frozen policy on all confirmation seeds and compares each row of both tables, including failures. It exits with a nonzero status on a discrepancy. Look for `"verified": true` and `"types": ["search"]`. Exact search trajectories may depend on Python, the numerical library, hardware and rounding. The study ran under CPython 3.12.14 on Apple silicon.

## What counts as a switch?

A setting is 25 bits, read left to right across successive rows. A bit selects detuning of −0.55 or +0.55 in normalized units. Nearest neighbors couple at 0.55. Each site has internal loss 0.035. Four corner ports couple to the grid. [The solver](physics.py) checks that emitted and dissipated power sum to the unit drive. It computes complex steady-state responses for each of two left-hand inputs separately.

Success uses the upper-left input. Two settings must differ at one site. In each setting at least 25% of the input power must reach the right-hand outputs. At least 90% of that delivered power must reach one output in the first setting and the opposite output in the second. Every observed one-bit neighbor can count, even if a search later discards one state. We count a trial as successful once, regardless of its number of qualifying pairs.

## What changed?

- **Baseline.** Group settings by the output fractions for the two probes. Keep the setting with the highest weaker-input transmission in each of 100 bins. Mutate retained settings, sometimes draw a random anchor, and choose a uniformly random bit for the adjacent setting.
- **Learner.** Use the same anchor procedure. After 128 shared random pairs, rank flips by estimated routing change, discounted when the weaker state transmits less than 25%. The model uses 25 ridge regressions, one per possible flip. Inputs describe agreement between adjacent bits. Links incident to the proposed flip are masked. The search retains a 20% random proposal branch and rejects repeated settings within a trial.
- **Training.** The baseline collected 49,152 pairs, or 98,304 simulated settings, across 24 separate seeds. Training used all deliberately tested pairs, including failed ones. We froze the model before screening. No confirmation data were used for fitting.

The two searches start with the same 256 settings for each seed. Their archives and later settings may diverge. Each evaluates 4,096 unique settings per seed. Distinct seeds can revisit a physical setting on this finite grid. A seed is the unit of comparison.

## Results

| Stage | Seeds inclusive | Learned | Baseline | Learned only | Baseline only | Both | Neither | Exact paired p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Screening | 1040000–1040119 | 21/120 | 9/120 | 19 | 7 | 2 | 92 | 0.02896 |
| Confirmation | 1050000–1050479 | 114/480 | 28/480 | 104 | 18 | 10 | 348 | 6.78 × 10⁻¹⁶ |

Some trials revisit the same pair. The 114 successful learned trials have 109 distinct best pairs, or 108 when complementary patterns are grouped. The two methods can also check different numbers of neighboring pairs among the same number of simulated settings. On average the learned search checked about 3,627 edges per confirmation trial and the baseline checked about 3,342.

Both searches found the same best confirmation pair on seed 1050100. The two states transmit 37.08% and 25.98% of input power. The weaker routing share is 96.53% of delivered power. The 97.02% historical reference remains higher. This release qualifies as a search improvement only.

The exact two-sided McNemar comparison conditions on the discordant pairs of trial outcomes. The initial check required an absolute gain of at least 5 percentage points and p ≤ 0.05. The same frozen model had to retain a gain of at least 5 points on 480 new seeds. The second cutoff was 0.0125 for this study. The [rules](gates.py) split a total budget of 0.05 between two families of tests and allocate 0.025 / (n × (n + 1)) to each family at study n. This is an internal decision rule. This study was not registered with an external registry.

Each method used 491,520 screening and 1,966,080 confirmation evaluations. Including training seeds 1030000–1030023, the two methods together used 5,013,504 settings before verification and stress tests. Equal search budgets exclude model fitting and extra training simulations. The experiment measures search success per trial. It does not establish a wall-clock speedup, a global optimum, or generalization to a different grid or real hardware.

## Inspect the evidence

- [Training and screening rows](evidence/trials.csv) and [confirmation rows](evidence/confirmation.csv) include a row for each method and seed. Import bit strings as text to keep leading zeros.
- [Model](evidence/model.json) contains regression statistics and coefficients. [Result](evidence/result.json) includes the digest, matched counts, both best pairs, and the gate decision. Its top-level best pair and tuning stress test refer to screening. The independent confirmation appears under `decision.confirmation`.
- [Physics parameters](protocol.json) include the original starter defaults. [Adaptive search](adaptive.py) and [decision rules](gates.py) set the actual arms, seed blocks and counts for this study, superseding the starter's pilot settings.

## Related work and scope

The archive follows the idea of retaining strong examples across behavior bins from [Mouret and Clune’s MAP-Elites](https://arxiv.org/abs/1504.04909). [Prior work on photonic power splitters](https://www.nature.com/articles/s41598-018-37952-2) used learned models and binary design variables. [Ceviche Challenges](https://github.com/google/ceviche-challenges) provides a different set of electromagnetic design benchmarks. Our small linear oscillator model is a separate numerical experiment. We make no claim of historical priority or demonstrated fabrication.
