# Discovery Lab

Open experiments from Best ROI Media. This repository contains reproducible simulation studies, including the unsuccessful trials. Each study includes its own source, recorded settings, trial tables and replay command.

## Study 1 · Choosing which resonator to change

On 480 fresh paired trials, the learned search found a qualifying switch **114 times**. The baseline did so **28 times**. Both found the same strongest switch. The improvement concerns how often a search succeeded within a fixed evaluation budget.

[Read the experiment and reproduce it](studies/study-000001/README.md) · [Inspect every confirmation trial](studies/study-000001/evidence/confirmation.csv) · [See the decision rules](studies/study-000001/gates.py)

The result applies to a simulated 5 × 5 grid. A physical device would need separate tests of loss, fabrication limits, timing and readout.

The code and included evidence are available under the [MIT license](LICENSE). NumPy is an external dependency distributed under its own license.
