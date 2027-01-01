# D17: should a process unit's network form be scaled by default?

The network forms of `pinnrl.process` are in physical units: a temperature near 350 K next to a moisture ratio near 1. The contract tests found short unscaled runs whose loss rose. This experiment decided, by a rule written in `run.py` before its runs, which forms train with `normalize=True` by default.

## What it decides

The default of `build_trainer(normalize=...)` and `pinnrl-train` for each form, set by `unit.custom_pde()` through `CustomPDE(normalize=...)`.

## Why not the loss

With `normalize=True` each term of the loss is also divided by its field's scale. Each setting would be judged by the loss it trained on, so the measure is the error against the unit's own solver.

## Protocol

- **Units**: `CounterCurrentDryer`, `DryingDroplet`, `FallingFilmEvaporator`, `SprayDryer`, built without arguments; the transients over 60 s.
- **Optimizers**: `adam` 2,000 steps (rate 1e-3, named), `lbfgs` 200, `lm` 100, `filter` 300, by `trainer.train_steps(resample_every=5)`.
- **Network**: `feedforward` 3 × 32 without layer normalization, for every optimizer; points as packaged for the optimizer.
- **Seeds**: 1, 2 and 3.
- **error**: per field, the relative L2 error on the reference's grid (`ReferenceSolution.relative_l2`); a run's error is the geometric mean over its fields, at most 10. A run that raises, or whose output is not finite, counts as 10.
- **ratio**: the scaled run's error over the unscaled run's.

## The rule (from `run.py`, written before the runs)

For each unit: scaled by default when the geometric mean of the ratio over its 12 runs is at most 0.8 and the ratio is below 1 in at least 8 of them. Otherwise unscaled by default.

## Result

| Unit | Geometric mean of the ratio | Ratio below 1 | Verdict |
|---|---|---|---|
| Falling-film evaporator | 0.03 | 12 of 12 | **scaled by default** |
| Spray dryer | 0.04 | 12 of 12 | **scaled by default** |
| Drying droplet | 0.03 | 11 of 12 | **scaled by default** |
| Counter-current dryer | 0.53 | 6 of 12 | unscaled by default |

| Unit | Optimizer | Unscaled error (seeds 1, 2, 3) | Scaled error (seeds 1, 2, 3) |
|---|---|---|---|
| Evaporator | adam | 1.9e-02, 2.2e-02, 2.7e-02 | 4.0e-04, 1.4e-03, 6.5e-04 |
| | lbfgs | 7.9e-03, 6.4e-03, 2.1e-02 | 1.3e-04, 1.3e-04, 8.8e-05 |
| | lm | 2.7e-04, 2.9e-04, 5.4e-04 | 5.8e-05, 5.8e-05, 5.8e-05 |
| | filter | 4.9e-03, 1.3e-03, 2.9e-03 | 5.8e-05, 6.0e-05, 5.9e-05 |
| Spray dryer | adam | 1.6, 1.6, 1.6 | 0.18, 0.13, 0.16 |
| | lbfgs | 0.62, 0.93, 1.5 | 5.8e-02, 7.8e-02, 6.1e-02 |
| | lm | 0.80, 1.7, 1.4 | 0.13, 0.28, 2.7e-02 |
| | filter | 1.9, 3.1, 2.4 | 7.7e-02, 2.7e-03, 5.7e-03 |
| Droplet | adam | 2.2, 2.2, 2.2 | 7.8e-03, 6.3e-03, 1.9e-02 |
| | lbfgs | 1.6e-02, 6.2e-03, 0.13 | 3.8e-03, 3.2e-03, 4.2e-03 |
| | lm | 1.6, 0.46, 0.79 | 0.60, 0.68, 0.63 |
| | filter | 1.1, 0.23, 0.42 | 2.0e-03, 1.4e-04, 1.7e-03 |
| Counter-current dryer | adam | 0.77, 0.77, 0.77 | 10, 10, 10 (loss not a number) |
| | lbfgs | 10, 10, 10 (loss not a number) | 10, 10, 10 (loss not a number) |
| | lm | 0.49, 0.54, 0.43 | 0.21, 0.35, 0.28 |
| | filter | 0.58, 2.8, 0.63 | 1.2e-02, 2.2e-02, 1.1e-02 |

- **Scaling wins wherever the run stays finite.** On the three scaled units, 35 of the 36 ratios are below 1; the one above is the droplet with `lm` on seed 2 (1.48).
- **The counter-current dryer fails with Adam and L-BFGS.** Scaled, Adam's loss ends not a number on all three seeds; L-BFGS's does with and without scaling. With `lm` and the filter scaling helps (0.01 to 0.65 times the error), but half its runs are failures, so the rule keeps it unscaled. The failure is item 17 of the roadmap's first hour.
- **Accuracy, not only stability.** The best errors are the evaporator's, 5.8e-05 with `lm` and the filter. The spray dryer's best is 2.7e-03 and the counter-current dryer's 1.1e-02, so these short runs on a small network are not a good fit of the dryers.

## Addendum: the counter-current dryer after item 17's fix

Written in `run.py` on 2027-01-01, before its runs. The rows above are kept as run, and the verdict above stands for the package it measured.

- **The cause of the failures.** The step compiled per equation wrote the derivative of the drying rate $\max(X - X_{eq}, 0)^{n}$, with $n$ a parameter (1.5), as $n\,b^{n}/b$, which is $0/0$ below $X_{eq}$. Autograd gives $n\,b^{n-1} = 0$ there. The compiled step takes over at step 32, where the runs went to a loss that was not a number. Fixed in `c88b541`; the scaling was not the cause.
- **What was run.** The counter-current dryer's 24 runs again with the fix, by the same protocol (`python run.py addendum SEED`, rows in `results/rows_after_17/`), judged by the same rule.

| Optimizer | Unscaled error (seeds 1, 2, 3) | Scaled error (seeds 1, 2, 3) | Ratio |
|---|---|---|---|
| adam | 0.77, 0.77, 0.77 | 0.25, 0.22, 0.24 | 0.29 to 0.33 |
| lbfgs | 0.33, 0.60, 0.32 | 0.16, 0.21, 0.20 | 0.36 to 0.63 |
| lm | 0.49, 0.54, 0.43 | 0.21, 0.35, 0.28 | 0.42 to 0.65 |
| filter | 0.58, 2.8, 0.63 | 1.2e-02, 2.2e-02, 1.1e-02 | 0.01 to 0.02 |

- **Verdict: scaled by default.** The geometric mean of the ratio is 0.18 (the bar is 0.8), and the ratio is below 1 in 12 of 12 runs (the rule asks 8).
- **Only the failed runs changed.** `lm` and the filter give the same errors as in the first runs, to the digits shown; Adam unscaled is unchanged too. Adam scaled and L-BFGS, which failed, now end finite.
- **Still not a good fit.** The best error is the filter's, 1.1e-02; with Adam and L-BFGS a run's error stays between 0.16 and 0.77 in these short runs.

## Limits

- One small network and short runs. The packaged Adam network (Fourier features, 1.3 million weights) was not tried.
- One horizon (60 s) and the units' default inputs.

## Running it

```
python run.py train 1                 # every unit, optimizer and setting, seed 1
python run.py train 2 SprayDryer      # one unit
python run.py table
python run.py addendum 1           # the counter-current dryer after item 17's fix, seed 1
python run.py addendum-table
```

- A run writes one file to `results/rows/` and is skipped if its file exists; `results/` is not committed.
- `D17_THREADS` sets PyTorch's threads per run (default 1). It changes the time, not the result.
