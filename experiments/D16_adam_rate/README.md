# D16: which Adam rate should each packaged network start with?

The contract tests of 2026-12-11 found that at the packaged `learning_rate: 0.005` the loss of every packaged network rises in its first steps, and SIREN's does not come back. This experiment chose a starting rate per network by a rule written in `run.py` before any of its runs.

## What it decides

The starting rate of Adam for each packaged network: the `adam_learning_rate:` block of `pinnrl/config/config.yaml`. `CustomPDE.build_trainer` and `pinnrl-train` take it when the optimizer is Adam and no rate is named.

## Protocol

- **Networks**: every name in `pinnrl.config.ARCHITECTURES`, with its packaged options.
- **Problems**: `burgers_travelling_wave`, `wave` and `advection_diffusion` of the catalog. Heat and seed 0 found the defect, so they are left out.
- **The user's path**: `pde.build_trainer(name, num_epochs=500, learning_rate=..., warmup_epochs=...)`, then `trainer.train()`. Everything else as packaged: the cosine schedule, clipping at 1, weight decay, early stopping, 5,000 points in batches of 2,048.
- **Settings**: 5e-3 (packaged), 1e-3 and 2e-4; 5e-3 and 1e-3 again with a linear warm-up over 50 epochs ("warm").
- **Seeds**: 1 picks, 2 confirms.
- **error**: `pde.validate(model)["l2_error"]`, at most 1 (a network that learned nothing). A run that raises, or whose loss stops being a number, counts as 1.
- **overshoot**: the largest loss of a step divided by the loss before the first step.
- **Per network and seed**: the geometric mean of the error over the three problems, and the largest overshoot.

## The rule (from `run.py`, written before the runs)

1. **Pick, on seed 1**: among the settings whose overshoot is at most 10 on all three problems, the one with the lowest error. Within 5 % of the lowest, the packaged setting comes first, then the higher rate, then no warm-up.
2. **Confirm, on seed 2**: the pick's overshoot is at most 10 there, and its error is at most 0.8 times the packaged setting's. When the packaged setting overshoots above 10 on any of the network's six runs, the bar is 1.
3. **Apply**: a confirmed pick becomes that network's rate. If every network confirmed the same pick, it would replace the packaged rate for all of them.
4. **No pick**: the network keeps 0.005 and stays on the roadmap's list.

## Result

| Network | Pick | Seed 2: error against the packaged rate | Bar | Outcome |
|---|---|---|---|---|
| feedforward | 2e-4 | 0.20 | 0.8 | **2e-4** |
| fourier | 2e-4 | 0.01 | 1 | **2e-4** |
| attention | 1e-3 | 0.45 | 1 | **1e-3** |
| autoencoder | 2e-4 | 0.14 | 1 | **2e-4** |
| fno | 2e-4 | 0.03 | 1 | **2e-4** |
| siren | none: every setting overshoots above 10 on seed 1 | | | keeps 5e-3 |
| resnet | 10 of its 30 runs were still running on 2026-12-31 | | | keeps 5e-3 until they end |

- **No single rate.** Five networks confirmed a pick, but not the same one, so each rate is set for its network alone (rule 3).
- **The packaged rate overshoots.** At 5e-3 the loss rises above 10 times its start on at least one problem for every network but the feed-forward one: Fourier features 7.5e+05, ResNet 5.5e+09, SIREN 1.1e+22, attention 1.7e+02, the autoencoder 19, the FNO 15.
- **A warm-up removes most of it, but is not the pick.** With 50 epochs of warm-up at 5e-3 the overshoot is 1.0 to 1.3 for the feed-forward network, attention, the autoencoder and the FNO; Fourier features reach 8.4, SIREN and ResNet 1e+11 or more. On seed 1 the error of those four is still 2 to 35 times their pick's. On seed 2, attention with a warm-up ends lower than its pick (3.9e-03 against 9.8e-03); the rule confirms on seed 2 against the packaged setting only.
- **SIREN learns nothing at the higher rates.** Its error is 0.6 to 1.0 at every setting above 2e-4. At 2e-4 it is 4.5e-03 and 4.4e-03 on the two seeds, 220 times lower than at the packaged rate, but the loss rises 11 and 16 times first, and the rule's limit is 10. No rate below 2e-4 was tried.

Every run, as `python run.py table` prints it:

```
network      setting    | seed 1: error, overshoot | seed 2: error, overshoot
feedforward  5e-3       | 6.05e-02  4.4e+00        | 1.52e-02  6.5e+00
feedforward  5e-3 warm  | 3.15e-02  1.0e+00        | 4.33e-02  1.0e+00
feedforward  1e-3       | 1.48e-02  2.1e+00        | 4.94e-03  4.3e+00
feedforward  1e-3 warm  | 4.55e-03  1.0e+00        | 5.30e-03  1.0e+00
feedforward  2e-4       | 2.91e-03  2.8e+00        | 2.98e-03  1.5e+00
fourier      5e-3       | 4.69e-02  4.8e+05        | 9.20e-02  7.5e+05
fourier      5e-3 warm  | 3.15e-01  1.2e+00        | 3.65e-01  8.4e+00
fourier      1e-3       | 1.04e-03  1.1e+02        | 1.17e-03  7.4e+01
fourier      1e-3 warm  | 3.96e-03  1.0e+00        | 1.24e-03  1.0e+00
fourier      2e-4       | 2.29e-03  6.1e+00        | 1.22e-03  3.7e+00
siren        5e-3       | 1.00e+00  1.1e+22        | 9.98e-01  7.4e+21
siren        5e-3 warm  | 1.00e+00  9.0e+12        | 1.00e+00  2.7e+11
siren        1e-3       | 1.00e+00  1.9e+06        | 5.94e-01  6.1e+05
siren        1e-3 warm  | 8.39e-01  3.0e+03        | 8.06e-01  5.2e+03
siren        2e-4       | 4.52e-03  1.1e+01        | 4.35e-03  1.6e+01
attention    5e-3       | 1.75e-02  1.7e+02        | 2.21e-02  1.2e+01
attention    5e-3 warm  | 9.91e-03  1.3e+00        | 3.94e-03  1.1e+00
attention    1e-3       | 4.54e-03  3.6e+00        | 9.83e-03  1.9e+00
attention    1e-3 warm  | 1.59e-02  1.0e+00        | 6.65e-03  1.0e+00
attention    2e-4       | 1.61e-02  1.0e+00        | 1.62e-02  1.0e+00
autoencoder  5e-3       | 3.53e-02  1.2e+01        | 2.22e-02  1.9e+01
autoencoder  5e-3 warm  | 9.14e-02  1.0e+00        | 2.01e-02  1.0e+00
autoencoder  1e-3       | 8.14e-03  3.9e+00        | 2.71e-02  4.6e+00
autoencoder  1e-3 warm  | 5.41e-03  1.0e+00        | 1.37e-02  1.0e+00
autoencoder  2e-4       | 2.61e-03  1.0e+00        | 3.21e-03  1.4e+00
fno          5e-3       | 6.43e-02  1.5e+01        | 5.70e-02  1.0e+01
fno          5e-3 warm  | 1.37e-02  1.0e+00        | 4.59e-03  1.0e+00
fno          1e-3       | 2.14e-03  5.0e+00        | 1.11e-02  7.1e+00
fno          1e-3 warm  | 1.93e-03  1.0e+00        | 1.89e-03  1.0e+00
fno          2e-4       | 1.63e-03  1.0e+00        | 1.45e-03  1.4e+00
```

## After the verdict: the first Adam example

Getting started's Adam route, `pde.build_trainer(num_epochs=3000)` and `trainer.train()` on its heat problem (Fourier features, early stopping as packaged), was run once at each rate on seed 0 after the verdict, to correct the page's figure.

| Rate | Stopped at epoch | Error |
|---|---|---|
| 5e-3 (before) | 231 | 2.2 |
| 2e-4 (now) | 611 | 5.0e-02 |

- One problem and one seed: it does not enter the rule, and it agrees with it.
- The page said "ends near 1 %"; neither run did.

## Limits

- **Short runs.** A run here is 500 epochs; a packaged run is 3,000. A short run favours a high rate, so the test leans towards keeping 0.005. This was written into the rule before the runs.
- **Two seeds, three problems**, all in one space dimension and time.
- **Adam alone.** The rates apply only when the optimizer is `adam`. L-BFGS, `adam_lbfgs`, `lm` and `filter` keep `optimizer_config.learning_rate`.

## Running it

```
python run.py train 1            # every network, every setting, every problem, seed 1
python run.py train 2 resnet     # one network
python run.py table
```

- A run writes one file to `results/rows/`; a run whose file exists is skipped. `results/` is not committed.
- `D16_THREADS` sets PyTorch's threads per run (default 1). It changes the time, not the result.
- The last ResNet runs were started one at a time with `run.one`, the function `train` calls, under the same file names.
- The machine slept for about two days during them. A row's `seconds` counts that time; the rule does not use it.
