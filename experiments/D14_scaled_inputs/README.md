# D14: should `build_trainer(optimizer="lm")` scale the inputs on its own?

`normalize=True` sends each coordinate of the domain to $[-1, 1]$ before the first layer:

$$
z_i = 2\,\frac{x_i - x_i^\text{lo}}{x_i^\text{hi} - x_i^\text{lo}} - 1
$$

- **Plain**: `pde.build_trainer(optimizer="lm")`, the network takes the coordinates as they are. The default.
- **Scaled**: the same with `normalize=True`. The option also divides each term of the loss by the size of its field (the `scales` of the equation's spec).
- **Unit box**: a domain whose every side is $(0, 1)$. There the map is $z = 2x - 1$: the inputs are centred and doubled.
- **ratio**: the error scaled over the error plain, each the median of three seeds. Under 1 the scaled network is better.

## The rule, fixed before any run

Scaled inputs become the default with `lm` and `filter` when both hold:

1. no problem is worse by more than a factor of 2;
2. on the problems whose domain is not the unit box, the geometric mean of the ratio is under 0.5.

Otherwise the default stays and the docs say where `normalize=True` helps. The rule is in `run.py`, committed before the runs.

## Protocol

- The 29 catalog problems with an exact solution.
- The packaged `lm` trainer: a 3 × 32 `tanh` network, 2,000 + 500 + 500 points, 50 steps, new points every 5.
- Seeds 0, 1 and 2. The error is `pde.validate(model)["l2_error"]`.

## Result

**The rule fails on both conditions. The default stays.**

| | Problems | Geometric mean of the ratio | Better | Level | Worse | Worse by more than 2 |
|---|---|---|---|---|---|---|
| Unit box | 19 | 0.39 | 19 | 0 | 0 | 0 |
| Other domains | 10 | 1.30 | 3 | 1 | 6 | 2 |
| All | 29 | 0.59 | 22 | 1 | 6 | 2 |

1. **Condition 1 fails**: both KdV soliton problems, on $x \in (-15, 15)$, are 2.9 times worse.
2. **Condition 2 fails**: on the ten other domains the scaled network is 1.3 times worse on average, where the rule asked for 2 times better. This was the case the rule was written for, and the guess behind it was wrong.
3. **On the unit box the scaled network is better on all 19 problems**, by 1.2 to 90 times, 2.6 times on average.

| Problem | Domain | Plain | Scaled | Ratio |
|---|---|---|---|---|
| `helmholtz` | unit | 2.7e-01 | 3.0e-03 | 0.01 |
| `shallow_water_linear` | unit | 3.2e-02 | 3.0e-03 | 0.09 |
| `steady_convection_diffusion` | unit | 3.0e-04 | 5.6e-05 | 0.19 |
| `heat_3d` | unit | 2.4e-02 | 9.2e-03 | 0.38 |
| `heat_2d` | unit | 1.2e-03 | 4.9e-04 | 0.40 |
| `damped_wave` | unit | 3.2e-03 | 1.3e-03 | 0.40 |
| `heat_source` | unit | 3.1e-04 | 1.3e-04 | 0.42 |
| `klein_gordon` | unit | 3.2e-03 | 1.3e-03 | 0.42 |
| `reaction_diffusion_linear` | unit | 7.2e-05 | 3.8e-05 | 0.53 |
| `beam` | unit | 2.6e-02 | 1.4e-02 | 0.53 |
| `heat` | unit | 1.1e-04 | 6.2e-05 | 0.54 |
| `wave` | unit | 2.1e-03 | 1.2e-03 | 0.55 |
| `poisson` | unit | 1.4e-03 | 8.0e-04 | 0.57 |
| `wave_2d` | unit | 2.3e-02 | 1.4e-02 | 0.59 |
| `stokes_2d` | unit | 1.3e-02 | 8.7e-03 | 0.65 |
| `schrodinger` | unit | 2.6e-03 | 1.8e-03 | 0.69 |
| `heat_5d` | unit | 2.7e-01 | 2.1e-01 | 0.76 |
| `reaction_diffusion_pair` | unit | 1.2e-04 | 9.7e-05 | 0.80 |
| `poisson_4d` | unit | 1.4e-01 | 1.2e-01 | 0.84 |
| `burgers_travelling_wave` | $(-5, 5) \times (0, 2)$ | 1.8e-05 | 8.4e-06 | 0.46 |
| `advection_diffusion` | $(0, 2) \times (0, 1)$ | 5.8e-04 | 4.0e-04 | 0.69 |
| `hjb_linear_quadratic` | $(-1, 1)^3 \times (0, 1)$ | 5.5e-04 | 5.3e-04 | 0.96 |
| `logistic` | $t \in (0, 10)$ | 1.0 | 1.0 | 1.00 |
| `sine_gordon` | $(-10, 10) \times (0, 2)$ | 4.1e-06 | 5.0e-06 | 1.23 |
| `porous_medium` | $(-3, 3) \times (1, 2)$ | 1.4e-02 | 1.9e-02 | 1.34 |
| `convection` | $(0, 2) \times (0, 1)$ | 5.6e-04 | 9.9e-04 | 1.78 |
| `harmonic_oscillator` | $t \in (0, 10)$ | 3.3e-01 | 6.0e-01 | 1.82 |
| `kdv_soliton` | $(-15, 15) \times (0, 2)$ | 2.1e-05 | 6.1e-05 | 2.91 |
| `kdv_two_parameter` | $(-15, 15) \times (0, 2)$ | 2.1e-05 | 6.1e-05 | 2.91 |

## What follows

1. **`normalize` stays off by default.**
2. **The docs say where it helps**: on a domain that is the unit box, pass `normalize=True` with `lm`. On a wide domain whose solution is narrow next to it (a soliton on $(-15, 15)$), leave it off.
3. **A candidate, not a result**: scaling when the domain is the unit box, and only then. It was read off these 29 problems, so it needs its own rule and other problems before it becomes a default.
4. **Why the unit box gains was not examined.** The map there centres the inputs and doubles them; which of the two matters, or whether a larger first layer does the same, is open.
5. **Two problems fail either way**: the packaged `lm` trainer does not solve the two ordinary equations on $t \in (0, 10)$ in 50 steps (`logistic` at an error of 1.0, `harmonic_oscillator` at 0.33). That is a finding about the trainer, outside this question.

## Files

| File | What it does |
|---|---|
| `run.py train SEED [KEY ...]` | Both settings on every problem; one row per run under `results/rows` |
| `run.py table` | The table above and the rule's verdict |
