# D15: what do periodic sides built into the network's inputs buy?

A periodic space coordinate enters the network as a cosine and a sine (Dong and Ni, 2021, *J. Comput. Phys.* 435):

$$
x \;\mapsto\; \Big(\cos\frac{2\pi (x - x^\text{lo})}{x^\text{hi} - x^\text{lo}},\; \sin\frac{2\pi (x - x^\text{lo})}{x^\text{hi} - x^\text{lo}}\Big)
$$

- **Built in**: $u$ and every derivative agree on the two faces whatever the weights are. In the loss they agree as well as the weight of that term makes them.
- **`loss`**: `conditions="loss"`, the default. The start and the sides are terms of the loss.
- **`periodic`**: `conditions="loss"` with periodic inputs. The sides hold, the start is a term.
- **`initial`**: `conditions="built_in"` without periodic inputs. The start holds, the sides are terms. What `built_in` did on these problems before.
- **`both`**: `conditions="built_in"`. The start and the sides hold. What it does now.

## What it decides

No default. `conditions="loss"` stays, and the table goes into the docs next to `conditions="built_in"`, good or bad. The protocol was written in `run.py` before the runs.

## Protocol

- **Catalog**: the four problems with periodic sides and an exact solution. The packaged `lm` trainer (3 × 32 `tanh`, 2,000 + 500 + 500 points), 50 steps, seeds 0 to 2. The median of the three is reported.
- **Public**: three problems of experiment D12 with its network, its points, `normalize=True` and its step counts. One seed.
- **Error**: relative L2 against the exact solution, or on the problem's published test grid.

## Result

| Problem | `loss` | `periodic` | `initial` | `both` | `both` over `loss` |
|---|---|---|---|---|---|
| `advection_diffusion` | 5.8e-04 | 2.8e-04 | 3.2e-04 | 7.1e-05 | 0.12 |
| `convection` | 5.6e-04 | 1.0e-03 | 6.5e-04 | 1.1e-04 | 0.19 |
| `shallow_water_linear` (two fields) | 3.2e-02 | 1.4e-03 | 2.8e-03 | 6.1e-04 | 0.019 |
| `stokes_2d` (two space dimensions, three fields) | 1.3e-02 | 1.5e-02 | 3.3e-01 | 3.0e-01 | 23 |
| Allen–Cahn (public, 700 steps) | 1.1e-02 | 9.9e-04 | 8.4e-01 | 7.0e-04 | 0.066 |
| Convection, speed 40 (public, 300 steps) | 8.9e-05 | 3.9e-02 | 5.6e-01 | 1.1e-02 | 118 |
| Reaction (public, 400 steps) | 2.9e-03 | 1.0e-03 | 9.5e-04 | 6.0e-04 | 0.21 |

1. **With periodic inputs `built_in` is better than it was on six of seven and level on one**: `both` against `initial` is 1.6 to 6 times lower on four problems, 53 times on convection at speed 40 and 1,200 times on Allen–Cahn, where the start alone built in does not train (0.84). On `stokes_2d` the two are level, and both poor.
2. **Against the default it wins on five and loses badly on two.** 5 to 53 times lower error on the three one-dimensional catalog problems, 15 times on Allen–Cahn, 5 times on reaction. 23 times higher on `stokes_2d` and 118 times higher on convection at speed 40.
3. **The two losses come with the start, not with the sides.** On both problems the start built in alone is the worst setting (0.33 and 0.56), and periodic inputs do not make it worse. Why the built-in start fails there was not examined.
4. **Periodic inputs without the built-in start are mixed**: 2 to 22 times better on four problems, level on `stokes_2d`, 1.8 times worse on `convection` and 440 times worse on convection at speed 40.
5. **Allen–Cahn against the published best** (2.2e-06, experiment D12): from 4,800 times behind to 320 times behind. One seed.

## What follows

1. **The default stays `conditions="loss"`**, as decided beforehand.
2. **The docs carry the table** and say where `built_in` loses.
3. **Open**: why the built-in start fails on `stokes_2d` and on fast convection. Until that is known, `built_in` on a new problem should be compared with `loss` on a short run.
4. **Speed alone is not the cause** (a look after the result, one seed, no part of the experiment). A sine convected at speeds 1, 5, 10 and 20 on $(0, 2\pi)$, the packaged `lm` trainer, 50 steps, inputs not scaled: `built_in` is ahead of `loss` at every speed (7.5e-06 against 1.6e-03 at speed 1, 0.10 against 0.82 at speed 20), and at speed 40 neither trains in 50 steps. The public problem differs in two things, scaled inputs and 300 steps, and neither was varied.

## Limits

- The public problems are one seed each.
- 50 steps on the catalog and 300 to 700 on the public problems. A longer run may change the order.
- Four of the seven problems are linear.

## Files

| File | What it does |
|---|---|
| `run.py train SEED [KEY ...]` | The four catalog problems, every setting; one row per run under `results/rows` |
| `run.py public KEY SETTING` | One public problem of D12, seed 0 |
| `run.py table` | The table above |
