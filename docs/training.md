# Training

This page is for anyone who trains a network with `pinnrl`, from the command line or from Python. It states the loss, lists every option with its packaged default, and gives the workflows as steps.

$$
\mathcal{L}(\theta) = w_r\,\mathcal{L}_r + w_b\,\mathcal{L}_b + w_i\,\mathcal{L}_i + w_d\,\mathcal{L}_d,
\qquad
\mathcal{L}_r = \frac{1}{N_r}\sum_{j=1}^{N_r} \ell\big(\mathcal{N}[u_\theta](x_j, t_j)\big)
$$

- **$\mathcal{N}[u_\theta]$**: the residual of the equation $\mathcal{N}[u] = 0$ on the network $u_\theta$.
- **Collocation point**: a point $(x_j, t_j)$ inside the domain where the residual is evaluated. A batch holds $N_r$ of them.
- **$\mathcal{L}_b$, $\mathcal{L}_i$, $\mathcal{L}_d$**: the same mean for the boundary-condition error, the initial-condition error and the misfit $u_\theta - u_\text{obs}$ to the observations. $\mathcal{L}_d$ is zero when none are attached.
- **$\ell$**: the error's square (`mse`, the default), its absolute value (`mae`) or the Huber function (`huber`).
- **$w_r, w_b, w_i, w_d$**: the loss weights `residual`, `boundary`, `initial` and `data`.

The mode selects which terms count. The physics terms are $\mathcal{L}_r$, $\mathcal{L}_b$ and $\mathcal{L}_i$.

| `mode` | Terms in the loss | Trained |
|---|---|---|
| `forward` (default) | physics terms, plus data if observations are attached | $\theta$ |
| `inverse` | physics terms and data | $\theta$ and the selected parameters of the equation (see [Inverse problems](inverse_problems.md)) |
| `data_augmented` | physics terms and data | $\theta$ |
| `data_only` | data only | $\theta$ |

Outside `forward`, a data weight of zero or less is replaced by 1.

## Command line

```bash
pinnrl-train --pde <key> [--arch <architecture>] [options]
```

Unset options come from the packaged `config.yaml`: its `training` block, the chosen `architectures` entry, and the PDE's block in `pde_configs`. Pass `--config my.yaml` to use your own.

| Group | Flags |
|---|---|
| Problem | `--pde` (key or display name) or `--pde-file` (your own equation as YAML, see [Custom equations](custom_equations.md)), `--arch` (`feedforward`, `resnet`, `fourier`, `siren`, `fno`, `attention`, `autoencoder`), `--config`, `--device` (`cpu`, `mps`, `cuda`; falls back to CPU) |
| Budget | `--epochs`, `--batch-size`, `--collocation-points`, `--boundary-points`, `--initial-points`, `--lr` |
| Sampling | `--collocation-distribution` (`uniform`, `stratified`, `residual_based`); `--rl` for the experimental bandit sampler (1-D) |
| Optimizer | `--optimizer` (`adam`, `lbfgs`, `adam_lbfgs`, `lm`, `filter`), `--lr-scheduler` (`cosine`, `reduce_lr`), `--weight-decay`, `--gradient-clipping`, `--early-stopping` (`on`, `off`) |
| Loss | `--adaptive-weights` (`off`, `lrw`, `rbw`), `--loss-function` (`mse`, `mae`, `huber`), `--huber-delta` |
| Mode | `--mode` (`forward`, `inverse`, `data_only`, `data_augmented`) |
| Engine | `--derivatives` (`auto`, `autograd`; `native` is an old alias of `auto`), `--normalize` / `--no-normalize`, `--conditions` (`loss`, `built_in`) |
| Inverse | `--identify NAME` (repeatable), `--initial-guess NAME=VALUE`, `--obs-path file.npz`, `--obs-points`, `--obs-noise` |
| Datasets | `--dataset NAME`, `--dataset-split`, `--dataset-traj`, `--dataset-points`, `--dataset-steps`, `--dataset-seed`, `--dataset-base` |

Examples:

```bash
# Burgers with residual-based adaptive sampling and Adam followed by L-BFGS
pinnrl-train --pde burgers --arch fourier --epochs 3000 \
  --collocation-distribution residual_based --optimizer adam_lbfgs

# 2-D heat with gradient-balanced loss weights
pinnrl-train --pde heat_2d --arch fourier --adaptive-weights lrw
```

- Each run is saved in `./runs/<timestamp>_<PDE display name>_<arch>_<rl|no_rl>/`.
- A Well run has the dataset name in place of the PDE (see [Datasets](datasets.md)).
- Early-stopping `patience` is counted in epochs. Validation runs every `validation_frequency` epochs.

### Options and defaults

Defaults are the values of the `training` block of the packaged `config.yaml`. The full key list is in the [configuration reference](reference/config.md).

**Budget**

| Key | Flag | Default | Meaning |
|---|---|---|---|
| `num_epochs` | `--epochs` | 3000 | Epochs |
| `batch_size` | `--batch-size` | 2048 | Collocation points per optimizer step |
| `num_collocation_points` | `--collocation-points` | 5000 | Collocation points per epoch |
| `num_boundary_points` | `--boundary-points` | 5000 | Points per boundary face |
| `num_initial_points` | `--initial-points` | 5000 | Points on the initial condition |

- **Epoch**: `max(1, num_collocation_points // batch_size)` optimizer steps on freshly sampled batches. With `lbfgs` it is one full batch.

**Optimizer**

| Key | Flag | Default | Meaning |
|---|---|---|---|
| `optimizer` | `--optimizer` | `adam` | `adam`, `lbfgs`, `adam_lbfgs` (Adam first, then L-BFGS), `lm` (Levenberg–Marquardt) or `filter` (a Kalman filter), both below |
| `adam_lbfgs_switch_ratio` | none | 0.7 | Fraction of the epochs spent in the Adam phase |
| `optimizer_config.learning_rate` | `--lr` | 0.005; with Adam, the network's rate in `adam_learning_rate:` (below) | Learning rate |
| `optimizer_config.weight_decay` | `--weight-decay` | 0.0005; 0 in an inverse run | L2 penalty on the network weights (Adam only) |
| `gradient_clipping` | `--gradient-clipping` | 1.0; 0 in an inverse run | Largest gradient norm of the network weights; 0 disables it. Not in the file: it is the default of `TrainingConfig` |
| `lbfgs` | none | `history_size` 50, `max_iter` 20, `line_search_fn` `strong_wolfe`, `tolerance_grad` 1e-7, `tolerance_change` 1e-9 | Passed to `torch.optim.LBFGS` |
| `lm` | none | `damping` 1e-3, `tries` 8, `last_layer` `trained`, `warm_steps` 60 | Levenberg–Marquardt: the first damping, the dampings tried per step, and the last layer `trained` or `solved` (below) |
| `filter` | none | `prior` 1, `memory` 25, `shortest` 20, `cap` 1e20 | The Kalman filter: the first variance of a weight, the memory, and the cap on a variance |
| `precision` | none | `auto` | `float32`, `float64`, or `auto`: float64 with `lm` and `filter`, float32 otherwise |

- **Adam's starting rate per network** (`adam_learning_rate:` in `config.yaml`): 2e-4 for `feedforward`, `fourier`, `autoencoder` and `fno`, 1e-3 for `attention`. `siren` and `resnet` keep 0.005. Experiment [D16](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D16_adam_rate) chose them by a rule written before its 210 runs; at 0.005 the loss of every network but the feed-forward one first rose to more than 10 times its start. `build_trainer` and `pinnrl-train` use the block when the optimizer is `adam` and neither the call nor `--lr` names a rate. A config file of your own without the block keeps its own rate.
- L-BFGS runs without gradient clipping, weight decay or adaptive weights.
- Parameters of the equation that are being identified never receive weight decay.
- **L-BFGS safeguard**: a step whose loss is not finite, or more than 10 times the loss before it, is rolled back and the L-BFGS rate is halved. After 3 such steps in a row the trainer returns to Adam.

**Levenberg–Marquardt** (`optimizer: lm`)

Adam and L-BFGS see the loss as one number. The loss is a sum of squares, and this optimizer uses each of them:

$$
L(\theta) = \lVert r(\theta) \rVert^2, \qquad (J^\top J + \lambda I)\,\delta = -J^\top r, \qquad \theta \leftarrow \theta + \delta
$$

- **$r$**: one row per point. The equation's residual at each collocation point and the misfit at each boundary, initial and data point, scaled so the squares sum to the trainer's loss.
- **$J$**: the Jacobian $\partial r / \partial \theta$, how each row moves with each weight. It covers the network's weights and the equation's own trainable parameters.
- **$\lambda$**: the damping. Large, the step is a short gradient step. Small, it is the Gauss–Newton step, which solves the linearized problem exactly.
- **Gain ratio**: the decrease of the loss divided by the decrease the linear model promised. A step that raises the loss is undone and tried with a larger $\lambda$; after an accepted step $\lambda$ shrinks.

```python
import torch

from pinnrl.pdes.catalog import from_catalog

torch.manual_seed(0)
pde = from_catalog("heat")       # u_t = alpha u_xx, u = 0 on both sides
small = {"hidden_dims": [32, 32, 32], "layer_norm": False}
points = dict(batch_size=2000, num_collocation_points=2000,
              num_boundary_points=500, num_initial_points=500)
trainer = pde.build_trainer("feedforward", model=small, optimizer="lm", **points)
trainer.train_steps(num_steps=30, resample_every=5)
print(f"relative L2 error: {pde.validate(trainer.model)['l2_error']:.1e}")   # about 2e-04
```

1. It works for any equation of the package, with no code per equation (`pinnrl.training.least_squares.Linearization` gives $r$ and $J$ for your own optimizer).
2. It needs `loss_function: mse` and fixed loss weights (no adaptive weighting), each row at one point, and derivatives up to order 4.
3. It runs in float64 by default (`precision: auto`). In float32 the error stops near 1e-4.
4. A step costs the square of the number of weights, or of rows if fewer. Use networks of a few thousand weights: 3 × 32, not 6 × 256. Above 20,000 weights the optimizer warns; the filter refuses above 8,000.

    - **Defaults**: `pde.build_trainer(optimizer="lm")` alone takes the network and the points written out above, and `optimizer="filter"` the same network with batches of 48 (the `least_squares:` block of `config.yaml`). Whatever the call names is kept, and so is another architecture, with its own packaged size.
5. There is no learning rate and no schedule. Keep each batch for a few steps (`resample_every`).

The same algorithm as a prototype in plain PyTorch ([experiment D10](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D10_least_squares_optimizer)) reaches, on one core in 60 s, errors 120 times (heat) and 220 times (KdV) below Adam then L-BFGS, and 3 times below on Burgers, where the front sets the error. The packaged optimizer takes the same steps; it has not been timed against the prototype yet.

**The last layer solved** (`lm: {last_layer: solved}`)

A network is linear in its last layer, $u_\theta = c^\top \phi(x; w) + c_0$. For a linear equation the rows are then linear in $c$, so $c$ is solved, not trained, and the step moves $w$ alone (variable projection):

$$
c(w) = \arg\min_c \lVert r(w, c) \rVert^2, \qquad \delta_w = -(\tilde J^\top \tilde J + \lambda I)^{-1} \tilde J^\top \tilde r, \qquad \tilde J = (I - Q Q^\top) J_w, \quad \tilde r = (I - Q Q^\top)\, r
$$

- **$c$, $c_0$**: the weights and the bias of the last layer. **$w$**: every other weight, and the equation's own trainable parameters.
- **$\phi$**: the outputs of the last hidden layer. They are the basis; $w$ shapes it.
- **$Q$**: an orthonormal basis of the range of $J_c = \partial r / \partial c$. $\tilde J$ and $\tilde r$ are what a change of $w$ does once $c$ has answered it (Kaufman's approximation).
- **$c(w)$**: one least-squares solve where the rows are linear in $c$; a second Gauss–Newton sweep on $c$ alone where they are not.
- **`warm_steps`** (60): the first steps train every weight. On a nonlinear equation a last layer solved on random features can settle on a wrong solution; a linear equation needs none.

```python
solved = {"last_layer": "solved", "warm_steps": 0}
trainer = pde.build_trainer("feedforward", model=small, optimizer="lm", lm=solved, **points)
trainer.train_steps(num_steps=25, resample_every=5)
print(f"relative L2 error: {pde.validate(trainer.model)['l2_error']:.1e}")   # about 3e-07
```

Relative $L^2$ error after 100 steps, the last layer trained or solved (network 3 × 32, 2,000 equation points, the default boundary and initial points, seed 0):

| Problem (catalog key) | `trained` | `solved` | Times lower |
|---|---|---|---|
| `heat` | 5.1e-06 | 3.9e-08 | 130 |
| `heat`, `conditions="built_in"` | 2.3e-06 | 7.9e-11 | 29,000 |
| `advection_diffusion` | 7.1e-05 | 1.6e-06 | 45 |
| `wave` | 5.8e-04 | 2.3e-06 | 250 |
| `poisson` | 2.4e-04 | 1.7e-06 | 140 |
| `helmholtz` | 3.6e-04 | 3.8e-06 | 94 |
| `heat_2d` | 3.2e-04 | 3.1e-05 | 10 |
| `burgers_travelling_wave`, 200 steps | 1.9e-07 | 2.9e-08 | 6.5 |
| `kdv_soliton`, 200 steps | 3.2e-06 | 2.8e-06 | 1.2 |

1. **Linear equations** (the first seven rows, `warm_steps: 0`): 10 to 250 times lower, and 29,000 times with the data built in.
2. **Nonlinear equations** (the last two rows, 60 warm steps): 6.5 times lower on the Burgers wave and level on KdV. They need the warm steps: with `warm_steps: 0` the Burgers wave stays at 0.12.
3. **Cost**: a step takes 1.2 to 1.6 times a plain one, for one more Jacobian, of the last layer alone, and its QR factorization. At equal time the gain holds: heat is at 2.7e-06 after 200 plain steps and at 3.9e-08 after 100 solved ones, in two thirds of the time.
4. **It needs** an output that is linear in the last layer's weights, which every architecture of the package has, and says so otherwise. It works with `conditions="built_in"`, with `normalize=True` and with trainable parameters of the equation.
5. For `lm` only. The filter trains every weight.

**Kalman filter** (`optimizer: filter`)

The same rows, taken as a stream. Each step draws a small batch of fresh rows, never seen again, and updates the weights and their covariance:

$$
K = P J^\top (J P J^\top + I)^{-1}, \qquad \theta \leftarrow \theta - K r, \qquad P \leftarrow \frac{P - K J P}{f}
$$

- **$P$**: the covariance of the weights. It is the memory: what every earlier batch said about each direction of the weights, so 64 rows move the weights as thousands would.
- **$K$**: the gain. Rows along directions that $P$ holds uncertain move the weights most.
- **$f$**: the forgetting factor, $1 - 1/\max(20, k/25)$ at step $k$. The filter remembers one batch in 25 of those seen, at least 20: short early, while the network is far off, long late.
- **Cap**: no variance may exceed `cap` times `prior`. Forgetting inflates the directions no row measures, without bound otherwise. A direction measured with information $\lambda$ per batch is corrected at the rate $\min(1 - f,\ \text{cap} \cdot \lambda)$, so the cap sets how weak a direction the filter still corrects.
- **Square root**: the filter carries $S$ with $P = S S^\top$ and takes the same step through it, from $J S = U \Sigma V^\top$: $\theta \leftarrow \theta - S V\, \Sigma (\Sigma^2 + I)^{-1} U^\top r$ and $S \leftarrow S\,(I + V D V^\top)/\sqrt{f}$ with $D = (I + \Sigma^2)^{-1/2} - I$. $S$ holds the square root of $P$'s range, so the variances may span 32 decades in double precision where $P$ itself allows 16.
- **Refusal**: a step that raises the loss of its own batch more than fourfold is undone and tried again with the rows' noise 4, 16, … 1024 times larger ($I \to nI$ in $K$: a shorter step). If every try fails the batch is skipped and $P$ starts again. `optimizer.retried` and `optimizer.rejected` count both.

```python
trainer = pde.build_trainer(
    "feedforward", model=small, optimizer="filter",
    batch_size=48, num_collocation_points=48, num_boundary_points=4, num_initial_points=8,
)
trainer.train_steps(num_steps=1000)
print(f"relative L2 error: {pde.validate(trainer.model)['l2_error']:.1e}")   # about 2e-08
```

1. Keep the batch small: 48 equation rows and 16 on the boundary and the initial line. The boundary and initial points are drawn again at every step.
2. The requirements are Levenberg–Marquardt's. $P$ has one entry per pair of weights: at most 8,000 weights.
3. `trainer.optimizer.covariance` is $P$ after training and `trainer.optimizer.root` is $S$.
4. **The cap is the late floor.** After 3,000 steps (3 × 32, seed 0), with `cap` 1e12 and 1e20: heat with the data built in 5.9e-10 and 9.8e-13; heat with the data in the loss 8.7e-09 and 1.0e-09; the KdV soliton 4.2e-04 with both, where the error is far above the floor. The square root is what allows 1e20.
5. **A thin front needs more than 48 uniform rows.** On `burgers_travelling_wave`, whose front is 2 % of the domain, the filter stays at 0.73 where `lm` on 2,000 points reaches 2e-07. In the prototype the filter fits such a front once it chooses its rows by residual and uncertainty; that choice is not in the package yet.

In the prototype (experiment D10, 180 s on one core, three seeds) the filter ends 12 to 150 times below Levenberg–Marquardt on heat, Burgers and KdV, and is the best method found on Allen–Cahn. Late on heat and KdV a self-scaled Broyden method, which the package does not have, is ahead of it. The packaged filter has not been timed against the prototype yet.

**Learning-rate schedule**

| Key | Flag | Default | Meaning |
|---|---|---|---|
| `scheduler_type` | `--lr-scheduler` | `cosine` | `cosine`, `reduce_lr` or `constant` (`constant` only through the config) |
| `warmup_epochs` | none | 0 | Epochs of linear ramp before the schedule starts |
| `reduce_lr_params` | none | `factor` 0.5, `patience` 50, `min_lr` 1e-6 | The plateau schedule, and the floor of the cosine one |

- `cosine` runs from `learning_rate` to `min_lr` over `num_epochs - warmup_epochs`.
- `reduce_lr` watches the epoch training loss.
- While L-BFGS runs, any schedule other than `constant` is replaced by `reduce_lr`.

**Sampler**

| `collocation_distribution` | Default | How points are drawn |
|---|---|---|
| `uniform` | yes | Uniformly at random in the domain |
| `stratified` | no | Each axis cut into equal bins with one random sample per bin (Latin-hypercube style) |
| `residual_based` | no | RAD, residual-based adaptive distribution (Wu et al., 2023): from a uniform pool of 4 times the batch, with probability $p \propto \lvert r\rvert^k / \overline{\lvert r\rvert^k} + c$ in the residual $r$, with $k = 1$, $c = 0$ |
| `adaptive` (`--rl`) | no | Experimental bandit on a 16 × 8 grid of $(x, t)$ cells, 1-D equations only; half the points from the policy, half uniform |

- `residual_based` falls back to `uniform` when the residual cannot be computed or the weights are not finite.

**Loss**

| Key | Flag | Default | Meaning |
|---|---|---|---|
| `loss_weights` | none | `residual` 15, `boundary` 20, `initial` 10, `data` 10 | The static weights $w_r, w_b, w_i, w_d$ |
| `adaptive_weights` | `--adaptive-weights` | off (`strategy` `rbw`, `alpha` 0.7, `eps` 1e-6, `initial_weights` [0.3, 0.4, 0.3]) | `lrw` or `rbw`; replaces $w_r, w_b, w_i$, never $w_d$ |
| `loss_function` | `--loss-function` | `mse` | The reduction $\ell$: `mse`, `mae` or `huber` |
| `huber_delta` | `--huber-delta` | 1.0 | Threshold of the Huber function |

- **`lrw`**: each physics weight is proportional to the inverse of the running mean of that term's gradient norm, $w_k \propto 1 / (\bar g_k + \varepsilon)$. A term with zero gradient gets weight 0.
- **`rbw`**: each physics weight is proportional to the running mean of that term's loss.
- **`alpha`**: how much of the running mean is kept at each update. A lower value adapts faster.
- Adaptive weights sum to 1. The first step uses `initial_weights`.

**Stopping and validation**

| Key | Flag | Default | Meaning |
|---|---|---|---|
| `early_stopping` | `--early-stopping` | `enabled` true, `patience` 100, `min_delta` 1e-7 | Stop when the validation loss has not improved by `min_delta` for `patience` epochs. A warning says so when it happens. In Python `early_stopping=False` switches it off |
| `validation_frequency` | none | 10 | Validate, log, check early stopping and checkpoint every N epochs |

**Engine and normalisation**

| Option | Flag | Default | Meaning |
|---|---|---|---|
| `derivatives` | `--derivatives` | `auto` | `auto` takes the residual's derivatives from the compiled engine (the C++ kernel `pinnrl.native`, see [The native engine](engine.md)) where it applies and from autograd elsewhere; `autograd` switches the engine off |
| `normalize` | `--normalize`, `--no-normalize` | the problem's `normalize`: on for the four network forms of `pinnrl.process` ([D17](process_twins.md)), else off | Network inputs mapped from the domain to $[-1, 1]$, outputs scaled by the `scales` of the equation's spec, loss terms in those units |
| `conditions` | `--conditions` | `loss` | `built_in` puts the initial and boundary data into the network's output, below; `loss` keeps them as terms of the loss |

**Where `normalize` helps with `lm`** (experiment D14: the 29 catalog problems with an exact solution, three seeds, 50 steps)

| Domain | Problems | Error with `normalize` over error without (geometric mean) |
|---|---|---|
| The unit box: every side is $(0, 1)$ | 19 | 0.39, and lower on all 19 |
| Any other | 10 | 1.30, and 2.9 times higher on the KdV soliton on $(-15, 15)$ |

- **On the unit box**, pass `normalize=True`.
- **On a wide domain whose solution is narrow next to it**, leave it off.
- **It stays off by default.** The rule for switching it on was fixed before the runs, and it failed.

**Conditions built into the network** (`conditions: built_in`)

A loss term holds the initial and boundary data approximately, at a weight that has to be chosen. Built in, they hold exactly:

$$
u_\theta(x, t) = g(x, t) + d(x, t)\, N_\theta(x, t)
$$

- **$N_\theta$**: the network's output.
- **$g$**: a function that takes the data's values.
- **$d$**: a function that is zero where data are given, so $N_\theta$ cannot change them.
- **$\tau = (t - t_0)/(t_1 - t_0)$**, **$\xi = (x - x_\text{lo})/(x_\text{hi} - x_\text{lo})$**: time and space scaled to $[0, 1]$.

| Data | $g$ | $d$ |
|---|---|---|
| Initial condition $u_0$ | $u_0(x)$ | $\tau$ |
| Second order in time, with $u_t(x, t_0) = v_0$ | $u_0 + (t - t_0)\, v_0$ | $\tau^2$ |
| Dirichlet values $b$ on both sides, one space dimension | plus $(1 - \xi)(b_\text{lo} - g_\text{lo}) + \xi\,(b_\text{hi} - g_\text{hi})$ | times $4\xi(1 - \xi)$ |
| A Dirichlet value on one side (an inlet) | plus $b_\text{lo} - g_\text{lo}$ | times $\xi$ |

Periodic sides hold through the network's inputs, and $g$ and $d$ stay as they are:

$$
N_\theta(x, t) \;\to\; N_\theta\big(\cos 2\pi\xi,\ \sin 2\pi\xi,\ t\big)
$$

- **Periodic inputs**: the network takes the cosine and the sine of a coordinate in place of the coordinate (Dong and Ni, 2021). Its output and every derivative then agree on the two faces, whatever the weights are.
- **Where**: on every space axis, in any number of space dimensions, when the sides of every field are periodic.

```python
trainer = pde.build_trainer("feedforward", model=small, optimizer="lm", lm=solved,
                            conditions="built_in", **points)
print(trainer.model.built_in)    # {'initial': True, 'sides': [(True, True)]}: what holds exactly, per field
trainer.train_steps(num_steps=25, resample_every=5)
print(f"relative L2 error: {pde.validate(trainer.model)['l2_error']:.1e}")   # about 1e-09
```

```bash
pinnrl-train --pde heat --arch feedforward --conditions built_in
```

1. The loss terms of what is built in are dropped, and their weights with them.
2. What stays in the loss: Neumann sides, and Dirichlet sides of a problem in two or more space dimensions.
3. For a system the Dirichlet sides are decided per field: one field's can be built in while another's stay in the loss. Periodic inputs are shared by every field, so periodic sides are built in only when every field has them.
4. The residual is differentiated by autograd. The compiled engine does not cover $g + d\,N_\theta$ yet.
5. If the initial and boundary data disagree at a corner, the sides hold exactly, the initial line up to that difference, and a warning gives its size.
6. An equation of third order in $x$ takes three conditions there (KdV: $u$ on the left, $u$ and $u_x$ on the right). With only two given, building them in is reported with a warning: in experiment D10 it made KdV 15 to 190 times less accurate.
7. With periodic inputs the initial condition has to be periodic itself: $g = u_0$ is not changed. A warning gives the gap between its two faces when it is not.
8. `model={"periodic": [[column, lo, hi]]}` gives a network periodic inputs by hand, one entry per input column, with the conditions in the loss or built in. `trainer.model.periodic` holds what was set.

On the catalogue's heat problem (a 2 × 24 network, 40 Levenberg–Marquardt steps) the error is 4.2e-05 against 2.1e-04 with the data in the loss (one seed), and a step is cheaper, since the data's rows are gone. In the D10 prototype the same form gains 9 to 40 times on heat under every optimizer tried.

On problems with periodic sides ([experiment D15](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D15_periodic_inputs); `lm`, a 3 × 32 network, the median of three seeds on the catalog and one seed on the public problems):

| Problem | In the loss | Built in | Built in over in the loss |
|---|---|---|---|
| `advection_diffusion` | 5.8e-04 | 7.1e-05 | 0.12 |
| `convection` | 5.6e-04 | 1.1e-04 | 0.19 |
| `shallow_water_linear` | 3.2e-02 | 6.1e-04 | 0.019 |
| `stokes_2d` | 1.3e-02 | 3.0e-01 | 23 |
| Allen–Cahn (public, 700 steps) | 1.1e-02 | 7.0e-04 | 0.066 |
| Convection at speed 40 (public, 300 steps) | 8.9e-05 | 1.1e-02 | 118 |
| Reaction (public, 400 steps) | 2.9e-03 | 6.0e-04 | 0.21 |

- **Built in wins on five and loses badly on two.** The two losses come with the built-in start: with the start built in and the sides in the loss those two problems are at 0.33 and 0.56. Why was not examined.
- **So on a new problem, compare the two on a short run.** `conditions="loss"` stays the default.

## Python

`PDETrainer` is the only training loop. The CLI, the dashboard, the notebooks and the benchmarks all use it.

<!-- doctest: skip -->
```python
from pinnrl.training import PDETrainer

trainer = PDETrainer(model, pde, config=config, device=device)

# Epoch-based, with validation, early stopping, the LR schedule and run files:
history = trainer.train(num_epochs=2000, experiment_dir="runs/my_run")

# Step-based, for studies: fixed steps or a time budget, no I/O
out = trainer.train_steps(num_steps=5000, resample_every=100)
print(out["steps"], out["train_time_s"], out["loss"][-1])
```

The two loops apply exactly the same update:

| | `train` | `train_steps` |
|---|---|---|
| Unit | epochs | steps, or a time budget (`time_budget_s`) |
| Validation, early stopping, schedule, warm-up | yes | no |
| Run files | yes, with `experiment_dir` | no |
| Sampler | the configured one | the configured one, or `sample_fn(model, progress) -> (x, t)` |
| Evaluation along the way | every `validation_frequency` epochs | `checkpoints` and `on_checkpoint` |

- Each `train()` call plans its own schedule: the learning rate restarts from `training.learning_rate`, and the cosine period and the `adam_lbfgs` switch epoch follow that call's `num_epochs`.
- `trainer.history` holds per-epoch entries, including `loss_weights` when adaptive weighting is on.

### Time-marching

A network trained on the whole time span at once can settle on a wrong solution with a small residual: a trivial solution close to the initial condition, or a smoothed-out sharp transition. `train_windows` trains on a growing time window $[t_0, c_k]$ instead, where the last cutoff $c_k$ is the end of the time domain.

<!-- doctest: skip -->
```python
cutoffs = [2.5, 5.0, 10.0]                         # the last one is the end of the time domain
out = trainer.train_windows(cutoffs, steps_per_window=4000, resample_every=50, lbfgs_steps=500)
```

1. For each cutoff, it sets `pde.time_cutoff`, which restricts the collocation samplers, the observations and the sensor records to the window.
2. It trains `steps_per_window` steps. The network and the identified unknowns carry over to the next window.
3. After the last window it resets `pde.time_cutoff`.
4. With `lbfgs_steps > 0` it finishes with that many L-BFGS steps on the whole span.

Experiment [H04](benchmarks.md) measures what it buys on the systems where one-shot training fails.

### Marching in windows

`march` solves a problem window by window in time, each window with a new network:

$$
u_k(x, t) = u_{k-1}(x, t_k) + \frac{t - t_k}{t_{k+1} - t_k}\, N_k(x, t), \qquad t \in [t_k, t_{k+1}]
$$

- **$t_0 < \dots < t_K$**: the edges of the windows.
- **$N_k$**: the network of window $k$, trained by `lm` on the residual and boundary rows of that window alone.
- **$u_{k-1}(x, t_k)$**: what the window before hands over, its solution at its last time. It is built into the output (`conditions="built_in"`), so the start of a window holds exactly and is not a term of the loss. Window 0 starts from the problem's initial condition.
- **The hand-over in one space dimension**: a cubic spline through $u_{k-1}(\cdot, t_k)$ on `nodes` points, so a window costs the same whatever its number.

```python
import math

import torch

from pinnrl import CustomPDE

front = CustomPDE(
    "u_t - u_xx - u*(1 - u)*(u - a)",
    domain={"x": (0.0, 60.0), "t": (0.0, 40.0)},
    parameters={"a": 0.25, "x0": 20.0, "c": 0.5 / math.sqrt(2)},
    initial_condition="1/(1 + exp((x - x0)/sqrt(2)))",
    boundary_conditions={"dirichlet": {"type": "exact"}},
    exact_solution="1/(1 + exp((x - x0 - c*t)/sqrt(2)))",
    name="Nagumo front",
)
solution = front.march(windows=4, steps=25, model={"hidden_dims": [16, 16]}, points=500, say=print)

print(solution.edges)                                        # [0.0, 10.0, 20.0, 30.0, 40.0]
print([f"{row['error']:.1e}" for row in solution.history])   # the error in each window
print(f"{front.validate(solution)['l2_error']:.1e}")         # the error over the whole time domain
print(solution(torch.tensor([[25.0, 10.0], [25.0, 30.0]])))  # the field at two points (x, t)
```

| Argument | Meaning | Default |
|---|---|---|
| `windows` | The number of equal windows, or the edges `[t_0, ..., t_K]` | |
| `steps` | Levenberg–Marquardt steps per window | |
| `model` | The network of a window, as in `build_trainer(model=...)` | 3 × 32 `tanh` |
| `points` | Residual points per step, drawn again every 5 steps; a quarter as many on the boundary | 2000 |
| `nodes` | Nodes of the hand-over spline | 4001 |
| `seed`, `say` | The random seed; a function called with one line of text per window | 0, silent |

What it returns, a `Marched`:

- **`solution(points)`**: the field at points `(x, t)`, each point sent to its window. It stands where a network does: `pde.validate(solution)` and `pde.compute_residual(solution, x, t)` work.
- **`solution.edges`, `solution.models`, `solution.problems`**: the edges, and the network and the problem of each window. `error_fit(solution.problems[k], solution.models[k])` measures window $k$.
- **`solution.history`**: per window its `loss` at the last step, its `seconds`, and its `error` against the exact solution where the problem has one.

When to use it, from experiment [D11](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D11_excitable_media):

1. **On a travelling pulse one network fails and marching follows it.** One 3 × 32 network over the whole domain of the Hodgkin–Huxley cable equation has an error of 0.97; nine windows of 150 steps give the potential to 0.1 to 0.3 % (three seeds).
2. **A window must be trained to the end.** Its error is the start of every window after it. At 40 steps a window the FitzHugh–Nagumo pulse dies; at 150 it lives. `march` does not test for this: look at `history`.
3. **Where one network works, do not march.** On the Nagumo front one network reaches 1.5e-04 and ten windows 3.8e-03.
4. **It is not a faster solver.** The classical reference for the cable takes about 1 s and the march about 20 minutes.

Limits, each raised as an error with its reason:

- **Forward problems of first order in time** on a `CustomPDE` with an initial condition. No trainable parameters, records or parametric axes.
- **One space dimension**: no derivative of order four or more in $x$ (the spline's fourth derivative is zero). On $u_t + u_{xxx} = 0$ marching ran and did not help.
- **Two or more space dimensions**: there is no spline. A window takes the network before it as its start, so a window costs more the later it is (2.7 times from the first to the fourth on the heat equation in 2-D).

`train_windows` above is another method: one network on a growing time span. The parts of `march` are published: windows in time (Wight and Zhao, 2020; Krishnapriyan et al., 2021; Penwarden et al., 2023), the start of a window built into the network (Roy and Castonguay, 2024), and the same recipe with random-feature networks for stiff ordinary differential equations (Fabiani et al., 2022, arXiv 2203.05337).

### Restarts

A network that identifies an unknown function from sensor records can fail in ways the loss curve does not show. `pinnrl.training.train_with_restarts` retrains from a new seed until the fit passes a test it can run without knowing the truth:

$$
\chi^2 = \sum_{k} \left(\frac{H_k[u_\theta] - y_k}{\sigma_k}\right)^2 \le \chi^2_{\text{level}}(n)
$$

- **$y_k$, $\sigma_k$**: a sensor record and its noise standard deviation.
- **$H_k[u_\theta]$**: what the sensor would read on the trained network.
- **$\chi^2_{\text{level}}(n)$**: the `level` quantile of the chi-square distribution for $n$ records.

Steps:

1. Seed, build a trainer with `make_trainer(seed)`, and run `train(trainer)`.
2. Compute the sensor misfit with `pde.sensor_misfit(trainer.model, level)`.
3. If it passes, stop. Otherwise start again from `seed + 1`.
4. After `attempts` runs, return the run with the lowest $\chi^2$; `result.accepted` says whether it passed.

| Argument | Default | Meaning |
|---|---|---|
| `attempts` | 3 | The most runs to train |
| `level` | 0.999 | The chi-square quantile a run must stay under |
| `seed` | 0 | The first seed; attempt $k$ uses `seed + k` |

In J06, 22 of 36 runs collapsed to a constant fouling or stuck at a bound. In J07b, one closure in three left the basin its start had put it in. The misfit test caught every one of those failures. See [Process twins](process_twins.md).

### Reloading a run

To reload a finished CLI or dashboard run:

<!-- doctest: skip -->
```python
from pinnrl.training.train import load_run

pde, model, config = load_run("runs/20261023_120000_Burgers Equation_fourier_no_rl")
print(pde.validate(model)["l2_error"])
```

## Measuring the error without the exact solution

A small residual does not say how large the error is. `error_map` measures the error itself, by a coarse classical solve:

$$
e = u_\theta - u, \qquad \mathcal{L}\, e = r, \qquad \mathcal{L} = \sum_a c_a(x, t)\, \partial^a, \quad c_a = \frac{\partial f}{\partial(\partial^a u)}\bigg|_{u_\theta}
$$

- **$e$**: the error of the network $u_\theta$ against the unknown solution $u$.
- **$r$**: the residual of $u_\theta$ in the equation $f = 0$, exact by automatic differentiation.
- **$\mathcal{L}$**: the equation linearized about $u_\theta$. Its coefficients $c_a$ are the derivatives of the formula $f$ with respect to each derivative of $u$ it uses, taken at the network. No code per equation.
- **The data of $e$**: $u_\theta$ minus the given values on the initial line and the sides. On periodic sides, the network's own jump from one end to the other.
- **The solve**: second-order finite differences on $n \times n$ cells, the trapezoid rule in time, one sparse system. It is linear even when the equation is not.
- **The check**: the same solve on $n/2$ cells. `spread` is the difference of the two over the size of the error; the map is `trusted` under 0.5.
- **Measured again**: the corrected field $u_\theta - e$ is put back into the equation, with the differences of $e$ the solve used, and measured the same way. `again` is the size of that second error over the first: zero for a linear equation, of second order in the error for a nonlinear one.

```python
from pinnrl.analysis import error_map

trainer = pde.build_trainer("feedforward", model=small, optimizer="lm", **points)
trainer.train_steps(num_steps=15, resample_every=5)
measured = error_map(pde, trainer.model, n=64)
print(f"measured {measured.relative_error:.1e}, spread {measured.spread:.2f}, trusted {measured.trusted}")
print(f"true     {pde.validate(trainer.model)['l2_error']:.1e}")   # the heat problem has an exact solution
```

1. `measured.error` is the map on the nodes, one array per field (time first); `measured.corrected` is the network with it taken off.
2. Measured against the true error on problems that have an exact solution (3 × 32 networks at several stages of training): within 1 % on heat, with the data in the loss or built in, on a pair of coupled reaction–diffusion equations and on advection–diffusion with periodic sides, at $n = 64$; within 6 % on a travelling Burgers front at $n = 128$. At $n = 64$ the front is not resolved, and `trusted` is `False`.
3. It takes about 2 s at $n = 64$ and 6 to 9 s at $n = 128$ on one core, both grids included.
4. For a nonlinear equation the measurement is of first order in the error: exact in the limit of a small error, an order of magnitude when the error is large. `measured.again` says which: on a travelling Burgers front it is about 1.5 times the relative error, and on a Nagumo front that one network had not yet found (true error 0.44, measured 1.0, `spread` 0.06) it is 0.33. `trusted` does not use it (`again=False` skips it; it adds about half of the time). The rule `spread < 0.5 and again < 0.1` was stated and then tested on 144 maps of four nonlinear problems ([D13](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D13_verify_surrogates)): it removed all 34 false trusts, every one on the Nagumo front, and refused 33 of the 77 maps that were right, most of them on the porous-medium equation, where `again` reads 0.14 to 0.27 with the map within 9 %. So read `again` yourself: every false trust of that test had it at 0.33 or more, and 73 of the 77 good maps under 0.3.
5. It covers problems in one space dimension and time, of first order in time and up to second order in space, any number of fields, with an initial condition and, per field, Dirichlet values on both sides or periodic sides. Others raise `NotImplementedError`.
6. Not for a table or a spline. The map takes the residual at its nodes, and the residual of a spline by differentiation is far larger than its error in value. On tables of the exact solution by cubic splines (true error 6e-10 to 2e-07) it read 24 to 41,000 times too high, with `spread` at 0 where the grid shares the table's nodes; on bilinear tables 150 to 14,000 times, with `measured.jumps` at 1.00 ([D13](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D13_verify_surrogates), the addendum of case 7). `error_fit` was right in size on all eight.
6. The defect equation solved by finite differences after training is in Krasowski et al., *Building Trust in PINNs: Error Estimation through Finite Difference Methods* (2026, [arXiv:2603.15526](https://arxiv.org/abs/2603.15526)), for linear equations with the data built in. Here the equation is linearized about the network, so nonlinear equations and systems are covered, the data's misfit enters as data, and a second grid checks the result.

**Without a grid** (`error_fit`)

The same equation, solved by least squares in a basis of random features in place of a grid:

$$
u = u_\theta + \sum_k c_k \phi_k, \qquad c = \arg\min_c \lVert r + J c \rVert^2, \qquad e = -\sum_k c_k \phi_k, \qquad \text{left} = \frac{\lVert r' + J' c \rVert}{\lVert r' \rVert}
$$

- **$\phi_k$**: $\tanh(w_k \cdot s + b_k)$, with $s$ the point scaled to $[-1, 1]$ in each direction and $w_k$, $b_k$ drawn once, uniform in $[-\text{scale}, \text{scale}]$. 800 of them by default.
- **$r$**: the rows of the loss at the network: the equation's residual and the misfit on the boundary, the initial line and the observations.
- **$J$**: $\partial r / \partial c$ at $c = 0$: the equation linearized about the network, applied to each feature, with the same conditions. No code per equation.
- **`left`**: the share of the rows the correction leaves, on rows $r'$, $J'$ it was not fitted to. It is about the share of the error that is missed.
- **scale**: 1, 2 and 4 are tried and the one with the smallest `left` is kept.

Three additions: for a network with a front, for an equation that hardly determines its error, and for a measurement that is wrong:

$$
\phi_k = \tanh\big(w_k \cdot s + v_k \cdot u_\theta(s) + b_k\big), \qquad \text{moved} = \frac{\lVert e - e' \rVert}{\lVert e \rVert}, \qquad \text{again} = \frac{\lVert e_2 \rVert}{\lVert e \rVert}
$$

- **Features of the output**: when the first fit leaves more than 0.1 of the rows (`left`), a second one lets half of the features take the network's output too ($v_k$ drawn as $w_k$), with half as many features again and on twice the points. The error of a front that is out of place by $\delta$ is $\delta\,u_x$: thin in $s$, smooth in $(s, u_\theta)$.
- **$e'$**: the measured error with the ten times weakest directions of the solve dropped (singular values under $10^{-9}$ of the largest in place of $10^{-10}$).
- **`moved`**: the share of $e$ that hangs on those directions. Large where a big error costs little residual, as the place of a soliton does.
- **$e_2$**: the measured error of $u_\theta - e$, the network with its measured error taken off, by the same solve on other points with other features. Were $e$ exact it would be zero.
- **`again`**: about the share of $e$ that is wrong, whatever the cause: features too coarse, or an error too large for the linearized equation.
- **`jumps`**: a check of the model, not of the fit. Along straight lines across the domain, the share of a derivative's change that the integral of the next derivative does not account for. Zero for a smooth model; about 1 for a ReLU network in an equation of second order, whose residual by automatic differentiation is not the function's.
- **`trusted`**: `again`, `moved` and `jumps` are all under 0.1.

```python
from pinnrl.analysis import error_fit

fit = error_fit(pde, trainer.model)
print(f"measured {fit.relative_error:.1e}, again {fit.again:.0e}, trusted {fit.trusted}")   # the same size as the map's
```

1. `fit.error` is the error on `fit.points`; `fit.at(points)` gives it anywhere and `fit.corrected(points)` is the network with it taken off.
2. Measured on the 29 catalog problems that have an exact solution (3 × 32, 50 steps of `lm`, three seeds, errors from 4e-06 to 0.3; the fits of [experiment D11](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D11_excitable_media), finding 7): 62 of the 87 fits are trusted, the size within 1.4 % of the true error and the field within 10 %.

    - **Trusted on every seed**: 20 problems. One and two space dimensions, steady problems, second order in time, systems of two fields, and three fronts that need the features of the output (`burgers_travelling_wave`, `sine_gordon`, `hjb_linear_quadratic`).
    - **The fourth-order beam**: trusted on two seeds of three (`moved` 0.24 on the third).
    - **A network trained by Adam in float32** at an error of 3 % is trusted too.
3. The other 8 problems are refused on every seed:

    | Why | Problems | `again` | `moved` | Measured over true error |
    |---|---|---|---|---|
    | The place of a soliton costs little residual | `kdv_soliton`, `kdv_two_parameter` | 2.2 to 3.0 | 0.16 to 0.39 | 1.8 to 2.5 |
    | A front the features do not resolve | `porous_medium` | 0.41 | 0.07 to 0.12 | 0.84 to 0.89 |
    | Three or more space dimensions | `heat_3d`, `poisson_4d`, `heat_5d` | 0.15 to 0.66 | 0 | 0.43 to 0.96 |
    | A pressure fixed up to a constant | `stokes_2d` | 0.22 to 3.6 | 0.07 to 1.0 | 14 to 46 |
    | A network still at its start (error 1.0) | `logistic` | 0.50 | 0.03 to 0.12 | 1.0, with the field wrong |

    `left` alone would pass the KdV soliton: it reads 0.04 to 0.08 there.
4. The first fit takes 2 to 10 s on one core; the second, made only when the first leaves more than 0.1 of the rows, 3 to 6 times as long (`output_features=False` skips it). It covers every problem the least-squares optimizers accept, with the data in the loss or built in; the equation's own trainable parameters are held fixed.
5. For a nonlinear equation both `error_fit` and `error_map` are of first order in the error: at an error of order 1 the measurement says that it is large, not how large. `again` is the check for that.
6. The rule was fixed before its test, on models this package did not train ([experiment D13](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/experiments/D13_verify_surrogates), case 7): 205 measurements of networks with six activations, three of them with kinks, fitted to the solutions of seven problems. None is trusted while more than 25 % off, and the worst trusted one is 5 % off.

    | 205 measurements | `left` and `moved` under 0.1 (the rule until 2026-12-11) | `again`, `moved` and `jumps` under 0.1 |
    |---|---|---|
    | Trusted, within 10 % | 149 | 111 |
    | Trusted, 10 to 25 % off | 14 | 0 |
    | Trusted, more than 25 % off | 27 | 0 |
    | Refused, though within 10 % | 3 | 41 |
    | Refused, more than 10 % off | 12 | 53 |

    On the smooth networks (softplus, SiLU) 68 of 72 are trusted, and the four refused are 11 to 15 % off.
7. What the rule costs, and what it does not cover:

    | Where | What happens |
    |---|---|
    | A model with kinks (ReLU, a bilinear table) in an equation of second order | Refused by `jumps`, also when the size happens to be right: 26 of the 41 |
    | ELU networks | 9 sizes within 10 % refused: `again` reads 0.11 to 0.41, the field being off by 7 to 26 % |
    | A pulse at an error under 1e-3 | 6 of the 12 windows of experiment D11 at 150 steps are refused, 5 of them with the size within 4 % |
    | Some single-precision models | `moved` reads exactly 0: rounding leaves no singular value under the cut, so that check is off |
    | Not tested | Models from another package or group, operator networks, more than one seed of case 7 |

    `error_map` was tested with the same additions and failed (one false trust), so its `trusted` is still `spread < 0.5`.
8. The method is of a published kind. Measuring a network's error from its residual: Ainsworth and Dong (2021, *SIAM J. Sci. Comput.* 43), by a second network for the error; Hillebrecht and Unger (2022, [arXiv:2210.03426](https://arxiv.org/abs/2210.03426)), as a certified bound. A second network trained on the error equation is the correction step of multi-stage networks (Wang and Lai, 2024, *J. Comput. Phys.* 504) and of multi-level networks (Aldirany et al., 2024, *Comput. Methods Appl. Mech. Engrg.* 419); a linear solve over random features is the random feature method (Chen et al., 2022, *J. Mach. Learn.* 1). Features of the network's output appear, as local functions, in the correctors of Dang, Wang and Jiang (2024, [arXiv:2408.17225](https://arxiv.org/abs/2408.17225)) and of Weng, Mao and Shen (2025, [arXiv:2502.17203](https://arxiv.org/abs/2502.17203)). `moved` is the quantity of the quasi-optimality rule for choosing a truncation (Bauer and Reiß, [arXiv:0710.1045](https://arxiv.org/abs/0710.1045)). Here they are one solve, used as a measurement, with `left` and `moved` deciding whether to believe it.

## Choosing settings

1. Start with `feedforward` or `fourier`, Adam at 1e-3, and uniform sampling.
2. Change one thing at a time.
3. Watch each loss term, not only the total. Badly scaled terms are the most common silent failure: the boundary or initial loss stalls while the residual drops.
4. If that happens, try `--adaptive-weights lrw`, or raise `loss_weights.boundary` and `loss_weights.initial`.
5. On smooth problems, try `adam_lbfgs`. It usually improves the last digit. It rarely rescues a run that Adam got wrong.
   For a small network and an error below 1e-5, use `lm` or `filter`: they reach in a minute what Adam then L-BFGS do not reach at all.
   With `lm` on a unit-box domain, add `normalize=True`: 2.6 times lower error on average ([where it helps](#options-and-defaults)).
6. On problems with sharp features, compare `residual_based` against `uniform` at the same budget (see [Benchmarks](benchmarks.md)). Do not assume it helps.
7. For an inverse run, set `weight_decay=0` and `gradient_clipping=0` first (see [Inverse problems](inverse_problems.md#regularisation-defaults-for-inverse-runs)).
