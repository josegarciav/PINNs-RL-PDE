# Experiment backlog

100 experiments for `pinnrl`, grouped into ten tracks of ten and ranked by
priority. Pick from the top; when you start one, create its folder (see
[README.md](README.md)) and change its status here.

## Priority levels

| Level | Meaning |
|---|---|
| **P0** | Correctness or baseline. Later results are not trustworthy until it is done. |
| **P1** | Core research claim: the sampling benchmark paper, or inverse problems toward the plant twin. |
| **P2** | Breadth: fills in the picture, informs defaults. |
| **P3** | Exploratory: worth a timeboxed look once P0–P1 are in hand. |

Status values: `todo`, `in progress`, `done`, `dropped` (say why).

## Default protocol

Unless an experiment says otherwise:

- **Seeds:** 5 for P0/P1 claims, 3 for P2/P3. Pair seeds across arms.
- **Budget:** fix the number of residual evaluations, *including* the extra
  evaluations a method spends on its own (RAD candidate pools, bandit probes).
  Report wall-clock time alongside.
- **Error metric:** relative L2 against a reference on a fixed held-out grid:
  the analytical `exact_solution`, `pinnrl.benchmarks.reference`, or
  `pinnrl.benchmarks.fdm`. Also report max error and final residual.
- **Reporting:** median and IQR across seeds; Wilcoxon signed-rank test for
  paired comparisons. Keep the config and the seed list with the result.

## Run first

The shortest path to results you can trust and publish:

1. ~~**A01**, **A08**, **A09**, **H08**~~ — done: the physics they audited is fixed and
   pinned by `tests/unit_tests/test_physics_consistency.py`
2. **A05** seed-variance baseline (sets the seed count for everything else)
3. **I01** profiling (tells you what a budget costs)
4. **A02** PDE × architecture baseline matrix
5. ~~**B01** main sampling benchmark and **B06** budget fairness~~ — done: `B01_sampling_equal_compute/`
6. **D01** optimizer baseline
7. **H01**, **H03** the known failure modes the sampling paper must address
8. **K32** verified reference solvers, then the inverse-modelling baselines: **F01** with **K01**, **K11**
   (identifiability), **K39** (likelihood weighting) and **K05** (disturbance response)
9. **J01** evaporator reference simulator

---

## A. Correctness and baselines

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| A01 | P0 | Exact-solution audit | Do the configured analytical solutions actually satisfy their PDE, IC and BC? | For each `pde_configs` entry, evaluate the residual, IC error and BC error of `exact_solution` with autograd on a dense grid. Flag anything above 1e-4. Cahn–Hilliard "spinodal", Black–Scholes and pendulum first. | done — found 7 of 10 configs inconsistent; fixed, guarded by `tests/unit_tests/test_physics_consistency.py` |
| A02 | P0 | PDE × architecture baseline matrix | Which of the 10 PDE configs × 7 architectures train at all under default settings? | Fixed budget, 3 seeds. Table of rel. L2 per cell, plus a pass/fail cut at rel. L2 < 0.1. This is the reference table for every later comparison. | todo |
| A03 | P0 | PINN vs FDM on heat and wave | How far is a PINN from a classical solver at matched wall-clock time? | `pinnrl-benchmark fdm` vs the PINN at 3 time budgets. Rel. L2 vs time curve. | todo |
| A04 | P0 | Reference-solver convergence | Are the Burgers (Cole–Hopf) and Allen–Cahn (spectral) references accurate enough to grade PINNs? | Grid/quadrature refinement study for `benchmarks/reference.py`. Compare against the published Raissi et al. Burgers data. Target reference error below 1e-5. | todo |
| A05 | P0 | Seed-variance baseline | How many seeds are needed to detect a 2× error difference? | 20 seeds of the default heat and Burgers configs. Spread of rel. L2, and a power analysis that fixes the seed count for later experiments. | todo |
| A06 | P0 | Determinism and device drift | Does the same seed give the same result, and how much do CPU and MPS differ? | Repeat runs on CPU and MPS with fixed seeds. Max deviation of loss curves and final error. | todo |
| A07 | P1 | Early-stopping validity | Does validation loss (what early stopping watches) track true rel. L2? | Log both every N epochs across A02 runs. Rank correlation, and how often early stopping picks a worse model than the final one. | todo |
| A08 | P0 | Boundary/IC point audit | Do non-heat PDEs need more than the fixed 100-point boundary and IC grids that `PDEBase.compute_loss` uses? | Only `HeatEquation` reads `num_boundary_points`/`num_initial_points`. Sweep 25–2000 boundary/IC points on Burgers, wave and Allen–Cahn. Rel. L2 vs point count. | done — every PDE now honours `num_boundary_points`/`num_initial_points`; the sweep itself is still open |
| A09 | P0 | Periodic BC audit | Is periodicity enforced for non-heat PDEs? | The base `"periodic"` BC fits `sin(2πx)` instead of enforcing `u(x_min) = u(x_max)`. Measure the periodicity gap on convection, then compare against a true periodic penalty or a periodic feature embedding. | done — `periodic` now matches u and u_x on opposite faces (tested) |
| A10 | P1 | Float32 vs float64 floor | Is the achievable error limited by precision? | Rerun the best A02 cells in float64. Lowest rel. L2 reached and the cost ratio. | todo |

## B. Collocation sampling benchmark (paper core)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| B01 | P0 | Main sampling benchmark | Uniform vs stratified vs RAD vs RL bandit at equal budget. | `pinnrl-benchmark sampling` on Burgers and Allen–Cahn (`x2_cos`), 10 seeds, 15k steps each (equal training points), plus a uniform-every-100-steps control. Rel. L2 vs `benchmarks.reference`. See `B01_sampling_equal_compute/`. | done |
| B02 | P1 | All 1-D PDEs | Does B01's ranking hold on heat, wave, convection, KdV and Cahn–Hilliard? | Same protocol on heat, convection, wave and the KdV soliton (closed forms), 5 seeds: no sampler differs significantly from uniform on smooth problems. Cahn–Hilliard needs a reference. See `B02_more_pdes/`. | done |
| B03 | P1 | RAD `k`, `c` grid | Which RAD hyperparameters work, and are they PDE-dependent? | k ∈ {0.5, 1, 2, 4} × c ∈ {0, 0.5, 1, 2} on Burgers and Allen–Cahn, 3 seeds: on Burgers the good cells lie on c ≈ k/2 and c = 0 with large k is 3× worse than uniform; on Allen–Cahn nothing matters. See `B03_rad_grid/`. | done |
| B04 | P1 | Resampling frequency | How often should points be resampled? | Every 1/10/100/1000 steps or never, uniform and RAD, Burgers and Allen–Cahn: cadence is the main effect on Burgers (3×); RAD's best cadence is 10. See `B04_resampling_frequency/`. | done |
| B05 | P1 | RAD candidate-pool size | Accuracy vs cost of `pool_factor`. | pool_factor ∈ {2, 4, 8, 16}, charged to the budget. Pareto front of error vs evaluations. | todo |
| B06 | P0 | Budget fairness | Do adaptive methods still win when their extra residual evaluations count against the budget? | From the B01 run: compare at equal steps and at equal total residual evaluations (overhead counted, from per-checkpoint accounting). Report both rankings. | done (with B01) |
| B07 | P2 | Quasi-random sequences | Do Sobol/Halton beat LHS and jittered grids? | Bring `scipy.stats.qmc` from `sampling_techniques.ipynb` into a sampler. Compare on heat and Burgers. | todo |
| B08 | P2 | Collocation-count scaling | Error vs number of points for each strategy. | N ∈ {250, 500, 1k, 2k, 5k}, uniform and RAD: Burgers error ∝ N^−1/3 for both, Allen–Cahn flat; cost linear in N. See `B08_point_count/`. | done |
| B09 | P2 | Causal weighting vs RAD | Does respecting causality (Wang et al. 2022) matter more than residual focus? | Causal residual weighting vs RAD vs both, on Allen–Cahn and KdV. | todo |
| B10 | P2 | Sampling in 2-D | Does the adaptive-sampling advantage grow with dimension? | heat_2d with uniform/stratified/RAD at matched budget. Compare the gap against the 1-D gap. | todo |

## C. RL bandit sampler (experimental)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| C01 | P1 | Bandit vs RAD, cost-adjusted | Is the bandit worth its probe cost compared with RAD? | Subset of B01/B06 with the bandit's probes charged to the budget. The deciding experiment for whether `--rl` stays. | todo |
| C02 | P1 | Cell resolution | How fine should the action grid be? | n_x × n_t ∈ {4×2, 8×4, 16×8, 32×16} on Burgers. Error and policy entropy over training. | todo |
| C03 | P1 | Policy fraction | How much of each batch should the policy control? | policy_fraction ∈ {0.25, 0.5, 0.75, 1.0}. Error, and coverage of the cells the policy starves. | todo |
| C04 | P2 | Temperature and ε schedule | Exploration settings. | temperature ∈ {0.1, 0.5, 1, 2} × ε decay ∈ {0.99, 0.998, 0.9995}. | todo |
| C05 | P2 | Does context help? | Do the state features (log residual stats, progress) improve on a context-free bandit? | Full state vs progress only vs constant state. | todo |
| C06 | P2 | Reward definition | Which reward drives the most useful sampling? | Relative mean \|r\| (current) vs \|r\|² vs loss decrease after training on the cell. | todo |
| C07 | P2 | Classical bandits | Does the DQN beat UCB1, Thompson sampling or EXP3 over the same cells? | Drop-in replacements for the agent with the same probe budget. | todo |
| C08 | P2 | Probe budget | Trade-off between probe_cells and probe_points. | Grid at a fixed total of probe evaluations. | todo |
| C09 | P3 | Policy-gradient sampler | PPO over continuous point placement (roadmap v0.4). | Gaussian-mixture policy over (x, t), reward = residual. Compare against C01. | todo |
| C10 | P3 | Transfer across PDEs | Does a pretrained bandit help on a nearby problem? | Train on Burgers ν=0.01, reuse on ν=0.005 and on Allen–Cahn. Steps to reach the same error. | todo |

## D. Optimization and loss balancing

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| D01 | P0 | Optimizer baseline | Adam vs L-BFGS vs Adam→L-BFGS. | Heat, Burgers, Allen–Cahn at 120 s wall-clock, 3 seeds, and F01's floor cell: L-BFGS reaches 2e-4 on heat vs Adam's 1e-3, 2–3× better on Burgers, halves Allen–Cahn; **the 2 % floor of F01–F09 was the network's weight decay and gradient clipping** (0.4 % / 0.2 % without them). See `D01_optimizer_baseline/`. | done |
| D02 | P1 | Adam→L-BFGS switch point | When should the switch happen? | r ∈ {0.3, 0.5, 0.7, 0.9} at matched wall-clock (with D01): any r reaches L-BFGS's accuracy on heat; r = 0.9 best on Burgers, early switches diverged in 3 of 6 runs (a safeguard is needed). See `D01_optimizer_baseline/`. | done |
| D03 | P1 | Adaptive loss weights | Does LRW or RBW beat tuned static weights? | Off vs lrw vs rbw on 5 PDEs. Error, plus weight trajectories. | todo |
| D04 | P1 | Static weight sensitivity | How sensitive is accuracy to the boundary and initial weights? | Boundary and initial weights ∈ {1, 10, 100}, 3×3 grid per PDE. | todo |
| D05 | P2 | Loss function under noise | MSE vs MAE vs Huber with clean and noisy observations. | Inverse heat with noise σ ∈ {0, 0.05, 0.2}, plus 5% outliers. Parameter error. | todo |
| D06 | P2 | LR schedule | Cosine vs reduce-on-plateau vs constant, and the LR value. | LR ∈ {1e-4, 1e-3, 5e-3, 1e-2} × 3 schedules. | todo |
| D07 | P2 | Gradient clipping | Does clipping help or hurt? | clip ∈ {0, 1, 10} on Burgers and KdV. | todo |
| D08 | P2 | Mini-batch vs full batch | Is stochasticity a useful regulariser for Adam? | batch_size ∈ {256, 1024, full}. | todo |
| D09 | P2 | Hard vs soft constraints | Exact IC/BC by output transform, `u = g + d(x,t)·N`, vs penalty terms. | Heat, wave, Burgers. Error, and the convergence speed of residual loss. | todo |
| D10 | P0 | A least-squares optimizer | How far below Adam and L-BFGS does an optimizer that uses the sum of squares get per second on one core, and which further ideas add to it? | Levenberg–Marquardt and seven variants vs Adam, L-BFGS and their sequence on heat, Burgers, KdV; 60 s and 180 s, 3 seeds, one core. LM: 6e-7 on heat and 6e-6 on KdV at 60 s (120× and 220× below Adam→L-BFGS), 3× on Burgers. **An extended Kalman filter over a stream of fresh rows is ahead of LM on all three at 180 s** (Burgers 2e-5 vs 1.3e-3, heat 1.5e-9, KdV 1e-7), slower in the first minute, and diverges without a covariance cap and a step check. The last layer solved reaches 5e-9 on heat. Dropped: damping as an ODE step, block Kaczmarz, continuation in the viscosity, multipliers. See `D10_least_squares_optimizer/` (`PLAN.md`). Stage 2b: 20 s of LM before the filter removes its slow start at no loss; a covariance per layer holds on heat and KdV (4e-9) and loses 20× on Burgers; a covariance per neuron fails. At 12,737 weights the per-layer filter is too slow, and a low-rank information form (64 directions) keeps level with LM but loses the full filter's late lead. Forgetting 0.95 in place of 0.995 removes the filter's slow start on heat and KdV (280× and 55× below LM at 30 s); Burgers prefers 0.995 late; a memory growing with the stream (max(20, k/25) batches) gets both: 150×, 17×, 12× below LM at 180 s. **Against self-scaled Broyden the result is mixed.** Its best form has little or no Adam first. Against that, the filter leads until 68 s on heat and 37 s on KdV, and on Burgers throughout on the same loss (5e-5 vs 7e-4). The filter 30 s then SSBroyden is best on heat (9e-11) and fails on KdV and Burgers: the filter's network has about twice the Jacobian rank, and the last error sits where no second method moves it. **On Allen–Cahn the filter is ahead at every reading** (250× at 20 s, 2.3× at 180 s: 3.3e-6 vs 9.1e-6 on the same loss) and never lands on a wrong solution, where Broyden does on up to 2 of 3 seeds. At ν = 0.003/π every method fails on uniform points (above 3e-2): the front is 8× narrower than the point spacing. The filter breaks down there from covariance windup; a step limit on the change in u stops the sudden breakdown (level at full speed on heat, Burgers, KdV; 4× worse on Allen–Cahn) and it stops near 0.2. LM on points redrawn from the residual every 5 steps fits the front to 1.1e-3, 50× below uniform points. **Residual points belong to the baseline:** self-scaled Broyden with them is 30× better on Burgers (2.3e-5) and takes the filter's lead; the filter with the step limit and residual rows wins it back from 30 s (1.5–3×, level after 120 s). **The filter choosing its rows** (from 4× as many, by residual × uncertainty, a pivoted Cholesky of JPJᵀ + I) needs neither: Burgers 8.9e-6, 1.4–6× below the best baseline from 30 s; Allen–Cahn ahead of every baseline; no breakdown on the sharp front (0.32); KdV 3× worse; 1.75× per step. By steps (one seed): the residual gives the accuracy, the uncertainty stops the windup; with the initial and boundary data built into the network as well the filter fits the sharp front (8.3e-4) and gains 9× on heat, but KdV is 15–190× worse with that network under the filter and Broyden. sin activation and weight averaging dropped. Next: the timed runs with the data built in, against the baselines with the same network; why KdV fails with it; a cheaper choice of rows; size; a SOAP baseline. | stage 2b in progress |

## E. Architectures

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| E01 | P1 | Parameter-matched comparison | Which architecture wins at roughly 100k parameters? | All 7 architectures on 5 PDEs, widths tuned to equal parameter count. | todo |
| E02 | P1 | SIREN ω₀ | Sensitivity to the frequency hyperparameter. | ω₀ ∈ {1, 5, 10, 30} on wave and KdV. | todo |
| E03 | P1 | Fourier-feature scale | Spectral bias vs noise as the scale grows. | scale ∈ {1, 2, 4, 10} × mapping_size ∈ {64, 256, 512} on heat and convection. | todo |
| E04 | P2 | Depth vs width | At a fixed parameter count, is deeper or wider better? | FeedForward and ResNet, 3 depth/width splits. | todo |
| E05 | P2 | Activation for high-order PDEs | tanh vs gelu vs silu vs sin for 3rd- and 4th-order derivatives. | KdV and Cahn–Hilliard. | todo |
| E06 | P2 | Layer norm | Does the default `layer_norm: true` hurt higher derivatives? | On/off for feedforward and fourier on KdV and Allen–Cahn. | todo |
| E07 | P2 | FNO in pointwise mode | Is FNO meaningful as a pointwise PINN backbone, or only as an operator? | FNO in PINN mode vs data_only on active_matter (G01). | todo |
| E08 | P2 | Keep-or-cut: attention and autoencoder | Do these beat an MLP anywhere? | Best results from A02 and E01. If they never win, remove them from the package. | todo |
| E09 | P3 | Separable PINNs for 2-D | Per-axis subnetworks with an outer product. | heat_2d, against E01's winner. | todo |
| E10 | P3 | KAN-style layers | Kolmogorov–Arnold layers vs MLP. | Heat and Burgers at equal parameter count. | todo |

## F. Inverse problems and identifiability

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| F01 | P0 | Heat α recovery baseline | Accuracy of α vs noise and number of observations. | noise ∈ {0, 0.01, 0.05, 0.1} × N_obs ∈ {20, 50, 200, 1000}, 10 seeds, vs the Cramér–Rao bound. Relative error of α. Rerun with the clean configuration (no weight decay, no clipping): the 2 % floor becomes 0.1–0.2 % and the error follows the bound from σ = 0.01 up. See `F01_heat_alpha_recovery/`. | done (clean rerun 2026-11-04) |
| F02 | P1 | Joint KdV (α, β) | Are two parameters jointly identifiable? | Recovery error and correlation across seeds vs the 2 × 2 Cramér–Rao bound, plus a follow-up (truth start, long training, data weight). The surrogate's optimum sits 20 % off. See `F02_kdv_joint/`. | done (rerun after D01/D02, K39) |
| F03 | P1 | Burgers ν near the shock | Recovery of ν at ν = 0.01/π. | Same noise grid as F01, log ν identified, bound from the Cole–Hopf reference. ν overestimated 2.5–5× by the unresolved shock. See `F03_burgers_nu/`. | done (rerun after shock resolution) |
| F04 | P1 | Initial-guess sensitivity | Does the estimate depend on the starting guess? | 10 initial guesses spanning 0.1–10× the true value, 10 seeds, heat α. See `F04_initial_guess/`. | done |
| F05 | P1 | Fixed sensors | Plant-like data: a few fixed probe locations, densely sampled in time. | 1–8 fixed x positions vs random scatter at 200 points, 3 noise levels, 10 seeds, vs the layout's Cramér–Rao bound. See `F05_fixed_sensors/`. | done |
| F06 | P1 | Uncertainty and coverage | Are ensemble confidence intervals for α calibrated? | 8-member ensembles over 30 synthetic data sets vs Laplace, Fisher and the swarm region: ensembles cover 13 %, Laplace has the right width and a 2 % bias (77 %), the physics region 90 %. See `F06_coverage/`. | done |
| F07 | P2 | Profile likelihood | Practical identifiability via profile likelihood. | Fix α on a grid, retrain; data-misfit profile vs the exact-solution profile and the Fisher parabola. The exact profile reproduces F; the PINN profile is 2.5–12× flatter. See `F07_profile_likelihood/`. | done |
| F08 | P2 | Model-form error | What does a parameter estimate absorb when the model is wrong? | Fit a heat model with unknown α to Burgers data. Bias, and the residual structure. | todo |
| F09 | P2 | Field-valued unknowns | Can a drifting α(t), fouling-like, and a coefficient field α(x) be recovered? | `UnknownFunction` for α(t) (linear, step) and α(x) (bump, two layers) on heat, 3 noise levels, 5 seeds, vs the best constant: the drift to 4 %, the step as a ramp, the layers in shape, the bump not at all (a constant reproduces its solution to 4 %). See `F09_field_unknowns/`. | done |
| F11 | P2 | Change-point identification | Can the time of a jump in a coefficient be identified as a parameter? | α(t) = a + b·σ((t − t₀)/0.02) with (a, b, t₀) trainable vs F09's network, 5 seeds, two starts: with the clean configuration t₀ is found to the Cramér–Rao bound (0.0075 vs 0.0062 at noise 0.01, 0.032 vs 0.031 at 0.05) and the step beats the network's ramp; under the default regularization it landed 0.16 early. See `F11_change_point/`. | done |
| F10 | P2 | Classical baseline | PINN inverse vs least squares around an FDM forward model. | `scipy.optimize` + `benchmarks/fdm.py`. Accuracy and time. | todo |

## G. Data modes and The Well

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| G01 | P1 | FNO on active_matter | Baseline numbers for data_only FNO, comparable with The Well paper. | Notebook 04 setup, scaled up. VRMSE as in The Well paper. | todo |
| G02 | P1 | Three modes on Burgers | data_augmented vs data_only vs forward with sparse reference data. | Burgers with 1% of the reference grid as data. | todo |
| G03 | P1 | How much data does physics save? | Data count needed to reach a target error, with vs without the residual. | n_points ∈ {128 … 16k}, data_only vs data_augmented. | todo |
| G04 | P2 | Loader throughput | Streaming vs local cache. | Time per epoch and first-batch latency. | todo |
| G05 | P2 | Gray–Scott with physics | data_augmented with a new reaction–diffusion residual. | New PDE class; data_only vs data_augmented. | todo |
| G06 | P2 | Multi-channel outputs | Does collapsing to channel 0 hide errors on shear_flow and rayleigh_benard? | Per-channel errors. | todo |
| G07 | P2 | Across-trajectory generalisation | Train on 1–16 trajectories, test on held-out ones. | Error on held-out trajectories vs n_traj. | todo |
| G08 | P3 | Extrapolation in time | Train on t ∈ [0, 0.5], test on [0.5, 1]. | data_only vs data_augmented. | todo |
| G09 | P3 | Noise robustness | Gaussian noise on Well data. | σ ∈ {0, 1%, 5%, 10%} of the signal std. | todo |
| G10 | P3 | Super-resolution | Train on 4× downsampled fields, evaluate at full resolution. | data_augmented vs bicubic interpolation. | todo |

## H. Hard PDEs and known failure modes

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| H01 | P1 | Convection failure (Krishnapriyan et al. 2021) | At what velocity β does the PINN fail, and does RAD or curriculum fix it? | β ∈ {1, 10, 30, 50}, uniform vs RAD vs curriculum over β. | todo |
| H02 | P1 | Burgers viscosity sweep | Error vs shock sharpness. | ν ∈ {0.1, 0.01, 0.01/π, 0.001}. | todo |
| H03 | P1 | Allen–Cahn benchmark | Reproduce the known failure on `x2_cos` and test the fixes. | ε sweep; vanilla vs RAD vs time-marching vs causal weighting. | todo |
| H04 | P1 | Time-marching windows | Sequential time windows vs the whole domain at once. | `PDETrainer.train_windows` on pendulum, SIR, Lorenz, Van der Pol and the drying droplet, 1/2/4/8 windows at the same budget, 2 seeds: SIR rescued (1.0 → 0.001 with 8 windows), the pendulum a budget problem (fine in one shot with 12k + 500 steps), Lorenz unrescued, the droplet's transition a resolution problem. Allen–Cahn and KdV still to run. See `H04_time_marching/`. | done (ODEs and the droplet) |
| H05 | P2 | Parameter curriculum | Coarse-to-fine schedule on ν or β (roadmap v0.4). | Against H01/H02 at equal total epochs. | todo |
| H06 | P2 | KdV long-time propagation | Error growth with horizon. | T ∈ {1, 2, 5}. Soliton position and amplitude error. | todo |
| H07 | P2 | Cahn–Hilliard mixed form | Auxiliary μ output (two 2nd-order equations) vs direct 4th order. | Error, and time per epoch. | todo |
| H08 | P1 | Wave initial-velocity audit | `u_t(x,0)` is not enforced; is the wave problem well-posed as configured? | Add the u_t IC term; compare error with and without it. | done — second-order PDEs enforce `u_t(x, 0)` (tested); the with/without comparison is still open |
| H09 | P2 | Black–Scholes Greeks | Accuracy of delta and gamma via autograd vs the closed form. | Error in price, delta and gamma near the strike. | todo |
| H10 | P3 | Pendulum long horizon | Energy drift vs RK45. | Horizons of 10–100 periods. | todo |

## I. Scaling, performance and engineering

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| I01 | P0 | Epoch time breakdown | Where does training time go? | Answered in I11: sampling and the optimizer are 0.1 ms of a 10.6 ms step and bookkeeping 0.8 ms; `tanh` is 3.5 ms and the three backward passes 6.0 ms. See `I11_native_pinn/`. | done |
| I02 | P1 | Device throughput | CPU vs MPS vs CUDA per architecture. | Batch sweep. Points/s and the crossover batch size. | todo |
| I03 | P1 | 1-D to 2-D cost | Points and time needed to keep the error constant from heat to heat_2d. | Error vs N for both; the scaling exponent. | todo |
| I04 | P2 | Vectorised derivatives | `torch.func` (vmap/jacrev) vs the autograd loops in `compute_derivatives`. | Speed-up and numerical agreement. | todo |
| I05 | P2 | `torch.compile` on Python 3.14 | `torch.jit.script` in the Fourier network is deprecated; is compile faster and correct? | Time per epoch and output equality. | todo |
| I06 | P2 | Mixed precision | bf16/fp16 effect on higher derivatives. | KdV and Cahn–Hilliard residual error. | todo |
| I07 | P2 | Parallel seeds | Process-pool seeds (as in sampling_study) vs sequential on M-series. | Throughput per core count. | todo |
| I08 | P2 | 3-D heat feasibility | Can the package handle a 3-D domain? | New config; error and memory. | todo |
| I09 | P3 | Domain decomposition | XPINN/FBPINN-style subdomains in 2-D. | Against I03's single-domain result. | todo |
| I10 | P3 | High-dimensional heat | d = 5, 10. How does the error scale? | Monte-Carlo collocation; error vs d. | todo |
| I11 | P1 | Native training step (C++, Rust) | How fast is a PINN step without a framework, and can the gain go back into the trainer? | The heat step (4 × 64 tanh, 5,120 points) with Taylor-mode forward derivatives and a hand-written reverse pass: 3.6 ms in C++ and 3.7 ms in Rust on Accelerate, against 8.8 ms for PyTorch autograd and 10.6 ms for the trainer; 45 ms with plain loops. Gradients agree with autograd to 4e-7. The kernel went into `pinnrl.native`: `build_trainer(derivatives="native")` gives 5.4 ms. See `I11_native_pinn/`. | done |
| I12 | P1 | Native kernel: layer normalization | The packaged feed-forward default has layer norm on, which the kernel did not cover. | Jets through `LayerNorm` to second order and their reverse pass in `jets.cpp`: the default network's step goes from 32 ms (autograd) to 10.4 ms. Checking it exposed a PyTorch defect: `nn.LayerNorm`'s third-order derivative is wrong (weight gradients of second-order residuals 2–3 % off); the networks now use `ExactLayerNorm`. See `I11_native_pinn/`. | done |
| I13 | P2 | Native kernel: mixed and third derivatives | `u_xt`, `u_xxx` (KdV), `u_xxxx` (Cahn–Hilliard) fall back to autograd. | The kernel carries general Taylor coefficients (multi-index streams, downward closed) through `tanh` and layer normalization with table-driven recurrences and reverse passes. Residual, loss and weight gradient agree with autograd to 1e-7–1e-5 on heat, KdV, BBM (`u_xxt`), the beam and Cahn–Hilliard; the step gains 1.9× (heat), 2.6× (KdV), 2.0× (BBM), 3.8–4.0× (fourth order), and 3.0–7.2× with layer normalization; the general kernel is within 5 % of the special-cased one on heat. See `I13_native_higher_order/`. | done |
| I14 | P2 | Native kernel on Linux | The kernel is macOS-only (Accelerate). | The same source builds with `g++ -lopenblas` on first use (a branch-free Cephes `tanhf` replaces `vvtanhf`), the kernel tests pass on Debian/aarch64 and CI installs OpenBLAS and requires the kernel. In Docker's VM on the same M4 the step gains 1.4× (heat) to 3.0× (KdV with layer norm) against 1.9–4.7× under Accelerate: OpenBLAS's `sgemm` matches `torch.mm`, but without AMX the twelve matrix products are two thirds of the step and Taylor mode saves elementwise work, not GEMM flops. See `I14_native_linux/`. | done |
| I15 | P2 | One value pass, built-in PDE classes | The boundary and initial points go through the kernel in three calls; the registry's PDE classes (`HeatEquation`, ...) do not use it at all. | `PDEBase._batched_values` evaluates every face and the initial points in one call (2 % of the heat step; the faces already shared a call), and `PDEBase.compute_derivatives` goes through `model.jets` with `pde.derivatives = "native"`: the registry's heat, KdV, Burgers and pendulum gain 1.7–2.7× plain and 2.3–4.7× with layer norm, residuals to 1e-6. The heat step with the kernel is 5.7 ms against the 3.6 ms standalone; what remains is the trainer's bookkeeping and the loss arithmetic in PyTorch. See `I15_native_value_pass/`. | done |
| I16 | P3 | Native reference solvers | The method-of-lines right-hand sides (evaporator, dryer) are Python callbacks inside `solve_ivp`; a batch fit of J06 takes 4–14 s. | `pinnrl.native.evaporator`: the upwind model under an L-stable SDIRK4 whose stages are solved exactly by one downstream sweep (block lower-bidiagonal Jacobian), inputs splined. Per solve 3–8× on smooth inputs and 50–100× on a plant record, where BDF collapses on the record's kinks (0.7–6.5 s a solve); a J06-style fit 106 s → 0.7 s with the same estimate; the monitor 1.6× (its time is now the finite-difference Jacobian and `expm`). The RHS was never the cost (7 µs a call): SciPy's dense LU and the kink-forced steps were. See `I16_native_evaporator/`. | done |
| I17 | P1 | The step against the alternatives | Is `pinnrl` the fastest PINN step on a CPU, and if not, what does the leader do? | The same step in `pinnrl`, eager PyTorch, `torch.compile`, `torch.func`, JAX (reverse, forward, Taylor mode) and DeepXDE on nine equations. First run: JAX's forward mode 1.2–1.3× ahead on heat and KdV, by fused per-equation loops and a rational `tanh`. Both built into the package (`pinnrl.native.specialize`, a step compiled per equation; the kernels' `tanh`): `pinnrl` is now first on all nine, 1.2–1.9× JAX, 2.5–8× eager PyTorch, 3–11× DeepXDE. `torch.compile` cannot run the step. | done |

## J. Industrial digital-twin track

Each core feature must also be tested on a textbook PDE (see the A–I tracks)
before it counts as done.

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| J01 | P1 | Evaporator reference simulator | A trusted forward model to grade everything else against. | `pinnrl.process.FallingFilmEvaporator`: transport of W and X along a heated tube with boiling-point elevation, fouling, measured feed and steam; steady ODE and first-order method-of-lines solvers, grid-converged; sensitivities and three scenarios. See `J01_evaporator_reference/`. | done |
| J02 | P1 | PINN forward solve of J01 | Can the PINN match the reference simulator? | The `custom_pde()` form, normalized, Adam + L-BFGS: 0.4–0.6 % on W and X for the steam step (2 of 3 seeds; one diverged in L-BFGS). See `J01_evaporator_reference/`. | done |
| J03 | P1 | Fouling estimation | Recover a time-varying fouling resistance R_f(t) from synthetic sensors. | The twin with the steam and feed records as inputs and outlet X + W sensors, R_f(t) an UnknownFunction vs a scalar, 3 seeds: 9–16 % in L2 (field 2 %) against the best constant's 53–55 %; 10–49 % at the end of the window against J04's 5 % bound (the surrogate limit; the excursions follow the steam signal). See `J03_fouling_estimation/`. | done |
| J04 | P1 | Plant-like sensors | Is R_f identifiable from outlet/boundary measurements only? | Fisher information of six Legendre modes of R_f(t) and four nuisances from finite differences on the reference, four layouts; profile likelihood on the reference. Outlet X + W determine every mode to 1–4 % and the end value to 5 %; U and the constant fouling are one unknown; a 0.5 K steam bias mimics a 30 % fouling error. See `J04_plant_sensors/`. | done |
| J05 | P2 | EKF/UKF baseline | PINN estimator vs a Kalman filter on a lumped model. | `pinnrl.process.ExtendedKalmanFilter` + RTS smoother on 6–51 cells with R_f as a random walk, J03's records: 3.5 % in L2 and 2 % at the end in 0.2 s (smoother 2.3 % / 0.7 %) against the PINN's 9–16 % / 10–49 % in 5 min; one tuning knob; the input biases of J04 cost both alike. See `J05_ekf_baseline/`. | done |
| J05b | P2 | Moving-horizon estimation | Does a moving horizon with constraints beat the filter on the evaporator? | `pinnrl.process.MovingHorizonEstimator` on J05's records, horizons of 6–24 records, with and without the constraint that the fouling only grows, a mistuned random walk, a confident wrong prior: the filter's accuracy at every horizon (3.4 % vs 3.5 %) at 10–35 times the cost; the constraint smooths (roughness 23 → 8) without correcting; both recover from a wrong prior in half a minute. See `J05_ekf_baseline/` (run_mhe.py). | done |
| J06 | P2 | Calibrated fouling intervals | Are the R_f uncertainty intervals calibrated? | 100 data sets of J03's records, 90 % intervals of R_f(T) and of the time to clean: a batch Gauss–Newton fit on the reference (0.92–0.96, ±2–8 % by the form assumed; 0 % for a ramp fitted to a saturating curve), EKF with a random walk or a trend on 11 and 51 cells (the 11-cell bias of 2.7 % breaks tight intervals: 33–69 % against 91–97 %), a 0.3 K steam offset ignored (21–52 %) or estimated (0.89 at ±12–15 %), and the PINN twin (22 of 36 runs fail to train, detectably; accepted runs 26 % off, no internal width covers). See `J06_fouling_intervals/`. | done |
| J07 | P2 | Single-droplet drying model | Forward PINN for droplet moisture and temperature. | `pinnrl.process.DryingDroplet` (Ranz–Marshall, shrinkage, a characteristic drying curve) with an ODE reference: the forward PINN reaches 8–14 % on X (the critical-moisture transition is the hard feature); the closure f(X) as an UnknownFunction collapses to a constant on every seed, while least squares with the right form is at the noise floor and a wrong form is detectable. See `J07_droplet_drying/`. | done (first pass; J07b for the closure) |
| J07b | P1 | Drying closure, second pass | Can the free-function closure be made to train? | Pointwise estimate from the smoothed record (2–3 % alone), then the PINN: 1.7–2.1 % on 2 of 3 seeds, destroyed on the third; two-stage training collapses every seed; a Legendre basis never collapses but spreads 7–66 %. The rule: start from the pointwise estimate, refine with the physics, reject when the misfit rises. See `J07_droplet_drying/` (run_closure2.py). | done |
| J07c | P1 | Misfit guard for closures | Does a reference-solver misfit catch the bad closures of J07b? | `DryingDroplet.record_misfit` on the twelve closures of J07b: 0.9 for the plant's curve, 1.5–1.7 for the two good refinements, 60–90 for their pointwise start (all of it at the equilibrium moisture, where the start is 0.01 instead of 0), 390–765 and infinite for the failures; the network's own fields hide a closure 20 % off. See `J07_droplet_drying/` (run_guard.py). | done |
| J07d | P1 | Closure by shooting | What does the classical control achieve on a free-form closure? | A monotone piecewise-linear closure on 24 knots fitted through the ODE reference by bounded least squares, cold start, 3 seeds: 1.5–1.6 % with the record at the noise level on every seed, in 8–10 s; the PINN's best is 1.7–2.1 % on two seeds of three in 6–8 min. See `J07_droplet_drying/` (run_shooting.py). | done |
| J07e | P1 | Anchored closure | Does a closure that is zero at equilibrium by construction remove the pointwise start's misfit? | `UnknownFunction(anchor=...)` with `monotone`, J07b's pointwise arm, 3 seeds: the start's misfit falls from 60–92 to 1.6–2.3 at the same 2–3 % L2; the PINN refinement improves one seed and worsens two (rejected by the guard); shooting stays ahead. See `J07_droplet_drying/`. | done |
| J08 | P2 | Stickiness estimation | How well can the glass-transition margin T − T_g of the powder be estimated from what a dryer measures? | `SprayDryer.stickiness_margin` (Gordon–Taylor) on J11's tower: the water balance of the air gives ±23–59 K, a lab assay ±1.6–3.2 K, the twin identified on a five-point campaign ±1.0–1.5 K (confirmed by 40 fitted campaigns), and the point's online records add nothing; the margin inside the tower to ±1 K. See `J08_stickiness/`. | done |
| J09 | P3 | Measurement design | Which measurement narrows the fouling estimate? | Linear-Gaussian Bayesian design on the evaporator with every instrument error admitted under its prior (`pinnrl.analysis.posterior_covariance`, `greedy_design`): 10.6 % at the baseline (5.0 % with exact instruments); the steam offset and the four mass-balance instruments jointly each cost about as much, and none of the four matters alone; no single calibration pays (9.3 % at best); a condensate meter with its gain unknown to 2 % gives 4.9 %, a 4 K steam swing 7.1 %, both 2.8 %; three lab samples 9.3 %, best at the end, a quarter and past the middle. Confirmed by 200 nonlinear simulated fits per design (predicted stds within 5 %, coverage 0.87–0.88). See `J09_measurement_design/`. | done |
| J10 | P3 | Line-level twin | Coupled evaporator → dryer with shared states. | `pinnrl.process.ProcessLine`: three passes into the co-current tower, a four-hour fouling shift. Monitors per pass (the previous pass's record as inlet) then propagation: powder ±0.094, owned by the feed flow and the droplet size; the dryer's own records ±0.0054, all records ±0.0011; the dryer's records leave the fouling at its prior; pass 1's fouling confounded with the feed (joint 3.8e-5 vs the monitor's trusting ±6e-6). Ten simulated shifts: joint fit 0.0008 on the powder (claimed 0.0011, 4 min), two-stage 0.075 (claimed 0.10, 10 s), the pass-1 monitor's misfit of 5 flags its feed. See `J10_line_twin/`. | done |
| J11 | P1 | Closure at dryer scale | What do a tower's instruments determine of the drying-rate closure, and what does a fit through the reference cost? | `pinnrl.process.SprayDryer` (co-current plug flow, the droplet coupled to its air; 5 ms per solve). Curve form known: X_cr and n to ±0.03 from five operating points in under a second, ±0.06–0.11 with the wall loss and droplet size uncertain. Free form (12 knots): 4–6 of 11 directions determined, 8–21 % off, yet the powder moisture at a point outside the campaign is predicted to 0.9–1.6 % (one lab assay: 1 %). No network trained: the forward solve is cheap. See `J11_dryer_closure/`. | done |
| J13 | P1 | The counter-current tower | Is a unit whose steady state is a boundary-value problem where the PINN twin's case begins? | `pinnrl.process.CounterCurrentDryer`: the steady state by shooting (103 ms against 4 ms co-current), the transient by the method of lines with a sparse Jacobian (0.04–0.6 s for ten minutes by grid and tolerance). Three parameters from one noisy step response: least squares through the transient in 10 s within the linear prediction (±0.011, ±0.015, ±0.003) on three data sets; the PINN twin (equations scaled, residual weight 1e-3, 2,000 + 200 steps) rejected by the misfit test on all six runs (χ² 5–9, critical moisture 0.7–1.5 too high, negative wall loss); its forward solve 12–15 % on the moisture on two seeds of three. See `J13_counter_current_dryer/`. | done |
| J12 | P2 | Dryer measurement and campaign design | Which input uncertainty limits the dryer twin, which remedy pays, which operating points to run? | J09's linear-Gaussian design on `SprayDryer` with eight nuisances: droplet diameter and velocity are one unknown, the six balance inputs limit jointly, a droplet-size measurement buys nothing; thermocouples at 0.2 K, nine points and replicate lab assays pay; greedy campaigns are target-specific. Confirmed by 60 fitted campaigns per design. See `J12_dryer_design/`. | done |

## K. Conditioning, stability and numerical analysis

The theory behind trusting an estimate of unknown physics, as 50 baseline experiments in six themes. Diagnostics (K.1–K.2) come before UQ methods (K.5): an unidentifiable or ill-conditioned problem has no meaningful error bar. Shared notation: sensitivity Jacobian $J = \partial y/\partial\theta$; Fisher information $F = J^\top\Sigma^{-1}J$; condition number $\kappa$.

### K.1 Identifiability and sensor information (paper P08)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K01 | P0 | Fisher information and identifiability | Which parameter combinations do the sensors determine? | $J$ by the implicit-function theorem on the trained surrogate (`pinnrl.analysis.surrogate_sensitivities`), $F$, $\kappa(F)$ and correlations, for heat α, KdV (α, β) and Burgers ν, checked against closed forms and a numerical reference. See `K01_fisher_information/`. | done |
| K02 | P1 | Sensor layout vs conditioning | How do sensor count and placement change $\kappa(F)$? | `sensor_jacobian` on heat (probe position and count, sensor kinds) and KdV (α, β): a probe's information ∝ sin²(πx₀) on heat; on KdV a probe off the soliton path leaves κ(F) > 10⁴; placement beats count. Plus α identified from 1–8 probes vs each layout's bound. See `K02_sensor_layout/`. Feeds J09. | done |
| K11 | P0 | Structural identifiability | Which parameters can never be separated, whatever the noise? | Symbolic analysis (sympy) of scaling symmetries and modal reductions: pendulum (g, L, b), KdV (α vs amplitude), heat (α from boundary flux). Expected rank deficiencies, checked against K01. | todo |
| K12 | P1 | Profile likelihood vs Fisher regions | When does the Gaussian (Fisher) approximation of confidence regions fail? | Profile likelihood vs $F^{-1}$ ellipses on nonlinear problems (Burgers ν, pendulum); coverage of each. Links F07. | todo |
| K13 | P1 | Observation window | When in time do measurements carry information? | Fisher information against window start and length (heat decay, Allen–Cahn approach to steady state); information per sample. | todo |
| K14 | P1 | Correlated parameters | How strongly coupled are jointly identified parameters? | Joint identification of pendulum (g, L, b), KdV (α, β) and Black–Scholes (σ, r); correlation matrix, eigen-directions, error per direction. | todo |
| K15 | P1 | Functionals only | What can boundary or integral sensors recover? | Rank and spectrum of $J$ when only boundary values, fluxes or spatial averages are observed (heat, convection). The template for evaporator sensors (J04). | todo |
| K16 | P1 | Accuracy of PINN sensitivities | Are autograd sensitivities through a trained PINN trustworthy? | ∂u/∂θ from the PINN vs finite differences of the reference solver; error against training residual. | todo |
| K17 | P2 | Optimal sensor placement baseline | How much do design criteria beat ad-hoc layouts? | Greedy D-, A- and E-optimal selection vs uniform and random layouts at a fixed sensor count; parameter variance. | todo |

### K.2 Training conditioning and optimization geometry (paper P09)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K03 | P1 | Training conditioning | Is PINN training ill-conditioned by the differential operator? | Loss-Hessian (Lanczos) and tangent-kernel spectra across 8 operators × 2 architectures. Architecture dominates operator order at 3k steps. See `K03_training_conditioning/`. | done |
| K04 | P2 | Preconditioning | Do second-order or preconditioned optimizers fix K03's ill-conditioning? | L-BFGS, Gauss–Newton and NysNewton-CG vs Adam on the worst K03 cases, at equal budget. Links D10. | todo |
| K18 | P1 | Conditioning vs PDE order | How does κ grow with derivative order? | Hessian condition number for 2nd (heat), 3rd (KdV) and 4th (Cahn–Hilliard) order at matched networks; fitted growth law. | todo |
| K19 | P1 | Conditioning vs sharpness | How does κ scale with frequency or interface width? | Heat frequency k, Burgers ν and Allen–Cahn ε sweeps; κ and error against the parameter (log–log slope). | todo |
| K20 | P1 | Loss-term imbalance | How do residual, BC and IC terms shape the Hessian? | Block structure of the Hessian per loss term; effect of static weights and LRW/RBW on κ. Links D03, D04. | todo |
| K21 | P1 | Non-dimensionalization | How much conditioning comes from units? | The same problem in physical vs scaled variables for x, t, u and θ; κ, error and steps to tolerance. Baseline for the v0.6 scaling helpers. | todo |
| K22 | P2 | NTK dynamics | How does the kernel spectrum evolve during training, per architecture? | NTK eigenvalues at checkpoints for MLP, Fourier and SIREN; the spectral-bias timeline. Links E01–E03. | todo |
| K23 | P2 | Inverse loss landscape | Are there multiple minima or flat valleys in θ? | Loss slices over θ (network re-optimized per slice) for KdV (α, β) and pendulum (g, L); count of basins. | todo |
| K24 | P2 | Precision floor | Does float32 corrupt curvature estimates? | $F$ and Hessian spectra in float32 vs float64; smallest resolvable singular value. Links A10. | todo |

### K.3 Disturbance and robustness (paper P10)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K05 | P0 | Data-disturbance response | How far does the estimate move under sensor noise, bias, dropout and delay? | Perturbation sweeps (noise, bias, delay, dropout, outliers, single-probe faults); paired shifts vs the linear prediction, matched to 20 %. See `K05_data_disturbance/`. | done |
| K25 | P1 | Sensor bias | How does a systematic offset bias θ, and can the residual detect it? | Constant and drifting offsets on one or all sensors; bias in θ and the change in final residual. | todo |
| K26 | P1 | Missing data | Random vs block (sensor-failure) gaps. | Missing-at-random vs whole-sensor loss vs time gaps at matched data counts; θ error and $\kappa(F)$. | todo |
| K27 | P1 | Timing errors | Sensitivity to timestamp misalignment and delay. | Constant delays and jitter on observation times; θ bias against delay/timescale ratio. | todo |
| K28 | P1 | Outliers and heavy tails | Which loss keeps θ stable under outliers? | Student-t and contaminated noise; MSE vs Huber vs MAE data terms; θ error and breakdown point. Links D05. | todo |
| K29 | P1 | Model-form disturbance | How biased is θ when the physics is incomplete? | Data from heat plus a small source or advection term, fitted with pure heat; bias in α against the size of the missing term. Links F08. | todo |
| K30 | P1 | Basin of attraction | Which initial guesses converge to the truth? | Multi-start over a log-grid of initial θ; convergence map and success rate. Links F04. | todo |
| K31 | P2 | Worst-case disturbance | Is the linear theory's worst direction really the worst? | Perturb data along the top singular vector of $F^{-1}J^\top\Sigma^{-1}$ vs random directions of equal norm; ratio of the θ errors. | todo |

### K.4 Stability and the numerical-analysis bridge (papers P10, P11)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K06 | P1 | Problem-disturbance stability | Does the learned solution respect the PDE's own stability? | IC, BC and parameter perturbations of heat and wave vs the exact response: amplification 0.7–1.2 above the surrogate's field error, noise below it. See `K06_problem_disturbance/`. | done |
| K07 | P1 | Empirical stability constants | How does the training residual translate into solution error? | Error vs residual on an independent sample across 10 equations and 5 budgets: C ≈ 1 for the linear evolution equations, equation-dependent otherwise, and the beam's error is set by its boundary terms. See `K07_stability_constants/`. | done |
| K32 | P0 | Verified reference solvers | Do the classical references converge at their theoretical order? | Grid-refinement studies of the FDM, method-of-lines and Cole–Hopf references; observed order vs theory, von Neumann/CFL limits. Links A04. | todo |
| K33 | P1 | Consistency vs convergence | When does a small residual not mean a small error? | Residual and error as points and steps grow; the PINN analogue of Lax equivalence; counterexamples (Allen–Cahn, convection). | todo |
| K34 | P1 | Structure preservation | Does the PINN respect energy laws? | Heat $L^2$ decay, wave energy conservation, Allen–Cahn free-energy monotonicity, Cahn–Hilliard mass conservation; size of violations vs error. | todo |
| K35 | P1 | Stability rates of inverse problems | How fast does the θ error shrink with noise level δ? | log–log slope of θ error vs δ: Lipschitz (heat α forward-in-time) vs logarithmic (backward heat, unique continuation). The classes of ill-posedness on known examples. | todo |
| K36 | P1 | Long-time stability | Does error grow linearly or exponentially in time? | Pendulum, KdV and wave over long horizons; error growth rate vs the reference solver's. Links H06, H10. | todo |
| K37 | P2 | Stiffness | How does stiffness translate into PINN difficulty? | Allen–Cahn and Cahn–Hilliard with decreasing ε; stiffness ratio of the method-of-lines Jacobian vs PINN error and κ. | todo |
| K38 | P1 | Quadrature error | The gap between training residual and true residual. | Residual on the training points vs a dense independent grid as N grows; the quadrature term of the error bound. Links B08. | todo |

### K.5 Uncertainty quantification baselines (paper P13)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K10 | P1 | Interval methods compared | Which UQ method gives calibrated intervals for identified physics? | Ensembles vs Laplace vs the swarm region on F01, coverage, width and CRPS, with F06 (conformal pending, K44). See `F06_coverage/`. | done (with F06) |
| K39 | P0 | Likelihood weighting | Does setting the data weight from the noise model beat tuned weights? | Likelihood weight vs fixed 10 and 100 at three noise levels: the likelihood weight is worst (bias up to −21 %), because the residual is systematic surrogate error, not Gaussian noise. See `K39_likelihood_weighting/`. | done |
| K40 | P1 | Ensemble size | How many members are enough? | Deep ensembles of 3, 5, 10 and 20; coverage, width and cost. | todo |
| K41 | P1 | Laplace variants | How much of the network must the Laplace approximation cover? | θ only vs last layer vs full generalized Gauss–Newton; coverage vs cost. | todo |
| K42 | P2 | Reference posteriors | A gold standard to judge cheap methods. | HMC/NUTS on small PINNs for heat α and pendulum (g, L); posterior vs ensemble and Laplace. | todo |
| K43 | P2 | Cheap approximate methods | Do MC-dropout and mean-field VI give usable intervals? | Coverage and width vs K42's reference posteriors; documented failure modes. | todo |
| K44 | P1 | Conformal intervals | Distribution-free coverage for field predictions. | Split conformal on held-out sensors for u(x, t); coverage vs number of calibration points. | todo |
| K45 | P0 | Parametric surrogate as forward emulator | Can one network $u_w(x, t; \theta)$ trained over the prior range replace a training run per $\theta$? | Heat α, KdV (α, β), Burgers log ν with θ as inputs, 2 seeds: 0.2–0.3 % over the range on heat and Burgers, 0.2–2 % on KdV, at a quarter to a half of the cost of five dedicated networks, 15–40 ms per 10,000-point evaluation; the swarm on the surrogate's misfit reproduces the closed-form region (best fit, width, coverage) on 10 data sets. See `K45_parametric_surrogate/`. | done |
| K46 | P0 | Swarm sampling of the equivalence region | Does an exploratory swarm (cloud CP-PSO) recover the nonlinear region $M_{\mathrm{tol}}$ that the Fisher ellipse misses? | On closed-form misfits (heat, KdV, saturation): the regions are ellipses at these noise levels and the swarm under-samples their edges (width 0.6–0.8 of the ellipse). On the PINN's own misfit (K45, second pass) the region is the same as on the closed form. See `K46_swarm_equivalence/`, `K45_parametric_surrogate/`. | done |
| K47 | P1 | Is the swarm sample a posterior sample? | Under which conditions does sampling-while-optimizing perform importance sampling? | Weighted vs accepted swarm positions against the exact posterior on a grid (heat α, 30 data sets; pendulum (k, b), 10): the weighted set is centred right but 0.5–0.7 as wide (coverage 80–87 %); the accepted set covers 90–100 %. Only where the cloud covers the support. See `K47_swarm_posterior/`. | done |
| K48 | P1 | Reduced bases for field unknowns | How many modes can be sampled, and which does the data leave free? | The F09 fields in a cosine basis of 8 modes: the Fisher spectrum from the reference solver says 200 observations at noise 0.01 determine every mode to < 0.006 (the bump's collapse in F09 is the surrogate's limit, not the data's); a 4-mode swarm under-samples the likelihood region (0.2–0.7 of the Fisher half-widths) and the truncated basis's best fit sits 10 Fisher half-widths from the truth's projection; a 6-mode basis vs the network as the trained unknown. See `K48_reduced_bases/`. | done |
| K45 | P1 | Coverage under shift | Do intervals stay calibrated off the training regime? | Extrapolation in time and to unseen parameter or operating conditions; coverage degradation per method. | todo |
| K46 | P1 | Posterior predictive checks | Can residual diagnostics flag model-form error? | Predictive checks and residual whiteness tests on K29's misspecified data; detection rate. | todo |
| K47 | P2 | Field-valued UQ | Pointwise intervals for u(x, t) and for a coefficient field α(x). | Ensemble and Laplace bands vs truth; coverage maps. Links F09. | todo |

### K.6 Dimension and coupled systems (papers P12, P23)

| ID | P | Experiment | Question | Setup and metric | Status |
|---|---|---|---|---|---|
| K08 | P2 | Dimension scaling | How do stability constants and quadrature error grow with dimension? | Heat and convection in d = 1…5 at matched total (4,096) and matched per-axis points, 2 seeds: the quadrature gap stays 1–4 % for every d (Monte Carlo), heat's stability constant grows 0.8 → 8.4 with the condition errors, convection collapses to u ≈ 0 from d = 4. See `K08_dimension_scaling/`. Links I10. | done |
| K09 | P2 | Linearized stability of coupled systems | Stiffness and stability of multi-field process models. | Jacobian spectra of eight catalogue ODEs along their trajectories vs the PINN error (failures are trivial solutions, not stiffness; every success ≤ 30 fast units), and of the evaporator's method-of-lines system vs n_z: a non-normal transport operator (pseudospectral circle around −v/Δz), convectively stabilised physics (source +0.02 s⁻¹ vs transport 0.05 s⁻¹), grid-set stiffness only. See `K09_linearized_stability/`. | done |
| K48 | P1 | Coupled fields | Are cross-coupling coefficients identifiable? | A two-field reaction–diffusion system (e.g. Gray–Scott); $\kappa(F)$ for diffusion vs reaction coefficients; θ error. | todo |
| K49 | P1 | Many parameters | How does conditioning degrade as the parameter count grows? | Layered-medium heat with 2–20 piecewise diffusivities; $\kappa(F)$ and error against the count; when regularization becomes necessary. | todo |
| K50 | P2 | High-dimensional stability | Stability constants and sampling in many dimensions. | Heat in d = 2…10: empirical stability constant (K07) and Monte Carlo vs quasi-Monte Carlo sampling error (B07). | todo |
