# Changelog

All notable changes to `pinnrl` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This is the terse list of changes per release. What each release set out to do and what its experiments found is on the [history page](https://josegarciav.github.io/PINNs-RL-PDE/history/); what comes next is on the [roadmap](https://josegarciav.github.io/PINNs-RL-PDE/roadmap/).

---

## [Unreleased]

### Changed
- **The compiled kernel is the default engine.** `derivatives="auto"` is the default of `build_trainer`, `pinnrl-train` and the registry's PDE classes: the residual's derivatives come from `pinnrl.native` wherever it applies (a feed-forward `tanh` network, float32, CPU, macOS or Linux with a compiler) and from autograd elsewhere. `derivatives="autograd"` switches it off; `"native"` is kept as the earlier name of `"auto"`. A run that used the default before now takes a different rounding path, so its loss curve differs in the last digits.
- **The kernel's gradient can be differentiated again.** With `create_graph=True`, or on a second pass through a retained graph, the weight gradient is taken by autograd on the same function (`pinnrl.native.autograd_streams`), so Hessian-vector products, `analysis.loss_hessian_spectrum` and `analysis.surrogate_sensitivities` work on a model trained with the kernel. Inside a `torch.func` transform (`jvp`, `vmap`, `grad`) the network is evaluated by PyTorch.

### Fixed
- **The falling-film evaporator's balance was dimensionally inconsistent.** The transport equations read `W_t + v W_z = -P q / lambda`; with the hold-up per unit length `W / v` the right-hand side is `-v P q / lambda`. The equations, the method-of-lines right-hand side, the steady-state solve, the `CustomPDE` form and the compiled solver's inputs are corrected, and the default wetted perimeter is now 0.314 m (it was 0.157 m), so the default tube's solutions are identical to before to the last bit and every published evaporator result stands: one pass evaporates 31.5 % of the feed, which is now the 72 kW delivered through the wall divided by the latent heat. A tube built with an explicit `perimeter` evaporates `velocity` times what it did. `mol_rhs(transport=False)` gives the source terms alone (K09 used a zero velocity for that). J09's condensate reading doubles with the corrected balance; its noise stays 1 % of the reading and its results are unchanged.

### Added
- **A least-squares view of any problem's loss, and Levenberg–Marquardt on it** (roadmap bet R1, in the package). `pinnrl.training.least_squares.Linearization(pde, model)` gives the loss as rows and their Jacobian, `r` and `J` with `‖r‖² = compute_loss(...)["total"]`, for any equation of the package and with no code per equation: the problem's own loss runs once on a stand-in network (a Taylor polynomial at each point), which yields how each row depends on the network's value and derivatives there, and `torch.func` supplies how those depend on the weights. Checked against a row-by-row reference on fourteen cases (second to third order, a mixed derivative, a system, two space dimensions, an ordinary equation, periodic sides, trainable parameters, an unknown function, observations, scaled networks, layer normalization). `optimizer: "lm"` (`--optimizer lm`, `build_trainer(optimizer="lm")`) trains with Levenberg–Marquardt on it: Nielsen's damping, the system solved through the smaller of `JᵀJ` and `JJᵀ` in float64. It needs `loss_function: mse`, fixed loss weights, each row at one point and derivatives up to order 4, and says so otherwise.
- **Training as filtering** (`optimizer: "filter"`, `pinnrl.training.least_squares.KalmanFilter`). An extended Kalman filter over a stream of small batches of fresh rows, carrying the covariance of the weights: `K = P Jᵀ (J P Jᵀ + I)⁻¹`, a memory that grows with the stream (`f = 1 − 1/max(20, k/25)`), every variance capped, a step that raises its own batch's loss tried again with larger row noise and skipped if that fails. The boundary and initial points are drawn again at every step. The lead method of experiment D10, for networks of up to 8,000 weights; `trainer.optimizer.covariance` is `P`.
- **`training.precision`** (`auto`, `float32`, `float64`). `auto` is float64 with `lm` and `filter`, and float32 otherwise. In float64 the network, the equation's trainable parameters and the points it draws are all double precision; a float64 network accepts float32 points.
- **A step compiled per equation** (`pinnrl.native.specialize`). For equations given as text the residual term of the loss and its weight gradient come from one call of C++ generated for those equations: the Taylor recurrences through `tanh` as one fused loop for exactly the streams the equations use, the residual and its adjoint inlined (differentiated by SymPy), compiled once and cached. The trainer's step on a 4 × 64 network goes from 4.8 to 3.7 ms on heat, 6.8 to 4.4 ms on KdV and 9.6 to 5.7 ms on Cahn–Hilliard on an Apple M4 (I17). The general kernel serves the first 32 evaluations of a problem while the compiler runs; `PINNRL_NATIVE_SPECIALIZE=off` keeps it throughout. The compiled step covers the inverse problems (trainable parameters, measured inputs and unknown functions of the coordinates, each with its gradient from the same call), networks with input and output scaling, and layer normalization by generated row loops of its own (1.3–1.4× the general kernel with the packaged normalization). Losses other than the squared one, steady problems and unknown functions of a field stay on the earlier paths.
- **A faster `tanh` in the kernels**: a rational approximation (the form Eigen uses) in place of Accelerate's `vvtanhf` and the Cephes form on Linux, 0.4 against 1.1 ns an element at the same float32 accuracy (2.4e-7).
- **A manual benchmark workflow** (`.github/workflows/benchmark.yml`): experiment I17 on a Linux x86 runner, started by hand.
- **Experiment I17**, the training step against the alternatives: the same step in `pinnrl`, eager PyTorch, `torch.compile`, `torch.func`, JAX (reverse, forward and Taylor mode), DeepXDE and NVIDIA PhysicsNeMo on nine equations (second to fourth order, a mixed derivative, two fields, two space dimensions), with and without layer normalization, on an Apple M4 and on a Linux x86 runner. On the M4 `pinnrl` is first on each (1.1–1.8× JAX's best mode, 2.4–7.7× eager PyTorch, 2.7–9.9× DeepXDE; 1.2–1.5× JAX with layer normalization). On Linux x86 JAX's forward mode is 1–11 % ahead on seven plain-network problems, and `pinnrl` leads at fourth order (1.2×) and with layer normalization (1.3–1.7×) (`experiments/I17_step_head_to_head/`).

---

## [0.8.0] — 2026-11-18

The performance and the PINN's-case release. The compiled kernel now takes derivatives of any order (mixed, third, fourth), builds on Linux against OpenBLAS and runs the registry's PDE classes, 1.9–7× a training step over autograd; the evaporator's reference solve runs in C++ (a batch fit of the fouling from 106 s to 0.7 s, the filters 1.6×). Two process units close the roadmap: a counter-current spray dryer, whose steady state is a boundary-value problem and whose transient is a hyperbolic system, the first unit where the PINN twin's case could be tested against a classical fit (it is not made: least squares in 10 s against a twin that fails the misfit test), and the line twin, three evaporator passes feeding the dryer with each unit's uncertainty propagated to the powder (information flows downstream only).

### Added
- **Derivatives of any order in the compiled kernel** (roadmap v0.8, I13). `pinnrl.native` carries general Taylor coefficients through `tanh` and layer normalization, so residuals with mixed, third and fourth derivatives (`u_xt`, `u_xxx` for KdV, `u_xxxx` for the beam and Cahn–Hilliard) now run through `build_trainer(derivatives="native")` instead of falling back to autograd. `native.mlp_jets(linears, x, derivatives, norms)` takes tuples of input columns of any order and returns `(u, {columns: derivative})`; `native.taylor_streams` lists the streams a request needs; `PINNModel.jets(x, derivatives)` follows. Residual, loss and weight gradient agree with autograd to rounding on five equations; the step gains 1.9–4× on a plain network and 3–7× with the packaged layer normalization, the more the higher the order, and the problems of I11/I12 lose under 5 %. See [Benchmarks](docs/benchmarks.md#the-kernel-on-third-fourth-and-mixed-derivatives-experiment-i13).

- **The compiled kernel on Linux** (roadmap v0.8, I14). `pinnrl.native` builds with `g++` against OpenBLAS (`apt install libopenblas-dev`; `PINNRL_NATIVE_CXXFLAGS` and `PINNRL_NATIVE_LDFLAGS` point at a non-standard install) with a vectorised `tanh` of its own, and CI builds and tests it on every Python version (`PINNRL_REQUIRE_NATIVE=1` makes a missing kernel a failure instead of a skip). On the same machine the Linux step gains 1.4–3.0× over autograd against 1.9–4.7× under Accelerate, because Taylor mode saves elementwise work and not matrix-product flops, and without Apple's AMX the matrix products are two thirds of the step. See `experiments/I14_native_linux/`.

- **The registry's classes through the kernel, and one value pass** (roadmap v0.8, I15). `PDEBase.derivatives = "native"` (what `pinnrl-train --derivatives native` sets for every problem, not only `--pde-file`) routes `PDEBase.compute_derivatives`, hence `HeatEquation`, `KdVEquation`, `BurgersEquation`, `PendulumEquation` and the rest, through the compiled kernel: 1.7–2.7× faster steps on a plain network and 2.3–4.7× with layer normalization, residuals to 1e-6; `PDEBase.native_active(model)` says whether it runs. With the kernel on, the boundary faces and the initial points of a step are evaluated in one call (`PDEBase._batched_values`) wherever no boundary or initial term differentiates the network at its points. See `experiments/I15_native_value_pass/`.

- **The evaporator's reference solve in C++** (roadmap v0.8, I16). `pinnrl.native.evaporator` integrates the falling-film evaporator's method-of-lines model with an L-stable fourth-order SDIRK method whose implicit stages are solved exactly by one sweep downstream (the upwind Jacobian is block lower-bidiagonal), the inputs sampled and interpolated by a spline. `FallingFilmEvaporator.reference(method="native", rtol, atol)` uses it: 3–8× faster than SciPy's BDF on smooth inputs and 50–100× on a plant record, whose kinks make BDF take seconds a solve; a batch fit of the fouling from an hour of records goes from 106 s to 0.7 s with the same estimate. `FallingFilmEvaporator.native_propagator(nz, steam_bias, trend)` gives the filters a `propagate(t0, t1, x)` for their state layouts, `ExtendedKalmanFilter` and `MovingHorizonEstimator` take `propagate=`, and `monitor_fouling(..., integrator="auto")` uses it where it builds (1.6× there: the filter's time is now its finite-difference Jacobian and matrix exponential). `reference` also declares the banded Jacobian to SciPy's BDF above 64 cells (3.5× at 201). See `experiments/I16_native_evaporator/`.

- **A counter-current spray dryer** (roadmap v0.8, J13). `pinnrl.process.CounterCurrentDryer`: the air enters at the bottom against the falling droplets, so the steady state is a two-point boundary-value problem (`steady()`, by shooting on the air's state at the top; `balances()`, `stickiness_margin()`) and the transient a system of transport equations with characteristics both ways (`transient()`, the method of lines with first-order upwind along each family and BDF on the sparse Jacobian, from the grid's own steady state `steady_cells()`; `records()` for the thermocouples, the outlet humidity and the powder over time). `custom_pde(t_max, identify=[...], unknown_rate=...)` writes the four fields in `(z, t)` with the inlet air as time-series inputs, the steady profiles as the initial condition and each equation divided by its own scale (`residual_scales()`), with the curve's parameters or the wall loss trainable. `pinnrl.process.dryer.gordon_taylor` is the glass-transition formula both towers share. J13 finds the steady state twenty times the co-current solve and the transient a tenth of a second, a least-squares fit of three parameters from one transient in 10 s, and the PINN twin rejected by the misfit test on every run. See [Benchmarks](docs/benchmarks.md#the-counter-current-tower-experiment-j13).

- **The line twin** (roadmap v0.8, J10). `pinnrl.process.ProcessLine(passes, dryer)` chains falling-film passes in series (each pass's outlet is the next's feed) and hands the concentrate to a `SprayDryer` or `CounterCurrentDryer`, whose droplets take the concentrate's solids fraction and whose solids flow is the concentrate's; `ProcessLine.default()` is three standard tubes concentrating 10 % to 41 % into the pilot tower. `steady(t)`, `reference(t_max, nz, dryer_every, probe_heights)` (the passes by the method of lines through the compiled integrator, the dryer quasi-steady at every output time, with its thermocouples and humidity recorded), `records(ref)` and `propagate(std, t, samples)`, the linear propagation of each unit's uncertainty (fouling per pass, feed, any dryer or droplet attribute) to the concentrate, the powder's moisture and its stickiness margin with the share of the variance each source owns, checked by Monte Carlo. J10 finds that information flows downstream only, that the dryer's own records determine the powder two orders of magnitude better than propagation does, and that the first pass's fouling is one unknown with the feed's calibration. See [Benchmarks](docs/benchmarks.md#the-line-level-twin-experiment-j10).

### Changed
- `native.mlp_jets` no longer takes `first=` and `second=`; pass `derivatives=[(col,), (col, col)]`. The kernel's `pinn_jets_forward` and `pinn_jets_backward` take the multi-index streams instead of the first and parent lists (a compiled cache from 0.7.0 is rebuilt on first use).

## [0.7.0] — 2026-11-12

The process-twins release: classical estimators next to the PINN twin (moving-horizon estimation, a trend drift model, a fouling monitor with calibrated intervals), a plant-historian adapter and the dashboard's Process view, a spray-dryer tower with its stickiness margin, linear-Gaussian measurement design, an anchor constraint and a misfit test for learned closures, and an optional compiled kernel that halves the training step (threefold on the default network). It also fixes the weight gradient through layer normalization, which PyTorch's own layer gets wrong for losses with second derivatives ([pytorch/pytorch#204478](https://github.com/pytorch/pytorch/issues/204478)).

### Added
- **Moving-horizon estimation** (roadmap v0.7, J05b). `pinnrl.process.MovingHorizonEstimator(f, h, Q, R, horizon)` re-solves the last `horizon` records at every record: the state at the window's start and one disturbance per record for every state with process noise, by Gauss–Newton steps that are bounded linear least squares, with the arrival cost from an extended Kalman filter run alongside. `run(..., lower, upper, noise_lower, noise_upper, stride)` bounds the states and the disturbances (`noise_lower=0` for a fouling resistance that only grows) and solves every `stride`-th record. For a linear model without bounds it reproduces the Kalman filter for any horizon (tested). `ExtendedKalmanFilter.step` is the filter's single predict-and-update, which `run` and the estimator share.
- **A drift model and a prognosis for the filters** (J06). `augment_local_linear_trend(f, n_state, n_params)` appends a parameter as a level and a rate (the rate a random walk), which follows a steady drift without the lag or the over-wide band of a random-walk parameter; `time_to_threshold(value, rate, covariance, threshold)` turns an estimated level and rate into the time until a threshold is reached (median, central interval and the probability that it is reached at all, from draws of the ratio), the time to the next cleaning of a fouling monitor; `FilterResult.interval(level)` gives the Gaussian intervals of every state.
- **Historian adapter** (roadmap v0.7). `pinnrl.process.Historian.from_file` reads a plant-historian export, wide (a column per tag) or long (a row per reading, with an optional quality flag), from CSV (`,`, `;` or tab) or Parquet (needs `pyarrow`), with numeric or dated timestamps; unreadable and bad-quality readings are dropped. `Historian.apply(tag_map)` maps tags to the model with a dict or YAML tag map (unit conversion `gain`/`offset`, a `window`, resampling with `every` and `aggregate`: `interp`, `mean` or `last`) and returns `TwinData`: the inputs as `TimeSeries`, the sensors with their records attached, and `records()` on a common time grid for the filters.
- **A fouling monitor and the dashboard's Process view** (roadmap v0.7). `pinnrl.process.monitor_fouling(model, times, records, ...)` is the estimator J06 arrives at, packaged: an extended Kalman filter on a 51-cell evaporator model with the fouling as a level and a rate and, with `steam_bias_std`, the offset of the steam record as one more state; it returns a `FoulingMonitor` with the fouling and its band at every record, the hindsight estimate, the records against the filter's predictions, the prediction misfit and the time to a cleaning `threshold`. `monitor_from_historian(data)` and `monitor_from_files(export, tag_map)` run it on plant data, and `write_demo_export(folder)` writes a synthetic export with its tag map. The dashboard gains a **Process** tab that runs it from the two file paths and plots the trend, the band, the projected cleaning time with its interval and the outlet records. `FallingFilmEvaporator.fouling_state_space(nz, steam_bias=True)` adds the steam offset to the estimator's parameters.
- A guide, [Process twins](docs/process_twins.md): the units, the estimators and their intervals, plant data through the historian adapter, and the check on a learned closure.
- `DryingDroplet.record_misfit(times, mass, temperature, sigma_mass, sigma_temperature, closure=...)`: the reduced chi-square of a record under the ODE reference with a given drying-rate closure, the guard on a learned closure (J07c): about 1 when the closure explains the record, infinite when it breaks the model.
- **Bayesian measurement design** (roadmap v0.7, J09). `pinnrl.analysis.information`, `posterior_covariance(F, prior_std)`, `target_std`, `information_gain` and `greedy_design(candidates, noise, k, prior_std=..., base_information=..., target=...)`: the linear-Gaussian posterior of a set of measurements, which does not depend on the records, so a calibration (a tighter prior), a new sensor (a block of rows) and a lab sample (one row) are priced in the same currency before they are bought; greedy selection for a target's variance or for the log-determinant.
- **An anchor for unknown functions** (J07e). `UnknownFunction(anchor={"at": {input: x}, "value": v})` holds the function at `v` there exactly, by subtracting the network's own value at the point; with `monotone` it fixes the sign (a closure zero at equilibrium and non-negative above it, without a sigmoid that cannot reach zero). With a basis the constant mode is dropped. An anchored function starts at its anchor value.
- **The sensor misfit and a restart rule.** `pde.sensor_misfit(model, level=0.999)` (and `Sensor.misfit`, `pinnrl.pdes.sensor_misfit`) returns the chi-square of the sensor records under a network in units of each sensor's noise, with its acceptance limit: the test that caught every failed twin of J06 and J07b, and that a run can make without the truth. `pinnrl.training.train_with_restarts(pde, make_trainer, train, attempts=3)` trains, tests and restarts from the next seed while the test fails, returning the accepted run or the best of its attempts.
- **A spray-dryer tower** (roadmap v0.7, J11). `pinnrl.process.SprayDryer` couples the drying droplet to the air it dries in: a co-current plug flow at steady state with the water and energy balances of the air and a wall loss; `reference()` (5 ms), `balances()`, `records()` (air temperatures at probe heights, outlet humidity, powder moisture), `with_closure`, `operating_point` and `custom_pde()` (four fields along the residence time, the closure optionally an anchored monotone `UnknownFunction`).
- `SprayDryer.glass_transition(X)` (Gordon–Taylor) and `stickiness_margin()`, the particle temperature above its glass transition along the tower (J08).
- **A compiled kernel for the training step** (I11). `pinnrl.native` carries the first and pure second derivatives of a `tanh` multilayer perceptron forward through the layers and takes the weight gradient by one hand-written reverse pass, in C++ on Accelerate, compiled on first use and cached. `CustomPDE.build_trainer(derivatives="native")` (and `pinnrl-train --pde-file ... --derivatives native`) uses it for the residual and for the values at boundary and initial points: 10.6 → 5.4 ms a step on the heat benchmark, the same loss and gradients to rounding. Opt-in; it applies on macOS to feed-forward `tanh` networks with or without layer normalization (32 → 10.4 ms on the packaged default network), float32 on the CPU, equations given as text with first and pure second derivatives and no unknown functions, and falls back to autograd anywhere else (`pde.native_active(model)` says which). Its gradients cannot be differentiated again.
- Experiment I11 (and I01): one PINN step in PyTorch, C++ and Rust, with the time breakdown of a step.
- Experiments J09 (measurement design on the evaporator), J07e (the anchored closure), J11 (the closure at dryer scale) J08 (a soft sensor for the stickiness margin) and J12 (measurement and campaign design for the dryer).

### Fixed
- **Weight gradients through layer normalization.** `torch.nn.LayerNorm` (PyTorch 2.10) differentiates wrongly at third order: for a loss that contains second derivatives of the network with respect to its inputs, which is every residual with a `u_xx`, the weight gradient is off by 2–3 % in norm on a 4 × 64 network (cosine 0.9996 with the true gradient; 1–9 % in single directions against finite differences), while values, first-order residuals and their gradients are exact. The feed-forward, ResNet, autoencoder, attention and FNO networks now use `pinnrl.neural_networks.ExactLayerNorm`, the same function in elementary operations (same parameters and checkpoint keys, same cost per step), whose gradient matches finite differences to 1e-8. Runs with `layer_norm: true` (the packaged default) on second-order equations followed a slightly wrong descent direction before this; their results are not bit-reproducible after it.

### Changed
- **The package type-checks.** `uv run mypy` passes on `pinnrl` and runs in CI; `mypy` and `types-PyYAML` join the `dev` extra. Annotations were corrected throughout (optional defaults, array-or-sequence arguments, registered buffers); no behaviour changed.
- `FallingFilmEvaporator.reference(initial=...)` raises a `ValueError` for a string other than `"steady"`, and `TwinData.records()` for a sensor without records, where both failed with an unrelated error before.
- Experiments J06 (calibrated fouling intervals), J05b (moving-horizon estimation against the filter), J07c (the misfit guard on J07b's closures) and J07d (the free-form closure by shooting, the classical control).

## [0.6.0] — 2026-11-04

The richer-unknowns release: field-valued unknowns, coupled systems, measured inputs, sensor operators and non-dimensionalization, with the first process models of v0.7 (the falling-film evaporator, the drying droplet, an extended Kalman filter) and time-marching training. The inverse recipe changes: see *Changed*.

### Changed
- **PDE unknowns get no weight decay.** The scalar parameters identified in inverse mode and the weights of unknown functions form their own Adam parameter group with `weight_decay=0`. The configured decay still applies to the network. Decay on a physical parameter is a prior toward zero; with Adam's normalization it drove the weights of an unknown function to zero at the learning rate whenever the data gradient was weak, which flattened every recovered field to a constant (found in F09). A full rerun of F01 without the decay reproduces every cell, so the scalar results stand.
- **The inverse recipe is now documented as `weight_decay=0`, `gradient_clipping=0`.** D01 found and F01's full-grid rerun (`--clean`) confirms that the packaged network regularization was the 2 % floor of the identified heat diffusivity: with both off the floor is 0.1–0.2 % and the error follows the Cramér–Rao bound. The packaged defaults are unchanged (they are forward-fit defaults); the inverse-problem docs and the experiments state the clean settings.

### Added
- **Time-marching windows** (H04). `PDETrainer.train_windows(cutoffs, steps_per_window, lbfgs_steps=...)` trains on `[t0, cutoff]` for each cutoff in turn, the network and the identified unknowns carrying over; `pde.time_cutoff` restricts the collocation samplers, the observations and the sensor records to the window. The PINN remedy for the trivial solutions of K09 and the sharp transition of J07.
- **L-BFGS safeguard.** An L-BFGS step whose loss is not finite or exceeds the loss before the step tenfold is rolled back and the L-BFGS learning rate halved; after three such steps in a row the trainer returns to Adam. D01 and J02 saw the line search step to an unbounded loss on a network Adam had not yet smoothed.
- **Field-valued unknowns** (roadmap v0.6 item 1). `CustomPDE(unknown_functions={"alpha": {...}})` replaces a coefficient by an `UnknownFunction`, a small network of the coordinates and fields it depends on, used in the expressions like a parameter and differentiable with the subscript notation (`alpha_x`). Constraints are built into the output: `positive` (softplus), `bounds` (sigmoid) and `monotone` (non-negative weights on the paths from the chosen inputs). `initial` sets the constant start, `truth` the function the synthetic data come from, which `generate_synthetic_observations`, an exact solution that mentions the unknown, `pde.evaluate_unknown(..., truth=True)` and `pde.unknown_function_error` use. The weights join the inverse optimizer, the YAML spec (`to_dict`, `--pde-file`), the run folder (`unknown_functions.pt`) and `load_run`. `Fields` exposes `f.alpha`, `f.alpha_x` and `f.unknowns` to callable residuals.
- **Process models** (v0.7, J01): `pinnrl.process.FallingFilmEvaporator`, a falling-film evaporator tube (liquid flow and solids fraction transported along a heated tube, boiling-point elevation, fouling resistance, measured feed and steam signals) with a steady-state ODE solver, a method-of-lines dynamic solver (first-order upwind, BDF) and `custom_pde()` giving the same model as a `CustomPDE` with inputs, one-sided inlet conditions, scales, sensors and an optional unknown fouling function; `mol_rhs(nz)` exposes the method-of-lines right-hand side for stability analyses (K09), and `fouling_state_space(nz)` the interior states with the fouling resistance as a parameter, for estimators.
- **A drying droplet** (v0.7, J07): `pinnrl.process.DryingDroplet`, a droplet of a solids solution drying in hot air (Ranz–Marshall transfer, shrinkage by ideal mixing, a characteristic drying curve `f(X)` as the drying-rate closure) with an ODE reference and `custom_pde(unknown_rate=...)`, which makes the closure an `UnknownFunction` of the moisture, bounded to [0, 1] and increasing, for identification from mass and temperature records; `closure_from_record(times, mass, temperature)` reads the closure off a record point by point (the start J07b found necessary), and `UnknownFunction.fit(values, targets)` pre-trains any unknown function to such points.
- **Classical estimators** (v0.7, J05): `pinnrl.process.ExtendedKalmanFilter`, an EKF for a continuous-time model with finite-difference Jacobians, matrix-exponential covariance propagation, bounds on the state and a Rauch–Tung–Striebel smoother; `augment_random_walk` appends parameters to the state. On the evaporator a lumped filter tracks the fouling drift to 3.5 % in 0.2 s (experiment J05). Dirichlet conditions given as `{left: ...}` alone constrain that face only (an inlet).
- **Parametric surrogates** (K45): `CustomPDE(parametric={"alpha": (lo, hi)})` makes a parameter an input of the network, sampled over its range with the collocation points and usable in the expressions like a coordinate; conditions apply to the physical faces only. `pde.surrogate_misfit(model, x, t, y, thetas)` is the vectorized data misfit of the trained surrogate, the forward model for the swarm. Experiment K45: one surrogate covers the prior range to 0.2–2 % at a quarter to a half of the cost of a network per value, and the swarm on its misfit reproduces the closed-form region.
- `UnknownFunction(..., basis={"type": "cosine" | "legendre", "modes": n})`: a field as a linear combination of fixed modes of one input, with `fn.coefficients` and `fn.modes(values)` for mode-wise identifiability analyses.
- `pinnrl.benchmarks.heat_variable_reference(alpha, u0, ...)`: the heat equation with a coefficient varying in space and time, `u_t = (alpha(x, t) u_x)_x`, in conservative form by the method of lines (BDF), verified against the closed form for `alpha(t)`. `ReferenceSolution.interpolate(x, t)` and `.as_exact_solution()` make any reference field usable as a `CustomPDE` exact solution.
- **Coupled systems** (roadmap v0.6 item 2): `CustomPDE(boundary_conditions={field: {kind: options}})` gives each field of a system its own boundary conditions, and `field_weights={field: w}` weights a field's residual, initial and boundary errors in the loss. New catalogue entry `reaction_diffusion_pair` (two heat equations exchanging mass, closed form) as the two-field test case.
- **Measured inputs** (roadmap v0.6 item 3): `CustomPDE(inputs={"q": TimeSeries | {"path": "q.csv", ...}})` makes a recorded signal of `t` available by name in the equations (a forcing) and in boundary values, read at each point's time by linear interpolation and held outside the record. Boundary values (`dirichlet` `value`/`left`/`right`, `neumann` `value`) accept expressions in the coordinates, parameters and inputs. `TimeSeries.from_file` reads CSV (header row) and NPZ; relative paths in a `--pde-file` or `from_yaml` spec are taken from the file's folder; the run snapshot keeps the inputs by path.
- **Sensor operators** (roadmap v0.6 item 4). `CustomPDE(sensors=[...])` takes `PointSensor` (a probe at a fixed place read at given times), `BoundarySensor` (an expression such as `-alpha*u_x` on a face) and `IntegralSensor` (a weighted domain integral, or mean), each with the expression it reports, its own `noise`, a transport `delay` (the record stamped `t` reflects the state at `t - delay`) and a `weight`. Records enter the data loss as one misfit term per sensor; `pde.observe(seed)` fills them from the exact solution through the operators (with the true parameters), `sensor.set_values` attaches measurements, and `pinnrl-train --pde-file` records synthetic ones when the spec's sensors carry none. `pde.evaluate_expression(text, model, x, t)` evaluates any expression of the fields and derivatives with a network. In a normalized problem a sensor's misfit is divided by the reported field's scale (or an explicit `scale=`), so a flow sensor in kg/s and a fraction sensor weigh alike (found in J03). `sensor_jacobian(pde, parameters)` differentiates the closed-form records with respect to the parameters, so `fisher_information` gives the Cramér–Rao bound and condition number of a sensor layout before training.
- **Non-dimensionalization** (roadmap v0.6 item 5). `CustomPDE(scales={"T": (300.0, 50.0)})` records each field's offset and magnitude; `build_trainer(normalize=True)` (or `pinnrl-train --normalize`) maps the network's inputs from the domain to `[-1, 1]`, returns `offset + scale * net`, and takes the loss terms in those units (errors divided by the scale, the residual multiplied by the time span over the scale). `ModelConfig` gains `input_bounds`, `output_scale` and `output_offset`, which `PINNModel` applies as buffers, so a checkpoint and `load_run` carry them. A heat problem in millimetres, seconds and kelvin trains to a 2 K error instead of 248 K.
- Experiment F09 (`experiments/F09_field_unknowns/`): recovery of a drifting `alpha(t)` (linear and step), a centred bump `alpha(x)` and a two-layer `alpha(x)` on heat, 3 noise levels, 5 seeds, against the best constant; summarized in [Benchmarks](docs/benchmarks.md).

## [0.5.0] — 2026-10-26

### Changed
- The sampling study's default resampling interval (`StudySettings.resample_every`, `pinnrl-benchmark sampling --resample-every`) is 10 steps instead of 100, following B04.
- Exact Dirichlet targets (`dirichlet: {type: exact}`) are no longer evaluated under `no_grad`, so a trainable parameter that appears in the closed form receives its boundary-term gradient.

### Added
- **User-defined equations.** `pinnrl.CustomPDE` builds a trainable problem from its residual written as text (`"u_t + u*u_x - nu*u_xx"`, parsed by SymPy, every derivative by autograd) or as a Python callable over a `Fields` accessor (`f.u_xx`, `f.laplacian("u")`). It covers scalar PDEs, ODEs (a domain with only `t`), steady problems (no `t`), systems (one equation per field, `(N, k)` residuals), second order in time with `initial_velocity`, expression-valued initial and exact solutions, and identifiable parameters. `pde.build_trainer(arch, **training)` returns a `PDETrainer` with the packaged defaults; `pinnrl-train --pde-file spec.yaml` trains from a YAML specification, and the run snapshot rebuilds it in `load_run`. `sympy` becomes a dependency.
- **A catalogue of 42 equations** (`pinnrl.pdes.catalog`, `from_catalog("kdv_soliton")`): heat in 1-D to 5-D, wave, telegraph, Klein–Gordon, sine–Gordon, KdV, a beam, Schrödinger, Poisson in 2-D and 4-D, Helmholtz, Bratu, Burgers, Fisher–KPP, Allen–Cahn, Cahn–Hilliard, porous medium, Black–Scholes, a 3-state HJB equation, the logistic, oscillator, pendulum, Van der Pol, Lotka–Volterra, Lorenz, SIR and CSTR ODEs, a two-parameter KdV, Gray–Scott, Brusselator, shallow water and Stokes. Every closed-form solution in it is verified to zero its residual by `test_catalog.py`.
- Residual-based sampling uses the norm over the equations of a system, and `validate` compares every component the exact solution provides.
- **Theory pages** (`docs/theory/`): well-posedness and conditional stability, identifiability and conditioning, the Bayesian view and calibration, and the numerical-analysis bridge, with the conditions the inverse-modelling modules cite.
- **`pinnrl.analysis`**: `exact_sensitivities` (symbolic `du/dtheta` of a closed-form solution), `fisher_information` and `closed_form_bound` (the Cramér–Rao bound, correlation and eigen-directions of the Fisher matrix) as the exact reference for the conditioning diagnostics; `surrogate_sensitivities` computes the same Jacobian from a trained network by the implicit-function theorem (matrix-free Hessian blocks, damped conjugate gradient), for problems without a closed form; `loss_hessian_spectrum` (Lanczos with Hessian-vector products) and `tangent_kernel_spectrum` measure the conditioning of training itself.
- **`pinnrl.analysis.disturbance`**: `perturb_observations` (noise, bias, dropout, delay, outliers), `linear_response` (the first-order parameter shift), `stability_ratio` (error over residual on a dense independent sample) and `field_response`.
- **`pinnrl.uq`**: `laplace_posterior` (a Gaussian over the parameters from the surrogate's Fisher information), `sample_equivalence_region` (a cloud particle swarm that samples the set of parameters within the noise tolerance, with a dispersion diagnostic), `ensemble_summary`, `likelihood_weights`, and the metrics `coverage`, `mean_width`, `crps_gaussian`, `crps_samples`.
- `CustomPDE.build_trainer(..., model={...})` overrides keys of the architecture block (`hidden_dims`, `layer_norm`, ...).
- The identification baseline (roadmap v0.5 item 2): experiments F01 (heat α vs noise and count), F02 (joint KdV α, β), F03 (Burgers ν as log ν), F04 (initial guess), F05 (fixed probes) and F07 (profile likelihood), each against the Cramér–Rao bound; and the conditioning diagnostics (item 3): K01 (surrogate Fisher information vs the exact layer) and K03 (Hessian and tangent-kernel spectra). All in `experiments/`, summarized in [Benchmarks](docs/benchmarks.md), reviewed in `notebooks/06_identification_baseline.ipynb` and `notebooks/07_conditioning.ipynb`.
- The disturbance and stability suite (item 4): K05 (data disturbances vs the linear response), K06 (problem perturbations vs the exact response) and K07 (empirical stability constants); the uncertainty experiments (item 5): F06/K10 (coverage of ensemble, Laplace, Fisher and swarm intervals), K39 (the data weight from the noise model) and K46 (swarm sampling vs the Fisher ellipse), reviewed in `notebooks/08_stability_and_uncertainty.ipynb`; and the sampling follow-ups (item 6): B02, B03, B04 and B08. All summarized in [Benchmarks](docs/benchmarks.md).

## [0.4.0] — 2026-10-24

A correctness release. A physics audit, a code review and a clean-install release gate found bugs that changed results in earlier versions. **Results from 0.3.x on 2-D PDEs, the RL sampler, wave, KdV, Allen–Cahn, Cahn–Hilliard, Black–Scholes and pendulum should be recomputed.**

### Fixed: results change
- **2-D PDEs trained without their spatial operator.** n-D gradients and Laplacians were taken with respect to a column slice, so autograd returned zeros, and `heat_2d` and every 2-D PDE trained with `∇²u ≡ 0`. There is now one `PDEBase.compute_derivatives` with `_grad`/`laplacian` helpers.
- **The RL sampler (`--rl`, `strategy="adaptive"`) never learned.** Its DQN was never trained. In the trainer path the agent was never attached, so `--rl` ran uniform sampling. In the benchmark path every point collapsed to one corner of the domain. It is replaced by `ResidualBanditSampler`, an experimental contextual bandit that is verified to learn.
- **The bandit's replay batches ignored the seed.** They came from Python's unseeded `random`, so a bandit run with a fixed seed differed between processes. They now follow `torch.manual_seed`.
- **Exact solutions corrected and verified** against their PDE, IC and BCs: wave (standing, not travelling), convection (`u0(x − vt)`), KdV (soliton speed; `alpha`/`beta` now used), Allen–Cahn (√2 interface width; `reaction_rate` used), Cahn–Hilliard (`mobility`/`kappa` used; stationary kink), Black–Scholes (time to maturity, the real normal CDF, `strike` read), pendulum (nonlinear damped ODE; `damping` used; `θ'(0)` enforced), Burgers (Cole–Hopf for `A·sin(kπx)`; `viscosity` alias).
- **Boundary and initial conditions.**
  - Neumann now constrains `u_x`; it was a Dirichlet condition in disguise.
  - Periodic now matches `u` and `u_x` across faces; it used to fit `sin(2πx)`.
  - Unknown BC types raise instead of silently becoming zero.
  - The IC is no longer imposed on spatial boundaries.
  - `num_boundary_points`/`num_initial_points` are honoured.
  - Second-order-in-time PDEs enforce the initial velocity.
- **Adaptive weighting `lrw`** stepped with a stale extra gradient (`∇total + ∇L_initial`). It also gave a term with zero gradient (a constant loss, e.g. a PDE without boundary conditions) almost all the weight, which switched the residual off. Such terms now get weight 0.
- **The Well data was mapped wrongly.** The loader read keys the installed `the_well` doesn't produce, so every observation had `t = 0` and unit-square coordinates. It now uses the real time and space grids. The registry is rebuilt from each dataset's files, which corrects domains, `dt`, step counts and channel counts (`rayleigh_taylor_instability` has 4 channels, `viscoelastic_instability` 8). `euler_multi_quadrants_periodicBC` (not on the mirror) is removed, which leaves 11 datasets. A Well run's PDE now spans the time range of the data it loads, since trajectory length differs by file in five datasets. The run's `config.yaml` records that window, so `load_run` rebuilds it without reloading the data.
- **Breaking: the `fourier` network builds one hidden layer per `hidden_dims` entry**, like `feedforward`. It used to build one fewer. Fourier checkpoints from 0.3.x won't load.
- **Early-stopping patience** counted validations instead of epochs, so `patience: 100` meant about 1000 epochs.
- **Cosine schedule with warmup** never reached `min_lr`.
- **`generate_collocation_points`** returns exactly `n` points; 1-D used to round down to a perfect square. Tuple domains such as `(-1, 1)` are honoured.

### Fixed: crashes and installs
- `pip install pinnrl && pinnrl-dashboard` failed (`dash` was only in `[viz]`). `dash` is now a core dependency; `[viz]` is kept as an empty extra.
- `pinnrl-train` failed without `--config` (it looked for `src/config/config.yaml`), and crashed on non-Apple machines because the config hard-coded `device: mps`. Unavailable devices now fall back to CPU.
- `pinnrl-train --pde heat` was rejected: the short keys documented in the README now work alongside display names.
- `--collocation-distribution` was silently ignored.
- YAML numbers like `1e-7` were read as strings, which broke L-BFGS.
- Inverse mode crashed on list-valued parameters (`velocity: [1.0]`).
- RAD crashed on all-zero residuals; the bandit crashed when its policy share was 0 points.
- Exact solutions now hold for time domains not starting at 0.
- Networks crashed when an optional key (`omega_0`, `num_heads`, `latent_dim`, `modes`) was missing; the network's own default now applies.
- Dashboard:
  - the port retry never ran;
  - run titles were garbled (one run-name builder and parser now replaces four parsers);
  - the loss breakdown was truncated and shifted, and the learning rate was drawn as a loss curve;
  - 1-D solution surfaces were empty.

### Changed
- **`validate()`**: `l2_error` is now the relative L2 error `‖u − u*‖/‖u*‖` (it was an MSE), with new `mse`, `max_error` and `mean_error` keys.
- **One training loop:** `PDETrainer(model, pde, config, device=None, bandit_sampler=None)`, with `train(num_epochs=None, batch_size=None, num_points=None, experiment_dir=None, progress=True)` taking its defaults from the config. The `optimizer_config`, `viz_frequency`, `early_stopping_config` and `validation_frequency` constructor arguments are removed (use the config). The always-zero smoothness loss is removed.
- **One PDE registry:** `pinnrl.pdes.registry` (`PDE_SPECS`, `get_pde_spec`, `create_pde(name, config)`).
- **Modules:** plotting moves to `pinnrl.plots`; `pinnrl.utils` and `pinnrl.components` are removed (adaptive weights live in `pinnrl.training.adaptive_weights`). Legacy config classes (`EvaluationConfig`, `LoggingConfig`, `PathsConfig`, the duplicate `PDEConfig`) are removed. `rl_agent.py` is trimmed to the DQN used by the bandit.
- **`pinnrl-benchmark sampling`** is now a multi-seed study (uniform, stratified, uniform every 100 steps, RAD, RL bandit) at equal training steps. It records residual evaluations including sampler overhead and reports paired Wilcoxon tests; `--steps`/`--checkpoints` replace the single-seed `--pde/--epochs` harness.
- **Outputs** go to `./runs/` (was `experiments/`, which is now the tracked research folder). The dashboard gains `--no-browser`, and picks the next free port when the requested one is taken.
- **The Well:**
  - `--dataset` sets the mode to the dataset's recommendation unless `--mode` is given;
  - every registered dataset is `data_only` (none is governed by a shipped PDE);
  - the new `--dataset-steps` / `n_steps` argument (and the dashboard's "Time steps" field) sets how many time steps are read per trajectory: 101 by default, 11 for 3-D datasets;
  - the loader gathers only the sampled points, so a 3-D dataset no longer needs gigabytes of RAM.
- **Training:**
  - every `train()` call re-plans: the learning rate restarts from `training.learning_rate`, and the cosine schedule and `adam_lbfgs` switch epoch follow its `num_epochs`;
  - `history["loss_weights"]` holds one entry per epoch (it was per step, which truncated the loss-weight plot);
  - the L-BFGS phase uses the full batch;
  - adaptive-weight logs are DEBUG;
  - `pinnrl` no longer configures logging or the matplotlib backend at import.
- **Dependencies:** `gymnasium`, `pandas`, `seaborn`, `scikit-image` and `dash-bootstrap-components` are removed (nothing imported them).

### Added
- `PDETrainer.train_steps(num_steps, time_budget_s, sample_fn, resample_every, checkpoints, on_checkpoint)`, the same update as `train` for studies.
- RAD parameters `k`, `c`, `pool_factor` and `replacement` (Wu et al., 2023).
- `pinnrl.benchmarks.reference`: Burgers via Cole–Hopf, which reproduces Basdevant et al.'s (1986) `u_x(0, 1.6037/π) = −152.00516` for `ν = 0.01/π`, and Allen–Cahn via method of lines; Allen–Cahn gains the `x2_cos` initial condition.
- `pinnrl.training.train.build_model` and `load_run`; linear LR warmup.
- `tests/unit_tests/test_physics_consistency.py` (about 110 checks) and `scripts/verify_release.sh` (clean-wheel release gate).
- Documentation rewritten: concepts, equations, guides, applications (digital twins), research program, roadmap.

---

## [0.3.0] — 2026-05-03

> Note: the `v0.3.1` tag and GitHub release built this same 0.3.0 package; there is no 0.3.1 on PyPI. The RL-sampling and RAR accuracy claims below were not supported by the code (see 0.4.0).

First post-launch release. Bundles the v0.2 (docs + onboarding) and v0.3 (science features) milestones into a single PyPI cut, since v0.1.0 was the only previous public release.

### Added
- **Inverse problems** — `--mode inverse --identify alpha` jointly trains the network and any PDE parameter marked as trainable; synthetic noisy observations are generated from the analytical solution when no real data is supplied (`pinnrl/training/train.py`, `pinnrl/pdes/pde_base.py`).
- **Fourier Neural Operator architecture** (`fno`) — spectral convolutions adapted for point-wise PINN inputs (`pinnrl/neural_networks/fno.py`).
- **Residual-Adaptive Refinement (RAR) sampling** — `strategy="residual_based"` resamples a candidate pool by current PDE residual every step, dramatically improving convergence on shock problems (`pinnrl/pdes/pde_base.py`).
- **L-BFGS optimizer** and `adam_lbfgs` two-phase optimizer for late-stage convergence (`pinnrl/training/trainer.py`).
- **Configurable loss functions** — `loss_function: mse | mae | huber` per training run, with `huber_delta` knob.
- **Benchmark suite** — `pinnrl-benchmark fdm --pde heat|wave` runs a NumPy FDM baseline; `pinnrl-benchmark sampling --pde ... --strategies uniform stratified residual_based adaptive` trains a small PINN under each collocation strategy and reports L2/max/wall-time. Both subcommands accept `--csv` for downstream comparison (`pinnrl/benchmarks/`).
- **The Well dataset integration** — `pinnrl[well]` extra adds `WellDataset` streaming via Hugging Face plus a 12-entry registry (`active_matter`, `rayleigh_benard`, `MHD_64`, `gray_scott_reaction_diffusion`, …) with auto-filled PDE/architecture defaults. `data_only` and `data_augmented` training modes plus dataset-aware caching live in `pinnrl/datasets/`.
- **2D heat equation** — full `heat_2d` training validated end-to-end with FNO.
- **Dashboard upgrades** — live 3D solution and residual surfaces, dataset selector, parameter-identification panel, experiment comparison view.
- **`pinnrl-dashboard` console script** — replaces `python pinnrl/main.py`. Defaults to port 8050.
- **Notebooks** — `03_rl_vs_uniform_sampling.ipynb`, `04_well_dataset_quickstart.ipynb`, `05_inverse_problem.ipynb` (parameter identification on the heat equation).
- **MkDocs Material site** with API reference auto-generated via `mkdocstrings`, deployed via `.github/workflows/docs.yml`.

### Changed
- **Package name `src/` → `pinnrl/`.** All imports are now `from pinnrl.*`. Wheel built via hatchling with `packages = ["pinnrl"]`; `pinnrl/numerical_solvers/` excluded from the published artifact.
- `pinnrl-train` is the headless training CLI (`pinnrl.training.train:main`).
- `pinnrl-benchmark` is the new benchmark CLI (`pinnrl.benchmarks.cli:main`).
- README PyPI badge now reflects the actual published version.

### Fixed
- **Burgers residual** — `BurgersEquation.compute_residual` was reading derivatives under `dx1`/`d2x1`, but `compute_derivatives` stores 1-D derivatives as `dx` and exposes the Laplacian as `laplacian`. Both `.get()` calls fell through to zeros, so the convection (`u·u_x`) and diffusion (`ν·u_xx`) terms were silently zero — every Burgers PINN was unknowingly minimizing `u_t = 0` rather than the actual equation. Fixed in `pinnrl/pdes/burgers_equation.py`.
- **Active-matter dataset registry** — `output_dim` corrected from 5 to 11 to match the loader's actual field shape; `live_snapshot.npz` now collapses multi-channel outputs to channel 0 instead of crashing the visualization (`pinnrl/datasets/registry.py`, `pinnrl/training/trainer.py`).
- **Well cache key** — `_cache_file` now includes a hash of the resolved `base` path, so HF streaming and local mirrors no longer collide on the same `.npz` (`pinnrl/datasets/well_loader.py`).
- **`--mode` preservation** — `_apply_well_dataset_defaults` no longer overwrites a user-supplied `--mode inverse` with the dataset's `recommended_mode`; explicit user intent wins (`pinnrl/training/train.py`).

### Known issues
- `compute_loss` retains an autograd graph across iterations when used with `trainable_parameters` and most boundary-condition setups, blocking `pinnrl-train --mode inverse` for non-trivial setups. The `05_inverse_problem.ipynb` notebook sidesteps this by writing the loss inline. Tracked for v0.3.1.

---

## [0.2.0]

Skipped — milestone work (docs, MkDocs site, tutorials, PyPI launch post) shipped together with v0.3 in the 0.3.0 release.

---

## Pre-0.3 fixes (0.1.x)

### Fixed
- **Bug #1** — Architecture-specific config (`mapping_size`, `scale`, `omega_0`, `num_heads`, `latent_dim`) now correctly injected into `ModelConfig` from `config.yaml`
- **Bug #2** — Learning rate now correctly read from `training.optimizer_config.learning_rate` (was silently defaulting to 0.001 instead of 0.005)
- **Bug #3** — `InteractiveTrainer.create_pde()` now supports all 9 PDEs (KdV, Convection, Allen-Cahn, Cahn-Hilliard, Black-Scholes were missing)
- **Bug #4** — `update_pde_params()` now uses `pde_name_to_key` for correct config lookup
- **Bug #5** — `create_config()` pde_key extraction now handles multi-word PDE names correctly
- **Bug #8** — Removed dead `create_network()` function referencing non-existent `SirenNetwork`
- **Bug #9** — `FeedForwardNetwork` now creates a new activation module instance per layer (was sharing one instance — invalid in PyTorch)
- **Bug #10** — `requirements.txt`: replaced obsolete `gym>=0.21.0` with `gymnasium>=0.26.0`
- **Bug #12** — `config.yaml` loss weights key renamed `pde` → `residual`; `Config._load_config()` normalizes on load
- **Bug #13** — All architecture dropout defaults set to `0.0` in `config.yaml` (dropout conflicts with PINN residual convergence)
- **Bug #14** — `AutoEncoder` restructured for PINN use: decoder now maps `latent_dim → output_dim` instead of `latent_dim → input_dim`
- `base_network.py` — `torch.load(..., weights_only=False)` for PyTorch ≥ 2.6 compatibility

### Changed
- `.gitignore` — expanded to cover `uv.lock` artifacts, notebook output images, generated docs, and model weight extensions
- `config.yaml` — removed from `.gitignore` (should be tracked as it is the primary config)

---

## [0.0.1] — 2025-04-01

Initial private research prototype.

- PINNs for Heat, Wave, Burgers, Pendulum equations
- FeedForward, ResNet, SIREN, Fourier, Attention, Autoencoder architectures
- Tkinter interactive trainer GUI
- Dash training dashboard
- DQN-based RL collocation agent (experimental)
