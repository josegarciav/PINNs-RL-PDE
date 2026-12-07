# D10: a least-squares optimizer for physics-informed losses

**Question.** How far below Adam and L-BFGS does an optimizer get, per second on one CPU core, when it uses the fact that a PINN loss is a sum of squares? And which of the first ideas of [PLAN.md](PLAN.md) add to that?

$$
L(\theta) = \tfrac12 \lVert r(\theta) \rVert^2, \qquad J = \frac{\partial r}{\partial \theta}, \qquad \delta = -(J^\top J + \lambda I)^{-1} J^\top r
$$

- **$r$**: the stacked residuals of the equation, the initial condition and the boundary condition, one row per point.
- **$\lambda$**: the damping. Large $\lambda$ gives a short gradient step, small $\lambda$ a Gauss–Newton step.
- **$\varepsilon(T)$**: the relative $L_2$ error against the exact or reference solution after $T$ seconds of optimization.

## Setup

- **Equations**: heat ($u_t = 0.1\,u_{xx}$), Burgers ($\nu = 0.01/\pi$), the KdV soliton.
- **Fronts** (the last table only):
  - **Allen–Cahn**: $u_t = 2 \cdot 10^{-4}\, u_{xx} + u - u^3$ on $[-1, 1] \times [0, 5]$, $u_0 = x^2 \cos \pi x$, $u(\pm 1, t) = -1$. Reference: method of lines on a grid 32 times finer than the 257 by 101 output grid, RK45 at a relative tolerance of $10^{-9}$.
  - **Sharp Burgers**: $\nu = 0.003/\pi$: the usual front 3.3 times thinner. Reference: Cole–Hopf on a 513 by 101 grid.
- **Network**: 3 hidden layers of 32, tanh, 2,241 weights, inputs scaled to $[-1, 1]$.
- **Rows**: 2,000 collocation points, 256 initial, 256 boundary, redrawn every few steps. Weights 10 on the initial and boundary terms.
- **Machine**: Apple M4, one thread, double precision, plain PyTorch. 60 s per run, 3 seeds, nothing else running.
- **Clock**: optimization time only. Reading the error is not charged.

Methods:

1. **Levenberg–Marquardt**: dense $J$ by one gradient per point, Cholesky, Nielsen's damping rule.
2. **M1**: the same step with $\lambda$ set from the linearization error, plus one correction that reuses the factorization.
3. **M4**: block Kaczmarz. Blocks of 32 or 128 rows drawn in proportion to their squared residual, each solved exactly.
4. **M5**: variable projection. The last layer is solved by linear least squares at every step; the hidden weights step on the projected Jacobian. Two starts: from the first step, and after 60 plain steps.
5. **M6**: continuation. Levenberg–Marquardt while the viscosity moves from 0.1 to the target in 4, 8 or 16 geometric stages. Burgers only.
6. **M3**: training as filtering. An extended Kalman filter over a stream of fresh batches of 64 or 256 rows, never revisited, carrying the full covariance $P$ of the weights:
   $K = P J^\top (J P J^\top + I)^{-1}$, $\theta \leftarrow \theta - K r$, $P \leftarrow (P - K J P)/0.995$.
   - **Hybrid**: Levenberg–Marquardt for 20 s, then the filter from those weights with $P$ at its prior.
   - **Hybrid, warm**: the same with $P$ started at $(J^\top J + I)^{-1}$ on one full sample at the switch.
   - **Covariance per layer**: $P$ kept only within each layer (4 blocks, the largest 1,056 weights), one shared $J P J^\top + I$.
   - **Covariance per neuron**: $P$ kept only among the weights that enter one neuron (97 blocks of at most 33).
   - **Forgetting**: $f = 0.95$, $0.98$, $0.9$, $0.999$ in place of $0.995$; and a **growing memory**, $f_k = 1 - 1/\max(20,\, k/25)$ at step $k$: the filter remembers 1 batch in 25 of those it has seen, and never fewer than 20.
   - **Low rank**: no $n \times n$ matrix. The information is kept as $P^{-1} = c\,I + V \operatorname{diag}(s^2) V^\top$ with $V$ orthonormal, $n \times k$. Each batch adds $J^\top J$ through one SVD of a $(k + 64)$-square matrix and keeps the $k$ strongest directions. Cost per step $n k (k + 64)$ against $n^2 \cdot 64$.
7. **M8**: multipliers. Initial and boundary rows as constraints with an augmented Lagrangian at penalty 1, inside Levenberg–Marquardt. Its control is Levenberg–Marquardt at loss weights 1.
8. **Baselines**: Adam at $10^{-3}$, L-BFGS (strong Wolfe), Adam for 30 % of the budget then L-BFGS.
9. **Self-scaled quasi-Newton** (Urbán, Stefanou and Pons, 2024, arXiv 2405.04230): Adam for 30 % of the budget, then a dense inverse Hessian $H$ with a strong Wolfe line search on all 2,512 rows, redrawn every 500 steps:
   $H \leftarrow \tfrac{1}{\tau}\big(H - \tfrac{H y\, y^\top H}{y^\top H y} + \phi\, v v^\top\big) + \tfrac{s s^\top}{y^\top s}$, $\quad v = \sqrt{y^\top H y}\,\big(\tfrac{s}{y^\top s} - \tfrac{H y}{y^\top H y}\big)$.
   - **$s$, $y$**: the step and the change of the gradient.
   - **$\tau$**: the scaling, at most 1. Dividing by it widens $H$.
   - **$\phi$**: the member of the Broyden family.
   - **Self-scaled BFGS**: $\phi = 1$ and $\tau = \min(1, y^\top s / s^\top H^{-1} s)$ (the paper's eq. 11).
   - **Self-scaled Broyden**: $\tau$ and $\phi$ both from the step (eqs. 13–23).
   - **Our additions**: $H = (s^\top y / y^\top y)\, I$ at the first update; $H = I$ again after a failed line search.
   - **Adam first**: for 30 % of the budget as in the paper, for 10 s, or not at all.
   - **After the filter**: the growing-memory filter for 30 s, then self-scaled Broyden from its weights. $H$ starts from the scaled identity, or from the filter's $P$ scaled by $s^\top y / y^\top P y$.

```bash
D=experiments/D10_least_squares_optimizer
python $D/run.py --budget 60 --seeds 3 --methods lm flow block32 block128 varpro varpro60 \
    continue4 continue8 continue16 filter64 filter256 al lm_w1 adam lbfgs adam_lbfgs
python $D/run.py --budget 180 --seeds 3 --out $D/results/long \
    --methods lm filter64 lmfilter20 lmfilter20w dfilter64layer dfilter64node sfilter64r64 adam_lbfgs
python $D/run.py --budget 600 --seeds 2 --width 64 --depth 4 --every 10 --out $D/results/wide \
    --methods lm dfilter64layer sfilter64r64 adam_lbfgs
python $D/plot.py && python $D/plot.py $D/results/long/runs_3x32.json
python $D/plot.py $D/results/wide/runs_4x64.json
python $D/run.py --budget 180 --seeds 3 --methods lm filter64 filter64f95 filter64g25 --out $D/results/forget
python $D/run.py --budget 300 --seeds 1 --width 64 --depth 4 --every 10 --out $D/results/wide_grow \
    --methods lm filter64g25 sfilter64r64g25
python $D/run.py --budget 180 --seeds 3 --out $D/results/baselines \
    --methods lm filter64g25 adam_ssbroyden adam_ssbfgs adam_lbfgs \
    adam10_ssbroyden adam0_ssbroyden filter_ss30 filter_ss30p filter64g25m adam0_ssbroydenf
python $D/plot.py $D/results/baselines/runs_3x32.json $D/results/baselines/runs_3x32.png \
    lm,filter64g25,filter_ss30,adam0_ssbroyden,adam10_ssbroyden,adam_ssbroyden,adam_lbfgs
python $D/run.py --budget 180 --seeds 3 --problems allen_cahn --out $D/results/fronts \
    --methods lm filter64g25 filter64g25m adam0_ssbroyden adam0_ssbroydenf adam10_ssbroyden \
    adam_ssbroyden adam_lbfgs
python $D/run.py --budget 180 --seeds 3 --problems burgers_sharp --out $D/results/fronts \
    --methods lm filter64g25 filter64g25m adam0_ssbroyden adam10_ssbroyden
python $D/plot.py $D/results/fronts/runs_3x32.json
python $D/run.py --budget 180 --seeds 3 --out $D/results/baselines \
    --methods lmrad adam0_ssbroydenrad filter64g25t filter64g25tradw filter64g25xg4
python $D/run.py --budget 180 --seeds 3 --problems allen_cahn burgers_sharp --out $D/results/fronts \
    --methods lmrad adam0_ssbroydenrad filter64g25t filter64g25tradw filter64g25xg4
python $D/bar.py filter64g25 filter64g25tradw filter64g25xg4
python $D/run.py --by-steps --budget 6000 --every 250 --seeds 1 --problems burgers_sharp \
    --methods filter64g25xg4@hard --out $D/results/screens/burgers_sharp_filter64g25xg4_hard
```

Names of the later methods (findings 53–62):

- **`lmrad`, `adam0_ssbroydenrad`**: the method on points redrawn from the residual (RAD).
- **`filter64g25`**: the filter, batches of 64, growing memory. Then, in this order:
  - **`t`**: the step limit on the change in $u$.
  - **`xg4`**: equation rows chosen by residual and uncertainty from 4 times as many. **`x4`**: by information alone. **`xr4`**: the largest residuals. **`xg2p8`**: 2 times as many, screened from 8.
  - **`rad`, `radw`**: rows drawn from a residual pool; `w` weights them back to the uniform loss.
  - **`a20`**: the mean of the last twentieth of the weights is graded.
- **`@hard`**: the initial and boundary data built into the network. **`@hardic`**: the initial line only. **`@sin`**: $\sin$ in place of $\tanh$. Joined by `+`.
- **`--by-steps`**: the budget and `--every` count steps, not seconds. A run is then the same on any machine.
- **`bar.py`**: a method's error over the best baseline's at each reading.

Names and scripts of findings 63–73:

- **`@hardx`**: as `@hard`, with the slope on the right side built in as well (KdV's third condition). **`@hardxl`**: the slope on the left side instead, the control.
- **`@chain4w15`**: four local networks of width 15 in time, in place of one network (finding 67).
- **`rfilter64g25`**: the filter with $P$ carried as a square root. **`ifilter64g25`**: in information form. **`c8`**, **`c16`**, **`c20`**, **`c24`** after the batch size: the cap on a variance at $10^{8}$ to $10^{24}$ times the prior (finding 72).
- **`g10`, `g5`, `g2`**: the memory grows to one batch in 10, 5 or 2 of those seen, in place of 25.
- **`u64w10`** after `g25`: 16 rows of each batch are measured values of $u$ from a coarse solve on 64 cells, weighted 10 (finding 66); **`o`** takes the exact solution instead (the oracle).
- **`screens.py [TEXT ...] [--window LO HI]`**: the late error of every run by steps, per equation.
- **`coarse.py`**: the coarse solve of the linearized error equation (imported). **`defect.py PROBLEM METHOD STEPS EVERY`**: its error against the true error along a run. **`correct.py`**: one correction step from it.
- **`late.py PROBLEM METHOD STEPS EVERY`**: error, residual and data misfit along a run.
- **`tail.py PROBLEM METHOD STEPS EVERY`**: the mean of $u$ over the last part of a run (finding 69).
- **`bars.py PROBLEM METHOD STEPS EVERY`**: error bars from the filter's covariance against the true error (finding 70).

## Results

Median $\varepsilon(T)$ over 3 seeds, with the range.

- **Last 10 s, mean**: the geometric mean of the readings in the last sixth of the run. On Burgers one reading can differ from the next by a factor of 5 as the points are redrawn, so this column is the steadier summary.

### 60 seconds

| Equation | Method | 10 s | 30 s | 60 s | Last 10 s, mean | Steps |
|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 2.7e-05 (2e-05–4e-05) | 2.8e-06 (1e-06–5e-06) | 6.2e-07 (5e-07–2e-06) | 8.6e-07 | 421 |
| heat | M1 damping set by the linearization error | 4.5e-05 (4e-05–8e-05) | 3.5e-06 (3e-06–4e-06) | 1.6e-06 (7e-07–2e-06) | 1.8e-06 | 358 |
| heat | M5 last layer solved, after 60 plain steps | 7.6e-05 (7e-05–2e-04) | 2.9e-08 (2e-08–3e-08) | 4.9e-09 (3e-09–6e-09) | 5.4e-09 | 249 |
| heat | M5 last layer solved, from the start | 3.8e-07 (1e-07–5e-07) | 3.2e-08 (2e-08–5e-08) | 1.1e-08 (9e-09–1e-08) | 1.2e-08 | 346 |
| heat | M4 blocks of 128 rows | 3.2e-04 (2e-04–5e-04) | 3.1e-04 (2e-04–5e-04) | 2.3e-04 (9e-05–3e-04) | 3.0e-04 | 7491 |
| heat | M4 blocks of 32 rows | 1.5e-03 (1e-03–2e-03) | 1.7e-03 (1e-03–3e-03) | 1.5e-03 (1e-03–2e-03) | 1.4e-03 | 14189 |
| heat | M3 Kalman filter, batches of 64 | 2.3e-04 (2e-04–3e-04) | 1.5e-05 (1e-05–2e-05) | 4.4e-07 (4e-07–5e-07) | 5.8e-07 | 3713 |
| heat | M3 Kalman filter, batches of 256 | 2.3e-04 (2e-04–3e-04) | 3.7e-05 (4e-05–4e-05) | 4.1e-06 (3e-06–4e-06) | 4.8e-06 | 2032 |
| heat | M8 multipliers, penalty 1 | 4.3e-05 (4e-05–1e-04) | 9.9e-06 (8e-06–1e-05) | 1.7e-06 (2e-06–4e-06) | 2.3e-06 | 508 |
| heat | Levenberg–Marquardt, loss weights 1 | 1.8e-05 (1e-05–3e-05) | 1.8e-06 (1e-06–2e-06) | 4.3e-07 (4e-07–6e-07) | 4.7e-07 | 518 |
| heat | Adam, then L-BFGS | 2.5e-03 (2e-03–3e-03) | 1.0e-04 (1e-04–1e-04) | 7.6e-05 (6e-05–9e-05) | 7.5e-05 | 4283 |
| heat | L-BFGS | 1.4e-04 (1e-04–2e-04) | 8.6e-05 (8e-05–1e-04) | 7.8e-05 (7e-05–1e-04) | 7.8e-05 | 7517 |
| heat | Adam | 2.5e-03 (2e-03–3e-03) | 6.8e-04 (5e-04–2e-03) | 5.7e-04 (4e-04–6e-03) | 8.9e-04 | 14418 |
| burgers | Levenberg–Marquardt | 9.2e-02 (4e-02–2e-01) | 3.0e-03 (3e-03–4e-03) | 4.5e-03 (3e-03–8e-03) | 3.6e-03 | 403 |
| burgers | M1 damping set by the linearization error | 9.8e-02 (4e-02–1e-01) | 1.0e-02 (6e-03–2e-02) | 3.3e-03 (3e-03–7e-03) | 2.7e-03 | 399 |
| burgers | M5 last layer solved, after 60 plain steps | 1.3e-01 (1e-01–2e-01) | 1.9e-02 (1e-02–2e-02) | 5.3e-03 (1e-03–7e-03) | 4.1e-03 | 194 |
| burgers | M5 last layer solved, from the start | 4.9e-01 (5e-01–5e-01) | 4.8e-01 (5e-01–5e-01) | 4.7e-01 (4e-01–5e-01) | 4.7e-01 | 137 |
| burgers | M4 blocks of 128 rows | 1.9e-01 (2e-01–4e-01) | 1.7e-01 (1e-01–3e-01) | 1.4e-01 (1e-01–2e-01) | 1.4e-01 | 7124 |
| burgers | M4 blocks of 32 rows | 4.0e-01 (4e-01–4e-01) | 3.5e-01 (3e-01–4e-01) | 3.6e-01 (3e-01–4e-01) | 3.5e-01 | 13916 |
| burgers | M6 viscosity in 4 stages | 2.2e-01 (2e-01–2e-01) | 1.7e-03 (1e-03–4e-03) | 3.2e-03 (2e-04–7e-03) | 1.2e-03 | 453 |
| burgers | M6 viscosity in 8 stages | 1.4e-01 (1e-01–1e-01) | 2.4e-03 (1e-03–4e-03) | 2.7e-03 (1e-03–3e-03) | 1.7e-03 | 456 |
| burgers | M6 viscosity in 16 stages | 1.8e-01 (2e-01–2e-01) | 2.5e-03 (1e-03–5e-03) | 1.1e-03 (1e-03–3e-03) | 1.3e-03 | 460 |
| burgers | M3 Kalman filter, batches of 64 | 2.3e-01 (2e-01–3e-01) | 4.0e-02 (6e-03–1e-01) | 4.2e-04 (3e-04–1e-03) | 1.7e-03 | 3663 |
| burgers | M3 Kalman filter, batches of 256 | 1.2e-01 (8e-02–2e-01) | 2.5e-02 (1e-02–1e-01) | 1.7e-03 (1e-03–4e-03) | 1.9e-03 | 1976 |
| burgers | M8 multipliers, penalty 1 | 1.5e-01 (1e-01–2e-01) | 1.4e-02 (1e-02–1e-02) | 1.6e-03 (1e-03–2e-03) | 1.9e-03 | 452 |
| burgers | Levenberg–Marquardt, loss weights 1 | 9.8e-02 (5e-02–2e-01) | 9.1e-03 (5e-03–1e-02) | 1.9e-03 (1e-03–2e-03) | 2.0e-03 | 453 |
| burgers | Adam, then L-BFGS | 3.3e-01 (3e-01–4e-01) | 2.7e-02 (2e-02–9e-02) | 1.4e-02 (8e-03–2e-02) | 1.3e-02 | 4108 |
| burgers | L-BFGS | 2.7e-01 (8e-02–4e-01) | 1.4e-01 (6e-02–5e-01) | 2.2e-02 (5e-03–4e-01) | 3.9e-02 | 564 |
| burgers | Adam | 3.3e-01 (3e-01–4e-01) | 1.3e-01 (5e-02–2e-01) | 4.5e-02 (3e-02–1e-01) | 4.2e-02 | 13937 |
| kdv | Levenberg–Marquardt | 2.0e-04 (1e-04–5e-04) | 9.9e-06 (6e-06–1e-05) | 6.0e-06 (3e-06–6e-06) | 6.4e-06 | 365 |
| kdv | M1 damping set by the linearization error | 7.5e-04 (2e-04–2e-03) | 2.9e-05 (3e-05–6e-05) | 1.1e-05 (7e-06–1e-05) | 1.2e-05 | 325 |
| kdv | M5 last layer solved, after 60 plain steps | 4.5e-04 (3e-04–2e-03) | 7.4e-05 (1e-05–9e-05) | 6.6e-06 (4e-06–1e-05) | 7.3e-06 | 140 |
| kdv | M5 last layer solved, from the start | 5.1e-01 (4e-01–6e-01) | 5.0e-01 (4e-01–6e-01) | 4.8e-01 (4e-01–6e-01) | 4.8e-01 | 184 |
| kdv | M4 blocks of 128 rows | 2.7e-03 (2e-03–4e-03) | 2.4e-03 (2e-03–4e-03) | 2.3e-03 (2e-03–4e-03) | 2.3e-03 | 5163 |
| kdv | M4 blocks of 32 rows | 7.9e-03 (5e-03–1e-02) | 5.0e-03 (4e-03–8e-03) | 4.7e-03 (4e-03–6e-03) | 4.8e-03 | 9549 |
| kdv | M3 Kalman filter, batches of 64 | 9.8e-03 (7e-03–1e-02) | 5.0e-04 (3e-04–6e-04) | 1.3e-05 (1e-05–2e-05) | 1.8e-05 | 3047 |
| kdv | M3 Kalman filter, batches of 256 | 7.7e-03 (6e-03–1e-02) | 1.0e-03 (1e-03–1e-03) | 1.1e-04 (8e-05–1e-04) | 1.4e-04 | 1619 |
| kdv | M8 multipliers, penalty 1 | 1.8e-03 (2e-03–4e-03) | 3.9e-04 (2e-04–4e-04) | 9.7e-05 (7e-05–2e-04) | 1.2e-04 | 367 |
| kdv | Levenberg–Marquardt, loss weights 1 | 4.7e-05 (3e-05–1e-04) | 7.1e-06 (3e-06–1e-05) | 2.4e-06 (6e-07–3e-06) | 2.6e-06 | 369 |
| kdv | Adam, then L-BFGS | 1.2e-01 (1e-01–3e-01) | 2.7e-03 (3e-03–3e-03) | 1.3e-03 (1e-03–1e-03) | 1.3e-03 | 1155 |
| kdv | L-BFGS | 4.2e-03 (4e-03–5e-03) | 2.1e-03 (2e-03–3e-03) | 2.0e-03 (2e-03–2e-03) | 2.0e-03 | 1961 |
| kdv | Adam | 7.3e-02 (3e-02–8e-02) | 1.7e-02 (2e-02–2e-02) | 3.8e-03 (3e-03–5e-03) | 4.2e-03 | 8925 |

### 180 seconds

| Equation | Method | 10 s | 30 s | 60 s | 120 s | Last 30 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 2.2e-05 (1e-05–3e-05) | 2.2e-06 (2e-06–4e-06) | 5.7e-07 (5e-07–1e-06) | 1.6e-07 (1e-07–4e-07) | 1.1e-07 | 1428 |
| heat | M3 Kalman filter, batches of 64 | 2.5e-04 (2e-04–3e-04) | 1.4e-05 (1e-05–2e-05) | 4.4e-07 (4e-07–5e-07) | 1.4e-09 (1e-09–5e-09) | 1.5e-09 | 11071 |
| heat | Levenberg–Marquardt for 20 s, then the filter | 2.4e-05 (1e-05–4e-05) | 3.3e-06 (2e-06–3e-06) | 2.0e-06 (2e-06–3e-06) | 5.8e-09 (4e-09–7e-09) | 1.8e-09 | 9841 |
| heat | The same, covariance started from the last linearization | 2.4e-05 (1e-05–4e-05) | 3.3e-06 (2e-06–3e-06) | 2.6e-06 (2e-06–3e-06) | 1.7e-08 (2e-08–2e-08) | 2.2e-09 | 8737 |
| heat | M3 filter, covariance per layer | 1.1e-04 (1e-04–2e-04) | 2.1e-06 (2e-06–3e-06) | 1.5e-08 (1e-08–2e-08) | 3.8e-09 (3e-09–5e-09) | 1.6e-09 | 17017 |
| heat | M3 filter, 64 directions kept | 7.7e-05 (7e-05–1e-04) | 1.5e-06 (1e-06–2e-06) | 1.1e-06 (7e-07–1e-06) | 4.9e-07 (4e-07–1e-06) | 4.5e-07 | 22318 |
| heat | M3 filter, covariance per neuron | 5.1e-04 (5e-04–6e-04) | 5.1e-05 (3e-05–7e-05) | 2.6e-05 (7e-06–3e-05) | 7.6e-06 (5e-06–2e-05) | 4.8e-06 | 20780 |
| heat | Adam, then L-BFGS | 8.4e-03 (3e-03–1e-02) | 6.6e-04 (5e-04–7e-04) | 1.2e-04 (9e-05–1e-04) | 5.7e-05 (5e-05–8e-05) | 5.2e-05 | 14811 |
| burgers | Levenberg–Marquardt | 4.3e-02 (3e-02–1e-01) | 4.8e-03 (3e-03–8e-03) | 2.8e-03 (3e-03–5e-03) | 1.3e-03 (9e-04–3e-03) | 1.3e-03 | 1333 |
| burgers | M3 Kalman filter, batches of 64 | 2.3e-01 (2e-01–3e-01) | 3.8e-02 (6e-03–1e-01) | 4.8e-04 (3e-04–1e-03) | 3.8e-05 (3e-05–2e-04) | 2.0e-05 | 11020 |
| burgers | Levenberg–Marquardt for 20 s, then the filter | 5.7e-02 (2e-02–1e-01) | 2.2e-03 (1e-03–7e-03) | 2.1e-04 (2e-04–4e-04) | 3.1e-05 (2e-05–1e-04) | 2.8e-05 | 9729 |
| burgers | The same, covariance started from the last linearization | 4.8e-02 (2e-02–1e-01) | 2.5e-03 (2e-03–4e-03) | 3.3e-04 (3e-04–5e-04) | 1.4e-04 (5e-05–2e-04) | 3.9e-05 | 8164 |
| burgers | M3 filter, covariance per layer | 7.0e-02 (5e-02–1e-01) | 7.7e-03 (5e-03–9e-03) | 1.7e-03 (1e-03–3e-03) | 4.3e-04 (3e-04–8e-04) | 4.0e-04 | 16554 |
| burgers | M3 filter, 64 directions kept | 2.0e-01 (7e-02–2e-01) | 1.5e-02 (1e-02–2e-02) | 1.8e-03 (2e-03–2e-03) | 7.7e-04 (5e-04–1e-03) | 9.1e-04 | 21724 |
| burgers | M3 filter, covariance per neuron | 2.1e-01 (2e-01–3e-01) | 1.2e-01 (3e-02–2e-01) | 1.1e-01 (3e-02–3e-01) | 9.1e-01 (2e-02–9e-01) | 9.8e-01 | 20949 |
| burgers | Adam, then L-BFGS | 3.1e-01 (3e-01–4e-01) | 7.0e-02 (4e-02–2e-01) | 4.0e-02 (2e-02–1e-01) | 8.7e-03 (2e-03–2e-02) | 7.0e-03 | 14839 |
| kdv | Levenberg–Marquardt | 1.5e-04 (1e-04–5e-04) | 9.9e-06 (6e-06–1e-05) | 4.8e-06 (2e-06–6e-06) | 1.5e-06 (6e-07–2e-06) | 9.6e-07 | 1071 |
| kdv | M3 Kalman filter, batches of 64 | 9.8e-03 (7e-03–1e-02) | 5.0e-04 (3e-04–6e-04) | 1.3e-05 (1e-05–2e-05) | 2.3e-07 (9e-08–2e-07) | 1.0e-07 | 9029 |
| kdv | Levenberg–Marquardt for 20 s, then the filter | 1.4e-04 (1e-04–5e-04) | 1.5e-05 (1e-05–2e-05) | 1.5e-05 (1e-05–2e-05) | 2.6e-07 (2e-07–5e-07) | 1.1e-07 | 8008 |
| kdv | The same, covariance started from the last linearization | 1.5e-04 (1e-04–6e-04) | 2.2e-05 (1e-05–3e-05) | 2.0e-05 (1e-05–2e-05) | 1.2e-06 (7e-07–5e-06) | 1.9e-07 | 6114 |
| kdv | M3 filter, covariance per layer | 4.4e-03 (3e-03–6e-03) | 1.1e-04 (7e-05–2e-04) | 2.2e-06 (2e-06–4e-06) | 2.9e-08 (2e-08–6e-08) | 4.2e-09 | 12608 |
| kdv | M3 filter, 64 directions kept | 1.9e-03 (1e-03–2e-03) | 3.7e-05 (3e-05–1e-04) | 1.8e-05 (4e-06–3e-05) | 1.2e-05 (3e-06–1e-05) | 6.5e-06 | 15923 |
| kdv | M3 filter, covariance per neuron | 1.1e-02 (7e-03–2e-02) | 1.1e-03 (1e-03–2e-03) | 5.4e-04 (3e-04–1e-03) | 1.1e-04 (1e-04–1e-03) | 9.5e-05 | 14694 |
| kdv | Adam, then L-BFGS | 1.2e-01 (1e-01–2e-01) | 3.4e-02 (2e-02–6e-02) | 3.8e-03 (3e-03–4e-03) | 1.1e-03 (8e-04–1e-03) | 9.8e-04 | 3869 |

### A larger network, 600 seconds

4 hidden layers of 64, 12,737 weights (I17's network), 2 seeds, the error read every 10 s.

| Equation | Method | 30 s | 60 s | 180 s | 300 s | Last 100 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 1.2e-04 (1e-04–1e-04) | 2.2e-05 (2e-05–2e-05) | 2.1e-06 (2e-06–2e-06) | 6.5e-07 (6e-07–7e-07) | 3.4e-07 | 853 |
| heat | M3 filter, covariance per layer | 1.2e-03 (1e-03–1e-03) | 5.3e-04 (4e-04–7e-04) | 1.3e-04 (1e-04–1e-04) | 7.8e-05 (7e-05–8e-05) | 1.4e-05 | 1824 |
| heat | M3 filter, 64 directions kept | 6.8e-05 (5e-05–9e-05) | 1.3e-06 (1e-06–1e-06) | 6.7e-06 (6e-07–1e-05) | 4.4e-07 (4e-07–5e-07) | 4.1e-07 | 26373 |
| heat | Adam, then L-BFGS | 4.2e-03 (3e-03–5e-03) | 1.5e-03 (1e-03–2e-03) | 5.3e-03 (5e-04–1e-02) | 5.0e-05 (5e-05–5e-05) | 5.0e-05 | 13634 |
| burgers | Levenberg–Marquardt | 7.6e-02 (3e-02–1e-01) | 1.2e-02 (3e-03–2e-02) | 3.9e-04 (3e-04–5e-04) | 6.1e-04 (2e-04–1e-03) | 5.9e-04 | 1372 |
| burgers | M3 filter, covariance per layer | 1.5e-01 (1e-01–2e-01) | 1.9e-01 (1e-01–3e-01) | 1.8e-01 (1e-01–2e-01) | 3.2e-02 (3e-02–4e-02) | 2.5e-03 | 2849 |
| burgers | M3 filter, 64 directions kept | 7.7e-02 (2e-02–1e-01) | 3.1e-02 (1e-02–5e-02) | 1.8e-03 (1e-03–2e-03) | 1.9e-03 (5e-04–3e-03) | 5.4e-04 | 16882 |
| burgers | Adam, then L-BFGS | 3.7e-01 (4e-01–4e-01) | 3.2e-01 (3e-01–3e-01) | 4.2e-02 (3e-02–5e-02) | 1.7e-02 (8e-03–3e-02) | 3.1e-03 | 8799 |
| kdv | Levenberg–Marquardt | 3.8e-03 (3e-03–5e-03) | 2.9e-04 (2e-04–3e-04) | 1.9e-05 (1e-05–2e-05) | 6.3e-06 (5e-06–8e-06) | 2.8e-06 | 638 |
| kdv | M3 filter, covariance per layer | 1.4e-01 (1e-01–1e-01) | 3.1e-02 (2e-02–4e-02) | 3.7e-03 (4e-03–4e-03) | 1.1e-03 (9e-04–1e-03) | 1.3e-04 | 1715 |
| kdv | M3 filter, 64 directions kept | 3.9e-03 (3e-03–5e-03) | 3.5e-04 (2e-04–5e-04) | 4.2e-06 (3e-06–5e-06) | 4.9e-06 (4e-06–5e-06) | 3.3e-06 | 13230 |
| kdv | Adam, then L-BFGS | 7.5e-02 (4e-02–1e-01) | 3.2e-02 (2e-02–5e-02) | 5.8e-03 (5e-03–6e-03) | 8.5e-04 (8e-04–9e-04) | 8.5e-04 | 8783 |

### The forgetting factor, 180 seconds

Run later, on battery in Low Power Mode: every method takes about half the steps it takes above, so this table is read against itself only. Levenberg–Marquardt and the filter at 0.995 are rerun as its controls.

| Equation | Method | 10 s | 30 s | 60 s | 120 s | Last 30 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 7.6e-05 (7e-05–1e-04) | 4.5e-06 (4e-06–5e-06) | 1.6e-06 (8e-07–2e-06) | 4.6e-07 (3e-07–5e-07) | 2.2e-07 | 877 |
| heat | M3 Kalman filter, batches of 64 | 6.1e-04 (5e-04–6e-04) | 8.2e-05 (7e-05–1e-04) | 1.1e-05 (1e-05–1e-05) | 2.8e-07 (2e-07–3e-07) | 2.1e-08 | 5837 |
| heat | M3 filter, forgetting 0.95 | 1.2e-05 (1e-05–1e-05) | 1.6e-08 (8e-09–3e-08) | 8.1e-09 (5e-09–1e-08) | 8.6e-09 (2e-09–1e-08) | 2.9e-09 | 5745 |
| heat | M3 filter, memory of 1 batch in 25 seen, at least 20 | 1.4e-05 (1e-05–2e-05) | 1.5e-08 (6e-09–2e-08) | 5.7e-09 (5e-09–1e-08) | 1.7e-09 (1e-09–5e-09) | 1.5e-09 | 5895 |
| burgers | Levenberg–Marquardt | 1.3e-01 (1e-01–3e-01) | 1.5e-02 (1e-02–3e-02) | 2.6e-03 (1e-03–5e-03) | 1.2e-03 (1e-03–2e-03) | 1.9e-03 | 778 |
| burgers | M3 Kalman filter, batches of 64 | 3.2e-01 (3e-01–3e-01) | 1.3e-01 (5e-02–2e-01) | 3.9e-02 (5e-03–1e-01) | 4.5e-04 (4e-04–5e-04) | 1.7e-04 | 5608 |
| burgers | M3 filter, forgetting 0.95 | 1.4e-01 (7e-02–2e-01) | 1.3e-02 (4e-03–2e-01) | 2.3e-03 (1e-03–3e-03) | 2.4e-04 (2e-04–2e-03) | 5.2e-04 | 5570 |
| burgers | M3 filter, memory of 1 batch in 25 seen, at least 20 | 1.3e-01 (9e-02–2e-01) | 1.9e-02 (4e-03–1e-01) | 1.5e-03 (1e-03–4e-03) | 3.3e-04 (6e-05–5e-04) | 1.1e-04 | 5704 |
| kdv | Levenberg–Marquardt | 4.5e-04 (3e-04–2e-03) | 2.5e-05 (2e-05–3e-05) | 9.1e-06 (4e-06–1e-05) | 2.8e-06 (2e-06–4e-06) | 1.5e-06 | 663 |
| kdv | M3 Kalman filter, batches of 64 | 2.9e-02 (1e-02–3e-02) | 2.9e-03 (2e-03–4e-03) | 3.6e-04 (3e-04–4e-04) | 6.7e-06 (7e-06–9e-06) | 4.8e-07 | 4957 |
| kdv | M3 filter, forgetting 0.95 | 1.8e-04 (2e-04–2e-04) | 4.5e-07 (2e-07–6e-07) | 1.4e-07 (9e-08–3e-07) | 1.4e-07 (1e-07–2e-07) | 1.0e-07 | 4727 |
| kdv | M3 filter, memory of 1 batch in 25 seen, at least 20 | 2.2e-04 (2e-04–4e-04) | 6.5e-07 (4e-07–8e-07) | 9.2e-08 (4e-08–2e-07) | 8.3e-08 (4e-08–2e-07) | 1.3e-07 | 4489 |

A first scan at 60 s, one seed, same session:

| Forgetting | Heat | KdV | Burgers | Refused updates |
|---|---|---|---|---|
| 0.995 | 9.2e-06 | 2.7e-04 | 2.6e-02 | 0 |
| 0.98 | 6.9e-09 | 1.2e-06 | 1.4e-03 | 0–1 |
| 0.95 | 7.5e-09 | 3.8e-07 | 5.1e-04 | 1–3 |
| 0.9 | 6.3e-09 | 1.1e-07 | 9.5e-03 | 6–22 |

### The growing memory on the larger network, 300 seconds

One seed. The machine went from battery in Low Power Mode to mains power during this run, so only the three methods of one equation, run one after another, compare with each other.

| Equation | Method | 30 s | 60 s | 180 s | 300 s | Last 50 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 1.1e-04 (1e-04–1e-04) | 1.9e-05 (2e-05–2e-05) | 2.1e-06 (2e-06–2e-06) | 7.5e-07 (7e-07–7e-07) | 9.1e-07 | 404 |
| heat | M3 filter, memory of 1 batch in 25 seen, at least 20 | 3.1e-03 (3e-03–3e-03) | 6.6e-04 (7e-04–7e-04) | 5.5e-05 (6e-05–6e-05) | 1.7e-05 (2e-05–2e-05) | 1.8e-05 | 304 |
| heat | M3 filter, 64 directions, growing memory | 1.6e-05 (2e-05–2e-05) | 8.1e-06 (8e-06–8e-06) | 2.0e-06 (2e-06–2e-06) | 1.3e-06 (1e-06–1e-06) | 1.5e-06 | 8009 |
| burgers | Levenberg–Marquardt | 2.3e-01 (2e-01–2e-01) | 1.1e-02 (1e-02–1e-02) | 3.8e-04 (4e-04–4e-04) | 3.8e-03 (4e-03–4e-03) | 1.4e-03 | 376 |
| burgers | M3 filter, memory of 1 batch in 25 seen, at least 20 | 4.7e-01 (5e-01–5e-01) | 3.7e-01 (4e-01–4e-01) | 2.9e-01 (3e-01–3e-01) | 8.9e-02 (9e-02–9e-02) | 1.0e-01 | 303 |
| burgers | M3 filter, 64 directions, growing memory | 3.4e-01 (3e-01–3e-01) | 4.8e-02 (5e-02–5e-02) | 1.7e-03 (2e-03–2e-03) | 5.3e-04 (5e-04–5e-04) | 5.8e-04 | 8737 |
| kdv | Levenberg–Marquardt | 1.5e-03 (2e-03–2e-03) | 1.0e-04 (1e-04–1e-04) | 4.9e-06 (5e-06–5e-06) | 1.7e-06 (2e-06–2e-06) | 1.9e-06 | 572 |
| kdv | M3 filter, memory of 1 batch in 25 seen, at least 20 | 1.6e-01 (2e-01–2e-01) | 6.0e-03 (6e-03–6e-03) | 2.6e-05 (3e-05–3e-05) | 1.6e-06 (2e-06–2e-06) | 3.2e-06 | 573 |
| kdv | M3 filter, 64 directions, growing memory | 4.9e-05 (5e-05–5e-05) | 9.7e-06 (1e-05–1e-05) | 4.9e-06 (5e-06–5e-06) | 2.9e-06 (3e-06–3e-06) | 3.1e-06 | 12003 |

### The strongest published baseline, 180 seconds

Every method run fresh, in three sessions on the same day, all on mains power with Low Power Mode off and nothing else running. This is the cleanest table of the study. The figure shows seven of the rows. The rows with points drawn from the residual or with the step limit were run later, also on mains power; the last of them shared the machine with screens held to the efficiency cores, at normal step counts.

| Equation | Method | 10 s | 30 s | 60 s | 120 s | Last 30 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| heat | Levenberg–Marquardt | 2.4e-05 (1e-05–4e-05) | 2.3e-06 (1e-06–2e-06) | 5.5e-07 (4e-07–8e-07) | 1.9e-07 (1e-07–2e-07) | 1.1e-07 | 1520 |
| heat | M3 filter, memory of 1 batch in 25 seen, at least 20 | 3.0e-07 (2e-07–4e-07) | 8.0e-09 (5e-09–2e-08) | 1.7e-09 (2e-09–6e-09) | 8.3e-10 (6e-10–2e-09) | 9.6e-10 | 10892 |
| heat | The filter for 30 s, then self-scaled Broyden | 3.2e-07 (3e-07–4e-07) | 8.3e-09 (6e-09–2e-08) | 3.2e-09 (2e-09–4e-09) | 2.5e-10 (2e-10–4e-10) | 8.6e-11 | 12521 |
| heat | The same, Broyden's first H from the filter's P | 3.3e-07 (2e-07–4e-07) | 6.1e-09 (5e-09–2e-08) | 9.8e-10 (7e-10–4e-09) | 2.8e-10 (2e-10–3e-10) | 1.8e-10 | 18348 |
| heat | Adam for 10 s, then self-scaled Broyden | 2.1e-03 (1e-03–3e-03) | 2.9e-07 (1e-07–3e-07) | 6.0e-09 (3e-09–6e-09) | 2.4e-10 (2e-10–4e-10) | 2.4e-10 | 18547 |
| heat | Self-scaled Broyden from the start | 5.0e-06 (4e-06–5e-06) | 6.9e-08 (6e-08–8e-08) | 2.7e-09 (2e-09–5e-09) | 3.5e-10 (3e-10–4e-10) | 3.4e-10 | 20707 |
| heat | The same, the filter's weighting (5/3) | 3.7e-06 (4e-06–5e-06) | 7.8e-08 (5e-08–1e-07) | 4.7e-09 (2e-09–9e-09) | 3.5e-10 (3e-10–5e-10) | 3.5e-10 | 19390 |
| heat | M3 filter, growing memory, the full loss's weighting (10) | 2.7e-07 (2e-07–3e-07) | 1.9e-08 (1e-08–2e-08) | 2.3e-09 (2e-09–3e-09) | 1.2e-09 (1e-09–2e-09) | 8.8e-10 | 11111 |
| heat | Adam, then self-scaled Broyden | 2.4e-03 (1e-03–8e-03) | 1.2e-02 (6e-04–1e-02) | 1.3e-05 (9e-06–2e-05) | 2.0e-09 (1e-09–2e-09) | 2.0e-10 | 8866 |
| heat | Adam, then self-scaled BFGS | 2.2e-03 (1e-03–8e-03) | 3.0e-03 (1e-03–5e-03) | 3.0e-05 (2e-05–3e-05) | 1.1e-08 (7e-09–1e-08) | 1.8e-09 | 5977 |
| heat | Adam, then L-BFGS | 2.2e-03 (1e-03–4e-03) | 1.8e-03 (7e-04–2e-02) | 1.3e-04 (9e-05–1e-04) | 6.4e-05 (4e-05–7e-05) | 6.4e-05 | 15826 |
| heat | Self-scaled Broyden, points drawn from the residual | 6.6e-06 (4e-06–9e-06) | 1.0e-07 (6e-08–2e-07) | 7.0e-09 (5e-09–1e-08) | 5.3e-10 (4e-10–6e-10) | 5.4e-10 | 19440 |
| heat | Levenberg–Marquardt, points drawn from the residual | 2.8e-05 (1e-05–5e-05) | 4.0e-06 (2e-06–5e-06) | 4.5e-07 (4e-07–7e-07) | 1.6e-07 (2e-07–2e-07) | 1.2e-07 | 1451 |
| heat | M3 filter, growing memory, a step limit on the change in u | 2.0e-06 (1e-06–2e-06) | 5.1e-09 (4e-09–2e-08) | 2.6e-09 (2e-09–3e-09) | 1.3e-09 (1e-09–2e-09) | 1.4e-09 | 9617 |
| heat | The same, rows drawn from the residual with importance weights | 1.6e-06 (1e-06–2e-06) | 9.3e-09 (2e-09–2e-08) | 2.3e-09 (2e-09–2e-09) | 1.5e-09 (8e-10–2e-09) | 1.1e-09 | 9333 |
| heat | M3 filter, growing memory, rows chosen by residual and uncertainty | 8.3e-06 (6e-06–9e-06) | 6.0e-09 (6e-09–7e-09) | 5.0e-09 (4e-09–5e-09) | 1.0e-09 (5e-10–2e-09) | 6.7e-10 | 6259 |
| burgers | Levenberg–Marquardt | 6.1e-02 (2e-02–1e-01) | 2.3e-03 (8e-04–4e-03) | 1.1e-03 (7e-04–6e-03) | 1.0e-03 (4e-04–2e-03) | 1.1e-03 | 1417 |
| burgers | M3 filter, memory of 1 batch in 25 seen, at least 20 | 5.4e-02 (2e-02–2e-01) | 1.5e-03 (6e-04–6e-03) | 2.5e-04 (2e-04–3e-04) | 9.6e-05 (5e-05–2e-04) | 5.6e-05 | 11018 |
| burgers | The filter for 30 s, then self-scaled Broyden | 5.4e-02 (2e-02–2e-01) | 1.8e-03 (2e-04–6e-03) | 4.0e-03 (3e-03–1e-02) | 5.4e-03 (3e-03–6e-03) | 1.6e-03 | 7340 |
| burgers | The same, Broyden's first H from the filter's P | 5.3e-02 (2e-02–2e-01) | 1.4e-03 (2e-04–6e-03) | 1.1e-03 (5e-04–5e-03) | 9.6e-03 (3e-03–1e-02) | 2.1e-03 | 7349 |
| burgers | Adam for 10 s, then self-scaled Broyden | 3.2e-01 (3e-01–4e-01) | 2.7e-02 (6e-03–1e-01) | 4.5e-03 (2e-03–5e-02) | 1.0e-03 (7e-04–7e-03) | 6.7e-04 | 8123 |
| burgers | Self-scaled Broyden from the start | 9.7e-02 (8e-02–2e-01) | 5.2e-02 (3e-03–1e-01) | 4.0e-03 (8e-04–4e-03) | 3.6e-03 (4e-03–4e-03) | 7.0e-04 | 8559 |
| burgers | The same, the filter's weighting (5/3) | 3.2e-01 (2e-01–4e-01) | 2.9e-01 (2e-01–3e-01) | 2.3e-01 (6e-03–3e-01) | 1.8e-01 (7e-04–2e-01) | 1.4e-01 | 8314 |
| burgers | M3 filter, growing memory, the full loss's weighting (10) | 1.8e-02 (2e-02–5e-02) | 1.8e-03 (3e-04–4e-03) | 3.5e-04 (2e-04–4e-04) | 9.3e-05 (3e-05–2e-04) | 5.1e-05 | 10961 |
| burgers | Adam, then self-scaled Broyden | 3.2e-01 (3e-01–4e-01) | 9.5e-02 (6e-02–2e-01) | 4.1e-02 (2e-02–1e-01) | 2.2e-03 (1e-03–4e-03) | 8.2e-04 | 6005 |
| burgers | Adam, then self-scaled BFGS | 3.2e-01 (3e-01–4e-01) | 1.0e-01 (7e-02–2e-01) | 2.2e-02 (2e-02–1e-01) | 1.0e-03 (1e-03–2e-02) | 9.1e-04 | 6232 |
| burgers | Adam, then L-BFGS | 3.2e-01 (3e-01–4e-01) | 1.0e-01 (6e-02–2e-01) | 3.5e-02 (3e-02–4e-02) | 1.0e-02 (8e-03–3e-02) | 5.5e-03 | 15603 |
| burgers | Self-scaled Broyden, points drawn from the residual | 8.2e-02 (4e-02–1e-01) | 1.1e-03 (6e-04–3e-03) | 1.1e-04 (4e-05–2e-04) | 1.4e-05 (1e-05–7e-05) | 2.3e-05 | 8580 |
| burgers | Levenberg–Marquardt, points drawn from the residual | 3.1e-02 (1e-02–1e-01) | 8.4e-04 (7e-04–1e-03) | 2.0e-04 (1e-04–2e-04) | 5.2e-05 (3e-05–6e-05) | 4.2e-05 | 1375 |
| burgers | M3 filter, growing memory, a step limit on the change in u | 5.6e-02 (5e-02–1e-01) | 1.7e-03 (1e-03–4e-03) | 3.6e-04 (2e-04–7e-04) | 9.2e-05 (3e-05–6e-04) | 4.4e-05 | 9701 |
| burgers | The same, rows drawn from the residual with importance weights | 1.8e-01 (2e-01–2e-01) | 2.8e-04 (1e-04–4e-04) | 5.5e-05 (3e-05–8e-05) | 1.5e-05 (1e-05–5e-05) | 1.3e-05 | 9282 |
| burgers | M3 filter, growing memory, rows chosen by residual and uncertainty | 6.5e-02 (2e-02–1e-01) | 1.4e-04 (1e-04–6e-04) | 3.1e-05 (2e-05–5e-05) | 1.0e-05 (9e-06–2e-05) | 8.9e-06 | 6381 |
| kdv | Levenberg–Marquardt | 1.4e-04 (1e-04–5e-04) | 9.7e-06 (5e-06–1e-05) | 4.8e-06 (2e-06–6e-06) | 1.3e-06 (5e-07–2e-06) | 8.9e-07 | 1111 |
| kdv | M3 filter, memory of 1 batch in 25 seen, at least 20 | 6.8e-06 (6e-06–1e-05) | 8.6e-08 (6e-08–2e-07) | 8.3e-08 (3e-08–2e-07) | 1.1e-07 (8e-08–1e-07) | 2.8e-08 | 8932 |
| kdv | The filter for 30 s, then self-scaled Broyden | 8.6e-06 (7e-06–1e-05) | 9.0e-08 (5e-08–1e-07) | 2.0e-07 (5e-08–2e-07) | 3.8e-08 (3e-08–1e-07) | 1.5e-08 | 6664 |
| kdv | The same, Broyden's first H from the filter's P | 1.2e-05 (5e-06–1e-05) | 8.6e-08 (5e-08–2e-07) | 1.9e-07 (3e-08–2e-07) | 4.9e-08 (6e-09–2e-07) | 4.1e-08 | 8031 |
| kdv | Adam for 10 s, then self-scaled Broyden | 7.1e-02 (3e-02–8e-02) | 1.5e-06 (1e-06–2e-06) | 2.3e-08 (1e-08–4e-08) | 5.1e-10 (3e-10–8e-10) | 3.5e-10 | 11482 |
| kdv | Self-scaled Broyden from the start | 3.9e-05 (3e-05–8e-05) | 2.7e-07 (2e-07–1e-06) | 8.0e-09 (2e-09–2e-08) | 1.1e-09 (7e-10–2e-09) | 1.1e-09 | 12545 |
| kdv | The same, the filter's weighting (5/3) | 2.0e-05 (2e-05–6e-05) | 1.9e-07 (1e-07–8e-07) | 5.1e-09 (3e-09–2e-08) | 3.6e-10 (3e-10–4e-10) | 3.6e-10 | 12779 |
| kdv | M3 filter, growing memory, the full loss's weighting (10) | 8.1e-06 (4e-06–9e-06) | 5.0e-07 (4e-07–8e-07) | 4.9e-07 (4e-07–8e-07) | 5.8e-08 (5e-08–9e-08) | 8.6e-08 | 8948 |
| kdv | Adam, then self-scaled Broyden | 6.7e-02 (5e-02–8e-02) | 1.5e-02 (1e-02–2e-02) | 1.5e-04 (1e-04–2e-04) | 8.4e-09 (4e-09–1e-08) | 3.4e-10 | 6277 |
| kdv | Adam, then self-scaled BFGS | 6.9e-02 (4e-02–8e-02) | 2.1e-02 (1e-02–3e-02) | 2.6e-04 (2e-04–4e-04) | 4.3e-08 (4e-08–8e-08) | 8.7e-09 | 4744 |
| kdv | Adam, then L-BFGS | 6.9e-02 (3e-02–8e-02) | 2.0e-02 (1e-02–3e-02) | 2.6e-03 (2e-03–3e-03) | 8.0e-04 (8e-04–9e-04) | 7.7e-04 | 8183 |
| kdv | Self-scaled Broyden, points drawn from the residual | 4.1e-05 (3e-05–9e-05) | 3.2e-07 (1e-07–5e-07) | 7.9e-09 (5e-09–1e-07) | 4.5e-10 (9e-11–3e-09) | 4.5e-10 | 12500 |
| kdv | Levenberg–Marquardt, points drawn from the residual | 1.4e-04 (9e-05–6e-04) | 5.2e-06 (5e-06–1e-05) | 2.3e-06 (2e-06–6e-06) | 1.2e-06 (1e-06–1e-06) | 8.1e-07 | 1075 |
| kdv | M3 filter, growing memory, a step limit on the change in u | 1.8e-05 (2e-05–1e-04) | 1.5e-07 (6e-08–2e-07) | 5.7e-08 (5e-08–2e-07) | 1.6e-08 (4e-09–1e-07) | 9.2e-09 | 7962 |
| kdv | The same, rows drawn from the residual with importance weights | 1.8e-05 (2e-05–5e-05) | 2.1e-07 (1e-07–4e-07) | 7.9e-08 (3e-08–1e-07) | 2.2e-08 (2e-08–5e-08) | 2.6e-08 | 7657 |
| kdv | M3 filter, growing memory, rows chosen by residual and uncertainty | 8.8e-05 (7e-05–9e-05) | 1.4e-07 (3e-08–2e-07) | 4.2e-08 (4e-08–1e-07) | 4.3e-08 (4e-08–1e-07) | 8.9e-08 | 5400 |

With Adam for 30 % of the budget the Adam phase lasts 54 s, so those self-scaled rows at 10 s and 30 s are Adam's. Steps count the second method only, for the methods made of two.

### Fronts, 180 seconds

| Equation | Method | 10 s | 30 s | 60 s | 120 s | Last 30 s, mean | Steps |
|---|---|---|---|---|---|---|---|
| allen_cahn | Levenberg–Marquardt | 5.8e-01 (5e-01–6e-01) | 7.7e-02 (7e-02–2e-01) | 1.7e-02 (2e-03–2e-02) | 4.3e-04 (1e-04–8e-04) | 2.0e-04 | 1412 |
| allen_cahn | M3 filter, memory of 1 batch in 25 seen, at least 20 | 6.4e-02 (3e-02–1e-01) | 2.5e-05 (1e-05–3e-05) | 5.3e-06 (4e-06–8e-06) | 3.8e-06 (3e-06–4e-06) | 3.3e-06 | 10792 |
| allen_cahn | M3 filter, growing memory, the full loss's weighting (10) | 1.1e-02 (3e-03–5e-02) | 2.3e-05 (2e-05–7e-05) | 1.5e-05 (1e-05–4e-05) | 1.2e-05 (5e-06–1e-05) | 6.9e-06 | 10777 |
| allen_cahn | Self-scaled Broyden from the start | 5.1e-01 (5e-01–5e-01) | 1.8e-02 (8e-03–3e-01) | 2.2e-04 (7e-05–3e-01) | 2.9e-05 (1e-05–3e-01) | 1.1e-05 | 7992 |
| allen_cahn | The same, the filter's weighting (5/3) | 5.1e-01 (3e-01–5e-01) | 4.7e-03 (5e-03–6e-03) | 9.0e-05 (7e-05–1e-04) | 1.6e-05 (1e-05–3e-05) | 9.1e-06 | 8470 |
| allen_cahn | Adam for 10 s, then self-scaled Broyden | 1.0e+00 (9e-01–1e+00) | 1.5e-01 (4e-02–4e-01) | 1.2e-03 (2e-04–4e-01) | 1.1e-04 (3e-05–4e-01) | 1.9e-05 | 7789 |
| allen_cahn | Adam, then self-scaled Broyden | 1.0e+00 (9e-01–1e+00) | 9.3e-01 (9e-01–1e+00) | 5.6e-01 (5e-01–6e-01) | 2.7e-01 (1e-04–4e-01) | 3.2e-01 | 5661 |
| allen_cahn | Adam, then L-BFGS | 1.0e+00 (9e-01–1e+00) | 9.3e-01 (9e-01–1e+00) | 5.6e-01 (6e-01–6e-01) | 5.2e-01 (4e-01–5e-01) | 5.2e-01 | 15532 |
| allen_cahn | Self-scaled Broyden, points drawn from the residual | 5.3e-01 (5e-01–5e-01) | 1.5e-02 (7e-03–2e-02) | 2.3e-04 (2e-04–4e-04) | 2.5e-05 (2e-05–6e-05) | 1.6e-05 | 8503 |
| allen_cahn | Levenberg–Marquardt, points drawn from the residual | 5.4e-01 (5e-01–5e-01) | 4.0e-02 (3e-02–7e-02) | 2.2e-03 (2e-03–3e-03) | 1.4e-04 (1e-04–1e-04) | 1.0e-04 | 1375 |
| allen_cahn | M3 filter, growing memory, a step limit on the change in u | 4.1e-02 (3e-02–6e-02) | 3.4e-05 (2e-05–5e-05) | 1.7e-05 (1e-05–2e-05) | 1.6e-05 (1e-05–2e-05) | 1.4e-05 | 10071 |
| allen_cahn | The same, rows drawn from the residual with importance weights | 4.2e-02 (3e-02–6e-02) | 1.8e-05 (2e-05–3e-05) | 9.0e-06 (7e-06–1e-05) | 4.6e-06 (3e-06–7e-06) | 4.2e-06 | 9135 |
| allen_cahn | M3 filter, growing memory, rows chosen by residual and uncertainty | 7.0e-02 (6e-02–9e-02) | 7.0e-05 (5e-05–1e-04) | 1.9e-05 (7e-06–2e-05) | 6.1e-06 (5e-06–9e-06) | 5.3e-06 | 6237 |
| burgers_sharp | Levenberg–Marquardt | 2.4e-01 (1e-01–3e-01) | 1.4e-01 (9e-02–2e-01) | 1.5e-01 (7e-02–2e-01) | 1.5e-01 (7e-02–2e-01) | 5.5e-02 | 1410 |
| burgers_sharp | M3 filter, memory of 1 batch in 25 seen, at least 20 | 3.1e-01 (3e-01–5e-01) | 7.9e-01 (5e-01–1e+00) | 9.4e-01 (8e-01–2e+00) | 9.5e-01 (9e-01–1e+00) | 1.1e+00 | 11513 |
| burgers_sharp | M3 filter, growing memory, the full loss's weighting (10) | 1.7e-01 (2e-01–3e-01) | 2.1e-01 (2e-01–1e+00) | 1.7e-01 (2e-01–1e+00) | 1.4e-01 (9e-02–1e+00) | 1.0e+00 | 11270 |
| burgers_sharp | Self-scaled Broyden from the start | 2.4e-01 (2e-01–2e-01) | 2.7e-01 (2e-01–3e-01) | 2.5e-01 (2e-01–3e-01) | 2.4e-01 (2e-01–3e-01) | 2.4e-01 | 8016 |
| burgers_sharp | Adam for 10 s, then self-scaled Broyden | 3.7e-01 (3e-01–4e-01) | 2.3e-01 (2e-01–3e-01) | 2.2e-01 (2e-01–3e-01) | 2.3e-01 (2e-01–3e-01) | 2.5e-01 | 7560 |
| burgers_sharp | Self-scaled Broyden, points drawn from the residual | 1.6e-01 (1e-01–3e-01) | 2.5e-01 (1e-01–5e-01) | 2.0e-01 (1e-01–5e-01) | 2.1e-01 (2e-01–5e-01) | 2.0e-01 | 8074 |
| burgers_sharp | Levenberg–Marquardt, points drawn from the residual | 3.3e-01 (3e-01–4e-01) | 7.5e-02 (7e-02–2e-01) | 8.5e-03 (6e-03–1e-02) | 1.5e-03 (6e-04–2e-03) | 1.1e-03 | 1319 |
| burgers_sharp | M3 filter, growing memory, a step limit on the change in u | 2.6e-01 (2e-01–3e-01) | 2.5e-01 (2e-01–3e-01) | 2.6e-01 (2e-01–3e-01) | 2.8e-01 (2e-01–5e-01) | 2.5e-01 | 9901 |
| burgers_sharp | The same, rows drawn from the residual with importance weights | 3.2e-01 (3e-01–3e-01) | 3.1e-01 (2e-01–4e-01) | 3.0e-01 (1e-01–4e-01) | 3.3e-01 (3e-01–1e+00) | 1.2e+00 | 9132 |
| burgers_sharp | M3 filter, growing memory, rows chosen by residual and uncertainty | 4.4e-01 (3e-01–6e-01) | 1.7e-01 (1e-01–3e-01) | 2.9e-01 (2e-01–4e-01) | 3.2e-01 (2e-01–5e-01) | 3.2e-01 | 6106 |

All on mains power with Low Power Mode off, but not on an idle machine: ordinary desktop use ran alongside. Because the training path does not depend on the clock except through the length of a timed Adam phase, the step count of a rerun measures its speed; runs found more than 10 % slow were rerun. One was slow twice and is kept: Adam then self-scaled Broyden on Allen–Cahn, seed 2, at 0.85 of full speed (5,104 steps against 5,975).

The figures are `results/runs_3x32.png`, `results/long/runs_3x32.png`, `results/wide/runs_4x64.png`, `results/forget/runs_3x32.png`, `results/wide_grow/runs_4x64.png`, `results/baselines/runs_3x32.png` and `results/fronts/runs_3x32.png` after `plot.py`.

## What it shows

1. **The squares are worth two orders of magnitude on smooth problems.** At 60 s Levenberg–Marquardt is 120 times below Adam then L-BFGS on heat and 220 times below on KdV. It passes the plan's stage 0 gate: under $10^{-6}$ on heat on one core.
2. **Burgers is the exception.** The gain is 3 times, and the error moves up and down between 1e-3 and 1e-2 as the points are redrawn. The sharp front, not the optimizer's order, sets the error. This is where continuation (M6) and residual-chosen points have to earn their place.
3. **Solving the last layer is the largest single gain, on the linear equation only.** Heat reaches 4.9e-09, 127 times below Levenberg–Marquardt and four orders below the baselines. On Burgers and KdV it ties Levenberg–Marquardt within the spread.
4. **A cold last-layer solve fails on nonlinear equations.** Solved on random initial features, the last layer lands in a basin with error 0.47 that the hidden weights do not leave. Sixty plain steps first remove this. The linear equation needs no warm-up.
5. **Small blocks are fast and then stall.** Blocks of 128 rows reach 3e-3 on KdV within 2 s, ahead of every other method at that moment, then stop improving. Blocks of 32 are worse everywhere. Satisfying a few rows exactly disturbs the others.
6. **Setting the damping like an ODE step size changes nothing.** M1 follows Levenberg–Marquardt on all three equations and ends level or slightly behind.
7. **The undamped flow does not move at all.** At the start $J$ has numerical rank 93 of 2,241 (singular values from 7.8 down to 6e-20). With a fixed cut-off of the pseudo-inverse, the step has length 20 to 100 and raises the residual at every step length above 0.01. The damping is the method, not a detail.

### The second group of moves

8. **The filter is the first method to clear the bar on Burgers.** At 180 s it holds 2.0e-05 against 1.3e-03 for Levenberg–Marquardt, 65 times lower, on all three seeds. It is 73 times lower on heat (1.5e-09) and 10 times lower on KdV (1.0e-07).
9. **Its lead comes late.** In the first 30 s Levenberg–Marquardt is 10 to 50 times ahead. The two cross near 60 s; after that Levenberg–Marquardt flattens and the filter keeps falling.
10. **Small batches win.** Batches of 64 beat batches of 256 on every equation: the memory in $P$ does the work a large batch would.
11. **The plain filter diverges, and the fix has two parts.** With forgetting alone, 5 of 6 runs on heat and KdV blew up between 110 and 150 s: $P$ grows without bound in directions the stream does not excite, until its range exceeds double precision.
    - **A cap on the variances** at $10^{12}$ times the prior removed 8 of 9 failures. A cap at the prior itself stalls the method at 1e-04: the growth of $P$ is needed.
    - **A check on each update** removed the last: an update that more than doubles the residual of its own batch is refused and $P$ starts again. It fired at most once per run.
12. **Continuation does not pay at this viscosity.** With 4, 8 or 16 stages it ends within the spread of a cold start.
13. **Multipliers are worse than their own control** on all three equations.
14. **Loss weights of 10 were not a good default.** Weights of 1 are level or better everywhere, and 2 times better on Burgers.
15. **M5b needs no arm.** The last-layer solve on the equation linearized about the current solution is the Gauss–Newton sweep on the last layer that M5 already runs on nonlinear equations.

### Stage 2b: the filter's two weaknesses

16. **The hybrid removes the slow start and keeps the end.** With 20 s of Levenberg–Marquardt first, the error at 10 s and 30 s is Levenberg–Marquardt's, and the last 30 s are level with the plain filter: 1.8e-09 on heat, 2.8e-05 on Burgers, 1.1e-07 on KdV.
    - **The switch costs a pause.** $P$ restarts at its prior, so the error stays flat for about 40 s after the switch. At 60 s the hybrid is behind the plain filter on heat (2.0e-06 against 4.4e-07) and level on KdV. On Burgers it is ahead at every reading up to 120 s.
17. **A covariance per layer survives on two equations of three.**
    - **Heat**: 1.6e-09, level with the full filter, and 30 times ahead of it at 60 s.
    - **KdV**: 4.2e-09, 24 times below the full filter (seeds 1.4e-09, 4.6e-09, 4.6e-08).
    - **Burgers**: 4.0e-04, 20 times above the full filter and 3 times below Levenberg–Marquardt. The coupling between layers matters where the solution has a front.
    - **Cost**: 1.4 to 1.5 times the steps of the full filter in the same time. One layer holds 1,056 of the 2,241 weights, so the saving is small at this size.
18. **A covariance per neuron fails.** 4.8e-06 on heat and 9.5e-05 on KdV, behind Levenberg–Marquardt on both. On Burgers two seeds of three diverge, with over 3,000 refused updates each.
19. **Starting the covariance from the last linearization does not shorten the pause.** With $P = (J^\top J + I)^{-1}$ at the switch the hybrid is level or behind the cold restart at every reading: at 120 s, 1.7e-08 against 5.8e-09 on heat, 1.4e-04 against 3.1e-05 on Burgers, 1.2e-06 against 2.6e-07 on KdV. A tight $P$ makes the first updates small; the wide prior is what lets the filter move.
20. **At 180 s the filter is far below the usual baseline on all three.** Adam then L-BFGS ends at 5.2e-05 on heat, 7.0e-03 on Burgers and 9.8e-04 on KdV. The full filter is 35,000, 350 and 9,800 times lower. Against self-scaled Broyden, a stronger baseline, the result is mixed (findings 33–35).

### Stage 2b: scaling to 12,737 weights

21. **The per-layer filter does not scale.** On the larger network it takes 1,700 to 2,850 steps in 600 s and ends 40 to 50 times above Levenberg–Marquardt on heat and KdV, and 4 times above on Burgers.
22. **The low-rank filter takes the steps, and stalls.** With 64 directions it runs 13,000 to 26,000 steps in 600 s at 12,737 weights.
    - **Early**: at 60 s it is 17 times below Levenberg–Marquardt on heat (1.3e-06 against 2.2e-05); at 180 s 4.5 times below on KdV.
    - **Late**: level with Levenberg–Marquardt at 600 s on all three (4.1e-07, 5.4e-04, 3.3e-06 against 3.4e-07, 5.9e-04, 2.8e-06), and 120, 6 and 260 times below Adam then L-BFGS.
    - **On the small network** it stops near the same levels (4.5e-07, 9.1e-04, 6.5e-06 over the last 30 s), where the full filter goes on to 1.5e-09, 2.0e-05, 1.0e-07.
23. **What is lost is the long memory.** Keeping only the strongest directions throws away the weak information that thousands of batches build up, and the full filter's late gains come from it. Rank in a 30 s scan on one seed: 64 best; 16 and 32 noisier; 128 and 256 slower, with 256 equal to the full filter.
    - **Neither more directions nor a diagonal brings it back** (one seed, 180 s). With 256 directions: 3e-07 on heat, 8.6e-07 on KdV. With the dropped information kept on a diagonal: 2.2e-06 and 1.5e-05, worse than without, because the extra information makes the steps too short.
24. **The low-rank filter is still the best method found at 12,737 weights in the first minutes**, and the only filter that keeps up with Levenberg–Marquardt at that size. Closing the gap to the full filter's end point is the open problem of M3.

### Stage 2b: the forgetting factor

25. **Forgetting sets the filter's pace, not its memory.** Dividing $P$ by the factor $f$ each step lets the variance grow back in the directions the stream stops informing; $1/(1-f)$ batches is the memory.
    - **A longer memory is worse**: at $f = 0.999$ (1,000 batches), 1.8e-05 on heat and 4.2e-04 on KdV after 180 s (one seed), against 1.5e-09 and 1.0e-07 at 0.995.
    - **A shorter memory is faster** and ends level: at $f = 0.98$, 2.8e-09 on heat and 1.8e-07 on KdV after 180 s (one seed).
26. **At $f = 0.95$ the slow first minute is gone on heat and KdV.** The filter is ahead of Levenberg–Marquardt from the first reading: at 30 s, 1.6e-08 against 4.5e-06 on heat (280 times) and 4.5e-07 against 2.5e-05 on KdV (55 times). Over the last 30 s it is 76 and 15 times below, and 7 and 5 times below the filter at 0.995.
27. **Burgers wants the long memory late.** At $f = 0.95$ it is level with Levenberg–Marquardt to 60 s and ends 3.7 times below it (5.2e-04), but 3 times above the filter at 0.995 (1.7e-04), with one seed at 1.8e-03. At 0.9 it degrades, with 22 refused updates.
28. **So the factor should change along the run**: short memory while the model is far off, long memory near the end.
29. **A memory that grows with the stream gets both.** Remembering 1 batch in 25 of those seen, at least 20, it is as fast as $f = 0.95$ for the first 30 s on all three equations, and over the last 30 s it is the best or level with the best:
    - **Heat**: 1.5e-09, 150 times below Levenberg–Marquardt.
    - **Burgers**: 1.1e-04, 17 times below Levenberg–Marquardt, 1.5 times below $f = 0.995$ and 5 times below $f = 0.95$.
    - **KdV**: 1.3e-07, 12 times below Levenberg–Marquardt, level with $f = 0.95$ and 4 times below $f = 0.995$.

    It has no constant tied to the budget. The 20 and the 25 were set once, from the two fixed factors, and not scanned.
30. **At 12,737 weights the growing memory does not rescue the full filter.** It takes 300 to 570 steps in 300 s and ends 20 times behind Levenberg–Marquardt on heat, 70 times on Burgers, level on KdV.
31. **The low-rank filter with the growing memory wins the first minute and ends level.** At 30 s it is 7 times ahead of Levenberg–Marquardt on heat and 30 times on KdV; over the last 50 s it is within a factor of 2.5 of it, either way, on all three.
32. **With this optimizer the small network is the better model.** The 2,241-weight network trained by the filter for 180 s (on battery) is 230 times (heat), 5 times (Burgers) and 20 times (KdV) below the 12,737-weight network trained by Levenberg–Marquardt for 600 s on mains power. The filter's accuracy needs many cheap steps, and a small network gives them.

### The strongest published baseline

33. **Self-scaled Broyden is a far stronger baseline than L-BFGS.** After the same 54 s of Adam, over the last 30 s:
    - **Self-scaled Broyden**: 2.0e-10 on heat, 8.2e-04 on Burgers, 3.4e-10 on KdV.
    - **Self-scaled BFGS**: 1.8e-09, 9.1e-04, 8.7e-09.
    - **L-BFGS**: 6.4e-05, 5.5e-03, 7.7e-04.

    Only the quasi-Newton update differs. Finding 20 and the R1 verdict were measured against the weakest of the three.
34. **Late on the smooth equations it beats the filter.** Over the last 30 s it is 5 times below the filter on heat (2.0e-10 against 9.6e-10) and 80 times below on KdV (3.4e-10 against 2.8e-08). It stays below the filter from 85 s on KdV and from 129 s on heat, that is 31 s and 75 s after its own start.
35. **Early, and on Burgers, the filter wins.**
    - **Early**: at 30 s the filter is at 8.0e-09 on heat and 8.6e-08 on KdV, while self-scaled Broyden is still in Adam at 1e-02. At 60 s, 6 s after the switch, it is 1.3e-05 and 1.5e-04 against the filter's 1.7e-09 and 8.3e-08.
    - **Burgers**: the filter ends at 5.6e-05, below what the reference can resolve and at least 8 times below self-scaled Broyden (8.2e-04). Self-scaled Broyden ends level with Levenberg–Marquardt (1.1e-03).
36. **The filter flattens where self-scaled Broyden does not.** On KdV the filter holds near 1e-07 from 30 s to 120 s and only then falls to 2.8e-08. Self-scaled Broyden goes through that level without slowing. One explanation, not yet tested: each filter step sees 64 fresh rows, so its steps carry the sampling noise of the batch, while self-scaled Broyden steps on one fixed set of 2,512 rows for 500 steps.
37. **The two strengths look as if they fit together.** The filter reaches in 20 to 30 s the level that self-scaled Broyden reaches 30 to 70 s after its start, and self-scaled Broyden is what goes on falling from there. Findings 39–41 test the filter first, then self-scaled Broyden from its weights.
38. **Self-scaled Broyden needs no Adam phase here.** From the first step it is at 6.9e-08 on heat and 2.7e-07 on KdV after 30 s, and ends at 3.4e-10 and 1.1e-09. After 10 s of Adam it ends at 2.4e-10 and 3.5e-10. On Burgers all three versions end between 6.7e-04 and 8.2e-04. The paper's Adam phase of 30 % only delays it. Against the best of the three at each moment:
    - **Heat**: the filter is ahead until 68 s, 30 times at 20 s and 7 times at 30 s.
    - **KdV**: the filter is ahead until 37 s, 4 times at 20 s. After that self-scaled Broyden leads, by up to 200 times.
    - **Burgers**: the filter is ahead at every reading, by 7 to 60 times.
39. **The filter for 30 s, then self-scaled Broyden, is the best method on heat.** It holds the filter's lead early, stays within 2 times of the best self-scaled Broyden from 60 to 120 s, and ends at 8.6e-11, 2 to 4 times below every version of it. With the filter's $P$ as the first $H$ it ends at 1.8e-10: no gain.
40. **On KdV and Burgers the hybrid fails.**
    - **KdV**: it ends at 1.5e-08 (seeds 1.0e-09 to 4.8e-08), against 3.5e-10 for self-scaled Broyden after 10 s of Adam.
    - **Burgers**: the error rises after the switch, from 1.8e-03 at 30 s to 5.4e-03 at 120 s. It ends 30 times above the filter alone.
41. **Why the handoff fails** (diagnostics on one seed; not a timed run):
    - **Not the loss weights**: self-scaled Broyden given the filter's own weighting stalls the same way on KdV (1.7e-07 to 2.3e-07 in 2,400 steps).
    - **Not a fresh $H$**: on its own path, self-scaled Broyden restarted from the scaled identity at 2.8e-07 converges as fast as without the restart (2.8e-09 against 2.4e-09 after 2,400 steps).
    - **Not the size of the weights on KdV**: after 5 s of the filter the weight norm is Adam's (7.4), and self-scaled Broyden is slow from there too (3.9e-08 after 2,400 steps).
    - **The filter trains a network of higher rank.** At the same error on KdV (about 2e-07) the Jacobian on 2,512 rows has 213 singular values above $10^{-8}$ after the filter, against 109 after Adam then self-scaled Broyden. The residual left sits a decade lower in the spectrum: 73 % of it in $\sigma \in (10^{-8}, 10^{-6}]$, against 92 % in $(10^{-7}, 10^{-5}]$.
    - **From there no second method moves the error.** Damped Gauss–Newton steps by SVD on fresh samples of 5,024 rows, the damping chosen on a second sample, lower the loss by a fifth in 6 steps and leave the error at 1.6e-07. Undamped steps raise the loss on the second sample.
    - **On Burgers the filter's weights reach a norm of 2,359**, against 7 to 19 elsewhere: saturated units that draw the front. Self-scaled Broyden on its fixed 2,512 points then raises the loss on fresh points 8 times. It fits the points and not the equation between them.
42. **So the filter is fast because it uses more of the network, and that is also why it is hard to finish.** It reaches low errors early by moving weakly determined weights, and leaves the last error in directions that are weak for every method tried here.
43. **The filter's lead on Burgers is the optimizer's, not its weighting's.** With its rows weighted 60 so that it minimizes the same loss as every other method, the filter ends at 5.1e-05 on Burgers. That is level with its own weighting (5.6e-05) and 14 times below self-scaled Broyden from the start (7.0e-04), and it is ahead at every reading. That Broyden draws its points uniformly; with points drawn from the residual it is ahead of the plain filter (finding 57). On heat the weighting changes nothing (8.8e-10). On KdV the full loss's weighting makes the filter slower and 3 times worse at the end (8.6e-08 against 2.8e-08): there the light weighting helped.
44. **Self-scaled Broyden with the filter's light weighting** fails on Burgers on two seeds of three (1.4e-01 and 1.7e-01; the third 1.5e-03), is level on heat (3.5e-10), and is its best on KdV (3.6e-10, against 1.1e-09 with the weights of 10).

### Fronts

45. **On Allen–Cahn the filter is the best method at every reading.** The strongest baseline at every moment is self-scaled Broyden from the start with the filter's light weighting, so the two minimize the same loss:

    | | 20 s | 30 s | 60 s | 120 s | 180 s |
    |---|---|---|---|---|---|
    | Filter | 1.2e-04 | 2.5e-05 | 5.3e-06 | 3.8e-06 | 3.0e-06 |
    | Best self-scaled Broyden | 3.1e-02 | 4.7e-03 | 9.0e-05 | 1.6e-05 | 7.0e-06 |
    | Ratio | 250 | 190 | 17 | 4 | 2.3 |

    Over the last 30 s: 3.3e-06 against 9.1e-06, and 2.0e-04 for Levenberg–Marquardt, 60 times above. All three filter seeds end between 2.7e-06 and 3.5e-06.
46. **On the full loss's weighting the order holds.** The filter weighted 10 is ahead of self-scaled Broyden weighted 10 at every reading and ends 2 times below it (6.9e-06 against 1.1e-05). Both do better with the light weighting late, the filter by 2 times.
47. **Self-scaled Broyden sometimes lands on a wrong solution; the filter never does.** Runs that end above 0.09, out of three seeds:

    | Method | Wrong solution |
    |---|---|
    | Filter, either weighting | 0 of 6 |
    | Levenberg–Marquardt | 0 (but at 1e-04 to 2e-04) |
    | Self-scaled Broyden from the start | 1 |
    | The same, the filter's weighting | 0 |
    | Adam for 10 s, then self-scaled Broyden | 1 |
    | Adam for 54 s, then self-scaled Broyden | 2 |
    | Adam, then L-BFGS | 3 |

    The wrong solution is the unstable equilibrium $u = 0$ (diagnosed on seed 2 of self-scaled Broyden from the start, not a timed run):
    - It fits the initial line to 5e-05. Then the middle decays to 0 by $t \approx 1$, where the true solution grows from 0.04 to 1 near $x = \pm 0.25$.
    - $u = 0$ solves the equation exactly, so the loss pays only in thin layers: near $t = 0$, and where the middle meets the $-1$ outside. The error grows with time: 8e-02 at $t = 0.2$, 0.5 at $t = 3$, 0.8 at $t = 5$.
    - This is the causality failure of PINNs (Wang, Sankaran and Perdikaris, 2022, arXiv 2203.07404).
    - The filter on the same seed is within 2e-06 to 5e-06 at every time. Why it avoids the equilibrium is not tested.
48. **Whether Broyden fails depends on where it starts.** A timed Adam phase gives fewer Adam steps on a slower machine, and so a different start. Seed 2 after 10 s of Adam ended at 0.57 in a run 25 % slow and at 1.5e-05 at full speed. Seed 2 after 54 s of Adam reached 2.1e-05 at full speed in the first sweep and failed in both slowed reruns.
49. **The first reference hid the gap.** Graded on a solver grid 8 times finer than the output grid, whose own error is about 6e-06, the filter and self-scaled Broyden both ended near 7e-06 and looked level. On a grid 32 times finer (error about 4e-07) the filter ends at 3.3e-06 and Broyden at 9.1e-06. A tie near a reference's own error is not a tie.
50. **Burgers at $\nu = 0.003/\pi$ defeats every method at this size.**
    - No method ends below 3e-02. Levenberg–Marquardt is the least bad: 5.5e-02 over the last 30 s, one seed at 0.28.
    - Self-scaled Broyden sits at 0.22 to 0.27 from 20 s to the end, with or without Adam.
    - The filter is the worst. It is at 0.31 at 10 s and near 1 from 40 s on, with either weighting.
    - **The filter's failure is instability** (seed 0, 60 s, not a timed run): its weights reach a norm of 57,000, and the network loses even the initial and boundary values ($u(-1, t) = 0.56$ for 0). How it happens is finding 51.
    - **Levenberg–Marquardt's error is the front.** Away from it the solution is right to two digits. Its error grows from 0.03 at $t = 0.4$ to 0.36 at $t = 1$ as the front steepens and its fit of it stays about 4 times too wide.
    - The front, $u \approx -\tanh(x / 2\nu)$, is about $4\nu \approx 4 \cdot 10^{-3}$ wide. The 2,000 points are about 0.03 apart, 8 times more: a full sample puts about 3 points in the front, a filter batch one point every 15 batches.
    - **Neither the points nor the cap fix the filter** (scans on seed 0 on a shared machine, not timed runs):

      | Filter, sharp Burgers | Error at the end | Best reading |
      |---|---|---|
      | Rows drawn from the residual (30 s) | 1.2 | 0.30 |
      | The same with importance weights (30 s) | 0.30 | 0.29 |
      | Cap $10^4$ (60 s) | 0.58 | 0.28 |
      | Cap $10^6$ (60 s) | 1.0 | 0.29 |
      | Cap $10^8$ (60 s) | 1.3 | 0.25 |
      | Cap $10^6$, residual rows with weights (60 s) | 1.6 | 0.27 |

      Self-scaled Broyden with its points drawn from the residual at each redraw ends at 0.50 after 30 s (best 0.15).
      - **Rows drawn from the residual**: from a uniform pool of 4,096 points, refreshed every 25 steps, point $i$ with probability $p_i \propto |r_i| / \overline{|r|} + 1$ (RAD, Wu et al., 2023).
      - **Importance weights**: each row scaled by $(4096\, p_i)^{-1/2}$, so the expected batch loss is the uniform one.
51. **The filter's breakdown on the front is covariance windup, and the windup is also its speed.** Traced step by step on seed 0 with `trace.py`, not timed:
    - **$P$ inflates.** Dividing $P$ by $f$ each step inflates every direction the batches measure weakly. By step 1,000 the trace of $P$ is $2 \cdot 10^9$ and the median step has norm 1,100 (up to $2 \cdot 10^4$). Each step lowers its own batch's residual, so the check passes it, and $u$ barely moves: the median accepted step changes $u$ by at most 0.04 on a probe of 4,000 points. The error stays at 0.31.
    - **Then $P$ is reset.** At step 1,500 a refused step resets $P$ to the prior. With the weights that large, $P = I$ lets each step fit its 64 rows exactly: the median accepted step now changes $u$ by 2 somewhere, and the error rises from 0.31 to 1.2 by step 2,000.
    - **Damping the refused step does not help.** Retried with $R = 4, 16, 64\, I$, then skipped with $P$ kept, two seeds at full speed hold 0.24 to 0.34 from 30 to 60 s, break near 72 and 96 s, and end at 1.2 and 3.7.
52. **Bounding the growth removes the breakdown and the speed; a step limit in $u$ removes only the breakdown.** Error by steps, seed 0, `trace.py`, not timed:

    | Change to the filter | Sharp Burgers | Heat | Burgers | KdV | Allen–Cahn |
    |---|---|---|---|---|---|
    | None: $P \leftarrow P / f$ | 0.95 | 1.7e-09 | 8.1e-05 | 1.2e-07 | 4.3e-06 |
    | Directional forgetting | 0.28 | 2.7e-06 | 9.6e-02 | 1.6e-05 | 3.5e-01 |
    | Additive process noise | 0.31 | 1.1e-05 | 2.5e-03 | | |
    | A step limit on the change in $u$ | 0.32 | 1.7e-09 | 9.0e-05 | 8.7e-08 | |

    After 6,000 steps; sharp Burgers after 7,000 in the first three rows.
    - **Directional forgetting** (Hägglund 1983; Kulhavý 1987): only the subspace a batch measured is forgotten. With $S = J P J^\top$ after the update,

      $$P^{-1} \leftarrow P^{-1} - (1 - f)\, J^\top S^{-1} J$$

    - **Additive process noise**: $P \leftarrow P + (1/f - 1)\, I$. Growth is linear, not exponential.
    - **The step limit**: a step may change $u$ on a fixed probe of 1,024 points by at most $\tfrac14 \max(\max |u|, \max |u_0|)$, with $u_0$ the initial line. Over it, the rows' noise is raised 4 times and the step tried again, up to 1,024 times; then the batch is skipped. $P$ is never reset. On sharp Burgers it retries 8,332 times in 6,000 steps; on heat 281 and on KdV 35.

    The growth of $P$ where batches measure little lets the filter take Newton-sized steps there, and that is its lead on the smooth equations. The step limit keeps the growth: a step that is long in weights and short in $u$ passes. Timed, it costs 8 to 14 % of the steps (finding 56).
53. **The step limit stops the sudden breakdown, not a slow drift, and the filter still stops near 0.2 on the front.** Timed at full speed, three seeds, mean over the last 30 s:
    - Seeds 0 and 2 hold 0.25 and 0.20 to the end.
    - Seed 1 reaches 0.17 at 32 s, then drifts to 1.1 by 137 s. No step is over the limit; the error builds over about 2,000 steps.
    - By steps (`trace.py`), with rows drawn from the residual as well, it is at 0.28 after 6,000 steps with importance weights and 0.26 without, falling slowly.
54. **Levenberg–Marquardt with points drawn from the residual fits the sharp front.** Its 2,000 equation points are redrawn every 5 steps from a residual pool of 16,000 (RAD as in finding 50, refreshed at each redraw), without weights. Plain Levenberg–Marquardt redraws them uniformly as often, so the placement is the only difference. Median of three seeds:

    | | 10 s | 30 s | 60 s | 120 s | Last 30 s, mean |
    |---|---|---|---|---|---|
    | Levenberg–Marquardt, residual points | 3.3e-01 | 7.5e-02 | 8.5e-03 | 1.5e-03 | 1.1e-03 |
    | Levenberg–Marquardt | 2.4e-01 | 1.4e-01 | 1.5e-01 | 1.5e-01 | 5.5e-02 |
    | Self-scaled Broyden from the start | 2.4e-01 | 2.7e-01 | 2.5e-01 | 2.4e-01 | 2.4e-01 |

    - Over the last 30 s it is 50 times below plain Levenberg–Marquardt and 200 times below self-scaled Broyden. The seeds: 1.4e-03, 9.8e-04, 1.1e-03.
    - Before 25 s it is behind plain Levenberg–Marquardt (1.4 times at 10 s, level at 20 s).
    - Single readings move by up to 10 times as the points are redrawn: seed 1 reads 2.5e-04 and 2.5e-03 four seconds apart.
    - The pool costs 3 to 8 % of the steps (1,319 against 1,410).
    - The first runs, on battery at 0.55 of full speed, ended at 3e-03 to 5e-03: the error is still falling at the end.
55. **Residual points help Levenberg–Marquardt where the solution has a layer, and only there.** Mean over the last 30 s, median of three seeds:

    | Equation | Levenberg–Marquardt | The same, residual points | Gain |
    |---|---|---|---|
    | Heat | 1.1e-07 | 1.2e-07 | none |
    | KdV | 8.9e-07 | 8.1e-07 | none |
    | Allen–Cahn | 2.0e-04 | 1.0e-04 | 2 |
    | Burgers | 1.1e-03 | 4.2e-05 | 26 |
    | Burgers, $\nu = 0.003/\pi$ | 5.5e-02 | 1.1e-03 | 50 |

    On Burgers it is the best of all methods to 30 s (3.1e-02 at 10 s) and level with the plain filter after (4.2e-05 against 5.6e-05 over the last 30 s). Self-scaled Broyden gains more from the same points and leads it after 30 s (finding 57). On Allen–Cahn the filter is still 30 times below it.
56. **At full speed the step limit is level with the plain filter on three equations and costs 4 times on Allen–Cahn.** Mean over the last 30 s, median of three seeds:

    | Equation | Filter | With the step limit | Best baseline | Steps, with the limit |
    |---|---|---|---|---|
    | Heat | 9.6e-10 | 1.4e-09 | 2.0e-10 | 9,617 against 10,892 |
    | Burgers | 5.6e-05 | 4.4e-05 | 2.3e-05 | 9,701 against 11,018 |
    | KdV | 2.8e-08 | 9.2e-09 | 3.4e-10 | 7,962 against 8,932 |
    | Allen–Cahn | 3.3e-06 | 1.4e-05 | 9.1e-06 | 10,071 against 10,792 |
    | Burgers, $\nu = 0.003/\pi$ | 1.1 | 0.25 | 1.1e-03 | 9,901 against 11,513 |

    The best baseline includes the published methods with points drawn from the residual (finding 57).

    - On KdV it helps two seeds of three, by 5 and 2 times (5.2e-09 against 2.8e-08, 9.2e-09 against 2.2e-08). The third is 1.5 times worse (4.8e-08 against 3.1e-08).
    - On Allen–Cahn it is level to 30 s (3.4e-05 against 2.5e-05), then stays near 1.6e-05 from 60 to 120 s while the plain filter falls to 3.8e-06. All three seeds are 3 to 6 times worse. It retries 344 to 521 times per run. Why the limit stalls it late is not tested.
    - So the limit stops the sudden breakdown on the sharp front, and on Allen–Cahn it costs the lead over self-scaled Broyden late (1.4e-05 against 9.1e-06 on the same loss over the last 30 s).
57. **Points drawn from the residual belong to the baseline, and on Burgers they take the filter's lead.** Self-scaled Broyden's paper redraws uniform points every 500 iterations (Urbán, Stefanou and Pons, 2024). Drawing them from the residual at each redraw, from a pool of 16,000, combines it with a second published method (RAD, Wu et al., 2023). So the bar includes that combination, and Levenberg–Marquardt with residual points. Mean over the last 30 s, median of three seeds:

    | Equation | Self-scaled Broyden | The same, residual points |
    |---|---|---|
    | Heat | 3.4e-10 | 5.4e-10 |
    | KdV | 1.1e-09 | 4.5e-10 |
    | Allen–Cahn | 1.1e-05 | 1.6e-05 |
    | Burgers | 7.0e-04 | 2.3e-05 |
    | Burgers, $\nu = 0.003/\pi$ | 0.24 | 0.20 |

    - **On Burgers it is 30 times better.** Against it the plain filter is 1.5 to 7 times behind the best baseline at every reading. The 14 times of finding 43 were against Broyden on uniform points.
    - Elsewhere the residual points change Broyden by less than 3 times.
    - On the sharp front it stays near 0.2, where Levenberg–Marquardt with the same points reaches 1.1e-03. Broyden redraws every 500 steps and keeps its $H$ across redraws; Levenberg–Marquardt redraws every 5 steps and keeps nothing. Which of the two matters is not tested.
58. **The filter needs the residual points too, and then it leads Burgers from 30 s.** With the step limit, and rows drawn from the residual with importance weights (a pool of 4,096 refreshed every 25 batches). Error divided by the best baseline's at each reading, median of three seeds; below 1 is ahead:

    | Equation | 10 s | 30 s | 60 s | 90 s | 120 s | 180 s | Last 30 s, mean |
    |---|---|---|---|---|---|---|---|
    | Heat | 0.42 | 0.14 | 0.84 | 3.7 | 6.2 | 5.2 | 5.7 |
    | Burgers | 5.6 | 0.34 | 0.52 | 0.68 | 1.0 | 0.95 | 0.57 |
    | KdV | 0.89 | 1.1 | 16 | 35 | 60 | 83 | 78 |
    | Allen–Cahn | 0.08 | 0.004 | 0.10 | 0.19 | 0.30 | 0.49 | 0.46 |
    | Burgers, $\nu = 0.003/\pi$ | 2.0 | 4.2 | 35 | 180 | 220 | 4,000 | 1,100 |

    - **Burgers**: 1.3e-05 over the last 30 s, against 2.3e-05 for Broyden with residual points and 5.6e-05 for the plain filter. It is slow at first: 0.18 at 10 s, where the plain filter is at 0.054.
    - **Allen–Cahn**: it wins back most of what the step limit cost (4.2e-06 against 1.4e-05; the plain filter 3.3e-06) and leads every baseline at every reading.
    - **Sharp Burgers**: two seeds of three break down after 120 s and end at 1.0 and 1.3, so the step limit does not hold there with these rows. Why is not tested.
59. **The filter can choose its own rows, and on Burgers that puts it ahead of every baseline from 30 s.** Each step draws 4 times the equation rows it needs (192 for 48) and keeps the ones a greedy rule picks, one at a time:

    $$
    j^\star = \arg\max_j \frac{\tilde r_j^{\,2}\, s_j}{s_j + 1}, \qquad s_j = J_j \tilde P J_j^\top
    $$

    - **$\tilde r_j$**: row $j$'s residual after the rows already picked have been applied (its innovation).
    - **$s_j$**: row $j$'s predicted variance, with $\tilde P$ the covariance given those rows.
    - **The score** is the first-order fall of row $j$'s square when it is measured: residual and uncertainty together.
    - **How**: a pivoted Cholesky factorization of the candidates' $J P J^\top + I$ (208 by 208, `pick_rows`). A neighbour of a picked row loses its score, so the batch spreads. The initial and boundary rows are always kept.
    - **Why**: the windup of finding 51 is what recursive least squares calls a lack of persistent excitation, directions that no row measures. A PINN can choose its rows.

    No step limit, no residual pool, no importance weights. Mean over the last 30 s, median of three seeds:

    | Equation | Filter | Rows chosen | Best baseline | Steps, rows chosen |
    |---|---|---|---|---|
    | Heat | 9.6e-10 | 6.7e-10 | 2.0e-10 | 6,259 against 10,892 |
    | Burgers | 5.6e-05 | 8.9e-06 | 2.3e-05 | 6,381 against 11,018 |
    | KdV | 2.8e-08 | 8.9e-08 | 3.4e-10 | 5,400 against 8,932 |
    | Allen–Cahn | 3.3e-06 | 5.3e-06 | 9.1e-06 | 6,237 against 10,792 |
    | Burgers, $\nu = 0.003/\pi$ | 1.1 | 0.32 | 1.1e-03 | 6,106 against 11,513 |

    - **Burgers**: all three seeds end between 6.3e-06 and 1.0e-05. Its error over the best baseline's is 2.1 at 10 s, then 0.17, 0.30, 0.40, 0.72 and 0.49 at 30, 60, 90, 120 and 180 s. The best baseline there is Levenberg–Marquardt and then self-scaled Broyden, both on residual points.
    - **Allen–Cahn**: ahead of every baseline at every reading (0.01 to 0.69 of the best), and 1.6 times behind the plain filter at the end.
    - **Heat**: level with the plain filter at the end and 2 times behind it at 20 s. Still 3.4 times behind self-scaled Broyden.
    - **KdV**: 3 times worse than the plain filter, on two seeds of three.
    - **Sharp Burgers**: no breakdown on any seed, without the step limit: 15 to 51 steps refused, against 412 to 2,471. It still stops near 0.3.
    - **Cost**: 1.75 times per step, for the Jacobian and $P J^\top$ of 4 times the rows. By steps the gain on Burgers is 9 times at 6,000 steps (seed 0); by seconds it is 6.
60. **What the choice needs: the residual gives the accuracy, the uncertainty stops the windup.** Screens by steps, not timed: seed 0, the geometric mean of the readings from 4,500 to 6,000 steps (`run.py --by-steps`).

    | Equation rows | Heat | Burgers | KdV | Allen–Cahn | Sharp Burgers | Steps refused on the front |
    |---|---|---|---|---|---|---|
    | Uniform | 1.5e-09 | 8.6e-05 | 8.4e-08 | 3.3e-06 | 1.2 | 1,122 |
    | Largest residuals, of 4 times | 1.2e-09 | 1.9e-05 | 1.4e-07 | 4.0e-06 | 1.1 | 402 |
    | Most information, of 4 times | 1.3e-09 | 2.1e-05 | 4.8e-07 | 7.9e-05 | 0.37 | 4 |
    | Residual and uncertainty, of 2 times | 1.9e-09 | 6.3e-05 | 5.4e-08 | 4.5e-06 | 1.1 | 1,620 |
    | The same, the 2 times screened from 8 | 1.1e-09 | 1.3e-05 | 2.2e-08 | 8.5e-06 | 0.39 | 110 |
    | Residual and uncertainty, of 4 times | 7.0e-10 | 1.0e-05 | 7.9e-08 | 7.4e-06 | 0.21 | 15 |

    - **Largest residuals**: the 48 candidates with the largest $|r|$; no Jacobian of the others is needed.
    - **Most information**: each pick is the largest $s_j$, which maximizes $\log\det(J_B P J_B^\top + I)$ over the batch $B$ (D-optimal design).
    - **Screened**: 8 times as many points, of which 2 times are passed on, drawn by $|r| / \overline{|r|} + 1$ as RAD does.
    - **The residual carries the Burgers gain**: 4.5 times of the 8.6.
    - **The uncertainty carries the stability**: on the front only the rules that use it on 4 times the rows stop the breakdown (4 and 15 refused steps, against 402 with the residual alone). Information alone is 24 times worse on Allen–Cahn.
    - Twice the rows are too few, unless screened by residual first.
    - Steps refused are counted over 6,000 steps, 10,000 for uniform rows.
61. **With the data built into the network, the filter that chooses its rows fits the sharp front.** By steps, seed 0, as in finding 60; timed runs are queued. The network is

    $$
    u = g + \tau\,(1 - s^2)\, N_\theta, \qquad g = u_0(x) + \tfrac{1-s}{2}\,\big(b(x_0, t) - u_0(x_0)\big) + \tfrac{1+s}{2}\,\big(b(x_1, t) - u_0(x_1)\big)
    $$

    - **$\tau$**: time from 0 to 1 across the window. **$s$**: $x$ from $-1$ to 1 across the domain.
    - **$g$**: equals the initial data $u_0$ at $\tau = 0$ and the boundary data $b$ at $s = \pm 1$ (Lagaris et al., 1998; Sukumar and Srivastava, 2022).
    - Every row of a batch is then an equation row, and no loss weight is left.

    | | Heat | Burgers | KdV | Allen–Cahn | Sharp Burgers |
    |---|---|---|---|---|---|
    | Filter | 1.5e-09 | 8.6e-05 | 8.4e-08 | 3.3e-06 | 1.2 |
    | Data built in | 1.7e-10 | 8.1e-05 | 1.6e-05 | 5.2e-06 | 0.10 |
    | Rows chosen | 7.0e-10 | 1.0e-05 | 7.9e-08 | 7.4e-06 | 0.21 |
    | Both | 7.5e-11 | 4.4e-06 | 1.2e-06 | 2.4e-06 | 8.3e-04 |

    - **Sharp Burgers**: 3.7e-02 at 1,000 steps, 2.8e-03 at 2,000, 8.3e-04 at 4,000, with 5 steps refused. Neither change alone goes below 0.1.
    - **Burgers**: 20 times below the plain filter, and 5 times below self-scaled Broyden on residual points at its 8,000 steps (2.3e-05).
    - **Heat gains under every method**: 9 times for the filter, 19 for Levenberg–Marquardt, 38 for self-scaled Broyden.
    - **KdV fails with the data built in**, for the filter (190 times worse; 15 times when it chooses its rows) and for self-scaled Broyden (140 times), not for Levenberg–Marquardt. The cause is a missing condition on the right side (finding 63).
    - The same change under the published methods, without and with the data built in (their last quarter of 1,000 and 8,000 steps):

      | | Heat | Burgers | KdV | Allen–Cahn | Sharp Burgers |
      |---|---|---|---|---|---|
      | Levenberg–Marquardt, residual points | 1.8e-07, 9.7e-09 | 6.4e-05, 5.9e-05 | 9.3e-07, 1.5e-06 | 1.8e-04, 5.6e-05 | 2.2e-03, 7.2e-04 |
      | Self-scaled Broyden, residual points | 6.4e-10, 1.7e-11 | 2.3e-05, 2.5e-05 | 4.5e-10, 6.2e-08 | 1.9e-05, 7.1e-06 | 0.50, 0.34 |

      Both are combinations of published methods, so both are baselines: on heat Broyden with the data built in reaches 1.7e-11, and on the front Levenberg–Marquardt reaches 7.2e-04 in 1,000 steps.
62. **Two changes that do not help** (by steps, seed 0).
    - **$\sin$ in place of $\tanh$** is worse on the two equations tried so far, Burgers and Allen–Cahn. Under the filter: 0.44 against 8.6e-05 on Burgers, with 438 steps refused against 3, and 3.9e-03 against 3.3e-06 on Allen–Cahn. Under Levenberg–Marquardt: 8 and 32 times worse. So saturated $\tanh$ units are not what winds $P$ up. The first layer's frequency is 1, not SIREN's 30.
    - **Averaging the filter's weights** over the last part of the run (Polyak, 1990; Ruppert, 1988):

      $$
      \bar\theta_k = \bar\theta_{k-1} + \frac{\theta_k - \bar\theta_{k-1}}{\max(1, k/a)}
      $$

      - **$\bar\theta_k$**: the mean of the last $k/a$ weight vectors, graded in place of $\theta_k$. The filter itself continues from $\theta_k$.
      - Over the last twentieth ($a = 20$) it is within 2 times of $\theta_k$ on all five equations between 7,500 and 10,000 steps: 1.6 times better on Burgers, 2 times worse on KdV.
      - Over the last quarter ($a = 4$) it is 15 to 140 times worse on the four smooth equations.
      - So the filter's late error is not a jitter around a fixed point: the weights are still moving, and a mean over them lags.

63. **KdV needs its slope on the right side, and with it built in the data help there too.** By steps, seed 0, as in finding 60.

    $$
    u_t + 6 u u_x + u_{xxx} = 0: \qquad e^{i(kx - \omega t)} \ \Rightarrow\ \omega = -k^3, \qquad \frac{d\omega}{dk} = -3k^2 < 0
    $$

    - **$d\omega/dk$**: the group velocity. Every wave of the linear part travels left, so information enters at the right side.
    - **The conditions the equation takes on an interval**: one on the left ($u$) and two on the right ($u$ and $u_x$). The problem here, like many KdV benchmarks, gives $u$ on each side and no slope.
    - **The network with the slope built in** (`@hardx`):

      $$
      u = g - \frac{x_1 - x_0}{4}\,(1 - s^2)\,\sigma(t) + \tau\,(1 + s)(1 - s)^2\,N_\theta, \qquad \sigma(t) = b_x(x_1, t) - g_x(x_1, t)
      $$

      - **$\sigma$**: the slope that $g$ lacks on the right side. The term in front of it vanishes on both sides and has slope 1 at $x_1$.
      - **$(1+s)(1-s)^2$**: zero on both sides, with zero slope on the right.

    | KdV, late error | Filter | Filter choosing its rows | Self-scaled Broyden |
    |---|---|---|---|
    | Data in the loss | 8.4e-08 | 7.9e-08 | 4.5e-10 (residual points) |
    | Initial line built in (`@hardic`) | 1.4e-05 | 1.8e-06 | 2.6e-08 |
    | Initial line and both sides built in (`@hard`) | 1.6e-05 | 1.2e-06 | 1.8e-08 |
    | And the slope on the left (`@hardxl`, the control) | 1.2e-05 | | 1.2e-08 |
    | And the slope on the right (`@hardx`) | 7.6e-08 | 1.1e-08 | 1.0e-09 |

    - **The factor $1 - s^2$ is not the cause**: the initial line alone built in fails as much.
    - **Where the error is** (the filter with `@hard` after 2,000 steps, `results/queue/kdv_map.py`): root mean square 4.9e-05 for $x$ in $[10, 12]$ late in time, falling to 1.6e-08 at the left end. The slope at $x = 12$ is wrong by 1.2e-04, more than the true slope's largest value there (9.1e-05); at $x = -10$ by 7.5e-08. With the data in the loss the slope at $x = 12$ is wrong by 1.8e-07.
    - **The control**: the slope built in on the left, where the equation takes none, changes nothing (1.2e-05 for the filter, 1.2e-08 for self-scaled Broyden).
    - **With the slope on the right** the filter choosing its rows reaches 1.1e-08 (6.1e-09 at 6,000 steps and falling), 7 times below the same filter with the data in the loss, and self-scaled Broyden 1.0e-09 (5.3e-10 at 8,000 steps).
    - **Why the loss without the slope still has one minimum** (a reading, not a measurement): a $\tanh$ network is analytic, and an analytic solution is fixed by the equation and the initial line alone. But solutions with a wrong slope that is flat at $t = 0$ satisfy every row almost exactly, so the slope is held only weakly, and how well a method finds it depends on the network's form. Late errors on KdV without the slope measure that as much as the optimizer.

### A coarse solve as a measurement

64. **A coarse classical solve measures the network's error.** By steps, seed 0; `coarse.py`, `defect.py`. The equation is $f(u, u_x, u_{xx}, u_{xxx}, u_t) = 0$.

    $$
    \mathcal{L}_\theta\, e = r, \qquad \mathcal{L}_\theta = f_{u_t}\,\partial_t + f_u + f_{u_x}\,\partial_x + f_{u_{xx}}\,\partial_{xx} + f_{u_{xxx}}\,\partial_{xxx}
    $$

    - **$e = u_\theta - u$**: the network's error, the unknown.
    - **$r$**: the equation's residual at the network, by automatic differentiation, so exact at every node.
    - **$f_{u}, f_{u_x}, \dots$**: the equation's partial derivatives at the network. $\mathcal{L}_\theta$ is the equation linearized about $u_\theta$; for a linear equation it is the equation.
    - **The data of $e$**: the network's misfit on the initial line and the sides (zero when the data are built in), and on KdV the slope's misfit on the right side.
    - **$e_h$**: $e$ on $n \times n$ cells, by second-order differences in space and Crank–Nicolson in time, one dense solve per time level.
    - **Miss** $= \operatorname{rms}(e_h - e) / \operatorname{rms}(e)$ at the nodes: the part of the error the measurement gets wrong.

    | Miss, lowest to highest over the readings | $n = 16$ | 32 | 64 | 128 |
    |---|---|---|---|---|
    | Heat, `filter64g25@hard`, steps 250 to 3,750 (error 1.8e-06 to 1.4e-10) | 0.31–1.9 | 0.08–0.48 | 0.020–0.12 | 0.005–0.029 |
    | KdV, `filter64g25@hardx`, steps 250 to 2,000 (error 2.6e-04 to 2.1e-07) | 1.2–2.5 | 0.76–3.1 | 0.11–0.35 | 0.022–0.065 |

    - **On 64 cells a side the measurement is right to 2–12 % on heat and 11–35 % on KdV**, at every level of error, down to 1.4e-10. It falls 4 times per doubling of $n$ on heat, as a second-order scheme should.
    - **It needs no exact solution.** The residual is exact; only the operator is coarse. A measurement that is zero means the residual is zero at the nodes, not that a finite-difference solution was reached.
    - **Cost**: 0.2 to 0.4 s at $n = 64$ and about 1 s at $n = 128$, on a shared efficiency core with dense solves in Python. Not timed on an idle core.
    - **It fails on Burgers** at these grids (miss from 50 to $10^{38}$): the front is not resolved, and Crank–Nicolson is unstable for the term $u_x e$ once $\lvert u_x\rvert\,\Delta t > 2$. A front needs an upwind scheme or a grid that follows it.
    - **Before training** the miss is 0.30 at $n = 128$ on KdV and under 0.001 on heat: about a poor network the linearized equation is the wrong one, and for a linear equation there is nothing to linearize.
    - **Prior work**: Krasowski et al. (2026, arXiv 2603.15526) solve this error equation by finite differences for linear equations with the data built in, as an estimate after training. New here: the equation linearized about the network (KdV), the data misfits as the error's data, a check of the measurement by a second grid (finding 66), and its use inside training (findings 65, 66).

65. **One step on the measured error cuts heat's error 2 to 5 times in mid-run.** By steps, seed 0; `correct.py`, on `filter64g25@hard`, without disturbing the run.

    $$
    \delta = -(A^\top A + \lambda I)^{-1} A^\top e_h, \qquad A = \frac{\partial u_\theta}{\partial \theta} \ \text{at the interior nodes}
    $$

    - **$A$**: a fit of values, with no derivative of $u$ in $x$ or $t$: the equation's operator is not in the matrix.
    - **$\lambda$**: from $10^{-16}$ to $10^{-6}$ times the mean diagonal of $A^\top A$, six values. The one kept gives the smallest error when the coarse solve measures again after the step. That choice needs no exact solution, and at every reading it was the best of the six.
    - **Unfit** $= \lVert A\delta + e_h \rVert / \lVert e_h \rVert$: the part of the measured error the step could not reach.

    | Step of the run | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 |
    |---|---|---|---|---|---|---|
    | Error before | 1.8e-06 | 4.9e-08 | 9.1e-10 | 8.5e-10 | 2.6e-10 | 1.6e-10 |
    | Error after the step | 2.8e-06 | 1.0e-08 | 3.2e-10 | 1.8e-10 | 1.3e-10 | 1.3e-10 |
    | Gain | 0.6 | 4.7 | 2.9 | 4.6 | 1.9 | 1.2 |
    | Unfit | 0.62 | 0.21 | 0.34 | 0.21 | 0.50 | 0.80 |

    - **$n = 64$ and $n = 128$ give the same step** (errors after within 2 %): the measurement is not what limits it.
    - **The network is.** Near the floor 80 % of the measured error lies where $A$ has almost no reach at a damping the step survives. The same directions stop the handoff to self-scaled Broyden (finding 41).
    - **At step 250 the step makes the error worse**, and the second measurement says so (1.4e-06 against 8.7e-07 before): the step is refused without an exact solution.

66. **Rows on the measured solution inside the filter help for 500 steps and hurt after, even when the measurement is exact.** By steps, seed 0, 3,000 steps; `filter64g25u64w10`.

    $$
    \rho_j = w\,\big(u_\theta(z_j) - U(z_j)\big), \qquad U = u_{\theta_k} - e_h, \qquad w = \gamma\,\frac{\operatorname{rms}(r)}{\operatorname{rms}(e_h)}
    $$

    - **$\rho_j$**: 16 of each batch's 64 rows, at nodes $z_j$ drawn at random. They weigh every frequency of the error alike; an equation row weighs it by the operator's symbol.
    - **$U$**: the measured solution on 64 × 64 cells, solved again every 10 steps (step $k$) and held between.
    - **$w$**: with $\gamma = 1$ a measured row is as large as an equation row. Here $\gamma = 10$.
    - **The second grid**: the measurement is used only if the solve on 32 cells agrees with it to within half its size. Otherwise $w = 0$ until the next solve.
    - **Oracle**: the exact solution in place of $U$, the bound on what any coarse solver could give.

    | Error at step | 250 | 500 | 1,000 | 2,000 | 3,000 |
    |---|---|---|---|---|---|
    | Heat (`@hard`), the filter | 1.8e-06 | 4.9e-08 | 8.5e-10 | 1.6e-10 | 2.7e-10 |
    | Heat, with measured rows | 6.5e-07 | 2.4e-08 | 8.9e-10 | 8.2e-10 | 8.9e-10 |
    | Heat, oracle | 5.0e-07 | 9.3e-09 | 2.2e-09 | 5.9e-10 | 5.3e-10 |
    | KdV (`@hardx`), the filter | 2.6e-04 | 1.2e-05 | 1.1e-06 | 2.1e-07 | 9.2e-08 |
    | KdV, with measured rows | 4.1e-04 | 3.7e-05 | 1.2e-06 | 2.6e-07 | 1.1e-07 |
    | KdV, oracle | 8.0e-05 | 5.3e-06 | 3.5e-06 | 2.7e-07 | 3.4e-07 |

    - **Early gain**: 2 to 3 times on heat with the measurement and 4 to 5 with the oracle; 2 to 3 on KdV with the oracle.
    - **Late loss**: 2 to 5 times on heat and up to 4 on KdV, with the oracle as well. Exact values of the solution do not lower the filter's floor, so the floor is not a lack of information about $u$ (finding 69).
    - **The second grid refuses most measurements**: 241 of 300 on heat and 286 of 300 on KdV, where 32 cells resolve nothing (finding 64). On KdV the method is then the filter with 16 fewer equation rows.
    - **Cost**: not timed. A pair of solves is 0.3 to 0.5 s here (finding 64), several filter steps.
    - **Dropped in this form.** What stays is the measurement itself, as an error estimate that needs no exact solution (findings 64, 65).

### Size and the late floor

67. **A chain of local networks in time is dropped** (M11). By steps, seed 0, 6,000 steps, with the dense $P$: the test of the network's form before any banded filter is built for it.

    $$
    u_\theta(x, t) = \sum_{m=1}^{4} w_m(t)\, N_m(x, t; \theta_m), \qquad w_m = \cos^2\!\big(\tfrac{\pi}{2} z_m\big) \ \text{for } \lvert z_m \rvert < 1, \quad z_m = \frac{\tau - c_m}{h}
    $$

    - **$N_m$**: four networks of 3 layers of 15 units, 2,164 weights together, against 2,241 in the one network of 3 × 32.
    - **$w_m$**: windows in scaled time $\tau$ centred at $c_m$, $h$ apart. Neighbours sum to 1 and no others overlap, so a row touches two networks at most.

    | Late error | Heat | Burgers | Allen–Cahn |
    |---|---|---|---|
    | One network (`filter64g25`) | 1.5e-09 | 8.6e-05 | 3.3e-06 |
    | The chain (`filter64g25@chain4w15`) | 1.6e-08 | 3.7e-04 | 3.5e-05 |
    | Times worse | 11 | 4.3 | 11 |

    - **The kill rule** (more than 3 times worse at equal weights on three of five) is met on the first three; KdV and the sharp front were stopped.
    - **What it leaves open**: size. A banded filter over this chain can at best equal these numbers. The dense $P$ still costs the square of the number of weights.

68. **The filter's late floor is not round-off.** By steps, seed 0.

    $$
    P = S S^\top, \qquad F = J S = U \Sigma V^\top, \qquad S \leftarrow S\,\big(I + V D V^\top\big)/\sqrt{f}, \quad D = (I + \Sigma^2)^{-1/2} - I
    $$

    - **$S$**: a square root of $P$, carried in place of $P$ (`rfilter64g25`). The update is the same in exact arithmetic.
    - **Why it was tried**: $P - K J P$ subtracts matrices of the size of $P$'s largest entry. With variances at the cap of $10^{12}$ that holds $P$ to about $10^{-4}$ per entry, far above the variances of the well-measured directions. $S$ has the square root of that range.

    | Late error | Covariance form | Square-root form | Cap $10^{8}$ in place of $10^{12}$ |
    |---|---|---|---|
    | Heat, `@hard` (steps 2,250 to 3,000) | 2.4e-10 | 2.3e-10 | 1.5e-08 |
    | KdV, `@hardx` (steps 4,500 to 6,000) | 7.6e-08 | 8.7e-08 | |

    - **The floor is the same in both forms.** Round-off in $P$ is not what stops the filter.
    - **A lower cap is 60 times worse.** The filter needs the range: the cap is reached on a quarter of the steps (1,569 of 6,000 on heat).

69. **The late error is a bias on heat and a jitter on KdV** (`tail.py`, by steps, seed 0). The mean of the solution over the last part of the run, not of the weights (finding 62):

    $$
    \bar u_k = \bar u_{k-1} + \frac{u_{\theta_k} - \bar u_{k-1}}{\max(1, k/a)}, \qquad e_k = b + n_k \ \Rightarrow\ \lVert \bar e \rVert \approx \sqrt{b^2 + n^2 / N}
    $$

    - **$\bar u_k$**: the mean of the network's values on the grading grid over the last $k/a$ readings, one reading every 5 steps, $a = 20$. It is not a network.
    - **$b$**: the part of the error that stays from step to step, the bias. **$n_k$**: the part that changes, the jitter. A mean over $N$ readings keeps $b$ and divides $n$ by $\sqrt{N}$.

    | Step | Heat `@hard`, $u_\theta$ | mean | KdV `@hardx`, $u_\theta$ | mean |
    |---|---|---|---|---|
    | 500 | 4.9e-08 | 1.8e-08 | 1.2e-05 | 8.3e-06 |
    | 1,000 | 8.5e-10 | 2.7e-10 | 1.1e-06 | 4.5e-07 |
    | 1,500 | 1.6e-10 | 1.5e-10 | 5.5e-07 | 1.8e-07 |
    | 2,000 | 1.6e-10 | 1.4e-10 | 2.1e-07 | 8.5e-08 |
    | 2,500 | 4.3e-10 | 1.3e-10 | 3.0e-07 | 4.3e-08 |
    | 3,000 | 2.7e-10 | 1.4e-10 | 9.2e-08 | 5.3e-08 |

    - **Heat**: from 1,500 steps the mean stays at 1.3e-10 to 1.5e-10 and the network is at it or up to 3 times above. The floor is a bias: more steps, a longer memory or an average do not lower it.
    - **KdV**: the mean is 1.7 to 6.9 times below the network at every reading from 750 steps, 2.7 times at the median, and still falling. Two thirds of the network's error there is jitter.
    - **The same mean over the weights loses** (finding 62: 2 times worse on KdV). The weights wander along directions that barely change $u$; their mean lags, the solution's does not.
    - **Not a method yet**: $\bar u$ lives on a grid. What it says is that the filter's gain is too large late on KdV, which a longer memory would lower (finding 71).

### Error bars and the cap

70. **The filter's covariance gives error bars of the right size, and a bar computed after training is steadier** (`bars.py`, by steps, seed 0, 4,000 steps).

    $$
    s(z)^2 = a(z)^\top P\, a(z), \qquad q = \frac{1}{m}\, r^\top \big(J P J^\top + I\big)^{-1} r, \qquad \text{bar}(z) = \sqrt{q}\; s(z)
    $$

    - **$a(z)$**: $\partial u_\theta(z) / \partial \theta$. **$s(z)$**: the filter's standard deviation of $u$ at the point $z$, for rows of unit noise.
    - **$q$**: the noise the rows show, the mean over 16 fresh batches of $m = 64$ rows. It is 1 for a filter whose model holds, and $10^{-9}$ to $10^{-16}$ here: the rows are far more exact than the unit noise assumed, so $P$ alone is no bar.
    - **Control**: the linearized Laplace bar on one sample of all the rows, with no filter: $P_L = (J^\top J + I)^{-1}$ and $q_L = \lVert r \rVert^2 / (N - p)$.
    - **Size**: $\text{rms}(e) / \text{rms}(\text{bar})$ over 1,024 nodes, $e$ the true error. 1: the bar has the error's size; below 1 it is too wide.
    - **Within 2**: the share of nodes with $\lvert e \rvert \le 2\,\text{bar}$. 0.95 for a normal error with that bar.
    - **Shape**: the rank correlation of $\lvert e \rvert$ and the bar over the nodes. 1: the bar is large where the error is. **Residual**: the same with the equation's residual in place of the bar, the indicator every PINN has.

    Readings from step 1,000 (14 per run), medians:

    | | Size | Within 2 | Shape | Size, Laplace | Within 2 | Shape | Residual |
    |---|---|---|---|---|---|---|---|
    | Allen–Cahn | 0.69 | 0.95 | 0.63 | 0.23 | 1.00 | 0.64 | 0.23 |
    | Heat | 0.66 | 1.00 | 0.25 | 0.55 | 1.00 | 0.13 | 0.09 |
    | KdV `@hardx` | 0.66 | 1.00 | 0.66 | 0.63 | 0.99 | 0.71 | 0.34 |

    - **Size.** The filter's bar is within 2 times of the error on 11, 6 and 10 of the 14 readings. The Laplace bar is within 2 times on 8 and 11 on heat and KdV and 2.6 to 6 times too wide at every reading on Allen–Cahn.
    - **Where the filter's bar fails.** On 2, 1 and 4 readings it is 10 to 200 times too wide: $q$ comes from 16 batches and one bad batch moves it. After the filter starts $P$ again (a refused batch, between steps 3,250 and 3,500 on heat and 3,500 and 3,750 on Allen–Cahn) fewer nodes are within 2: 0.69 to 0.79 on heat, where the bar is 2 to 3 times too narrow, and 0.74 to 0.94 on Allen–Cahn. From step 1,000 the Laplace bar is at most 6.3 times too wide and at most 1.2 times too narrow.
    - **Shape.** On Allen–Cahn and KdV both bars say where the error is (0.63 to 0.71), 2 to 3 times better than the residual. On heat neither does: the error there is one smooth mode and the bar is flat.
    - **Before the error is small** (Allen–Cahn, steps 250 to 750, error above $10^{-3}$) both bars are 3.5 to 17 times too narrow. The bar is a linearization about the network; it holds once the network is near the solution.
    - **What it suggested**: the Laplace bar for any trained network, since the filter's $P$ adds nothing a single factorization after training does not give. Tested in the package and dropped (finding 73).

71. **A memory that grows faster is slower, and ends no lower** (by steps, seed 0, 6,000 steps).

    $$
    f_k = 1 - \frac{1}{\max(20,\; k/a)}, \qquad a = 25,\ 10,\ 5,\ 2
    $$

    - **$a$**: at step $k$ the filter remembers the last $k/a$ batches. A smaller $a$ is a longer memory and a smaller gain late (`g25`, `g10`, `g5`, `g2`).

    | Late error, steps | Heat `@hard`, $a = 25$ | 10 | 5 | 2 | KdV `@hardx`, $a = 25$ | 10 |
    |---|---|---|---|---|---|---|
    | 500 to 1,000 | 3.4e-09 | 3.3e-08 | 3.9e-07 | 5.4e-06 | 3.2e-06 | 6.0e-06 |
    | 2,250 to 3,000 | 2.4e-10 | 3.3e-10 | 1.1e-08 | 6.9e-07 | 1.6e-07 | 2.9e-07 |
    | 4,750 to 6,000 | 1.5e-10 | 1.3e-10 | 1.5e-09 | 3.0e-07 | 7.6e-08 | 1.2e-07 |

    - **Heat**: every longer memory is slower. $a = 10$ reaches the same floor 2,000 steps later; $a = 5$ and $a = 2$ have not reached it at 6,000.
    - **KdV**: $a = 10$ is 1.6 to 2 times worse at every reading. The jitter of finding 69 is not removed by a smaller gain; the runs with $a = 5$ and $a = 2$ were stopped.
    - **Kept**: $a = 25$.

72. **The filter's late floor is the cap on its variances** (by steps, seed 0). Finding 68 held the cap at $10^{12}$; the square-root form can raise it.

    $$
    \text{rate}(\lambda) = \min\!\big(1 - f,\; C \lambda\big), \qquad \text{a direction stays as it is while } C\,\lambda\,k \lesssim 1
    $$

    - **$\lambda$**: the information one batch gives about a direction of the weights, $v^\top J^\top J\, v$.
    - **$C$**: the cap on a variance. With variance at most $C$ the gain along $v$ is at most $C\lambda / (C\lambda + 1)$.
    - **rate**: the share of the error along $v$ that one batch removes. Well-measured directions are corrected at $1 - f$, the forgetting; weak ones at $C\lambda$; after $k$ steps those with $\lambda \lesssim 1/(Ck)$ have not moved.
    - **Why only now**: $P$ itself holds 16 decades between its variances in double precision, so a cap above $10^{12}$ needs $S$ with $P = S S^\top$ (`rfilter64c20g25`: cap $10^{20}$).

    | Late error | Cap $10^{8}$ | $10^{12}$ | $10^{16}$ | $10^{20}$ | $10^{24}$ | Steps at the cap, $10^{12}$ |
    |---|---|---|---|---|---|---|
    | Heat `@hard` (steps 2,250 to 3,000) | 1.5e-08 | 2.4e-10 | 5.4e-12 | 3.2e-13 | 2.8e-13 | 26 % |
    | Heat, data in the loss (4,750 to 6,000) | | 1.5e-10 | | 2.0e-11 | | |
    | KdV `@hardx` (4,750 to 6,000) | | 7.6e-08 | 3.5e-08 | 3.0e-08 | | 23 % |
    | Allen–Cahn `@hard` (4,750 to 6,000) | | 5.2e-06 | | 1.8e-06 | | 3 % |
    | Burgers `@hard` (4,750 to 6,000) | | 8.1e-05 | | 2.8e-05 | | 0 |

    - **Heat**: each 4 decades of cap lower the floor 62, 44 and 17 times, up to $10^{20}$. At $10^{24}$ and at $10^{28}$ no variance reaches the cap in 3,000 steps: the two runs are the same, 2.8e-13. The best baseline with the same network (self-scaled Broyden `@hard`) stops at 2.0e-11 from 4,750 to 8,000 steps: the filter is 60 times below it, by steps.
    - **Heat with the data in the loss**: 7.5 times lower, 1.5e-10 to 2.0e-11. It stays 60 times above the run with the data built in.
    - **KdV and Allen–Cahn**: 2.5 and 2.9 times lower. KdV has most of it by $10^{16}$; its late error is mostly jitter (finding 69), which the cap does not touch.
    - **Burgers**: the cap is never reached at $10^{12}$, so the 2.9 times is not the cap. The two forms differ by round-off alone and the runs part.
    - **No cost**: 0 or 1 batch refused in every run, as before.
    - **In the package**: `optimizer: filter` carries $S$ and its `cap` is $10^{20}$. Heat with the data built in ends at 9.8e-13 in place of 5.9e-10 after 3,000 steps.
    - **Rows screened from more** (`filter64g25xg2p8@hard`, cap $10^{12}$): no better than `xg4@hard`. Heat 9.0e-11 against 7.1e-11, Burgers 6.9e-06 against 4.1e-06, KdV 4.7e-06 against 1.3e-06, the sharp Burgers 6.2e-02 against 2.9e-03. Dropped.
    - **Not shown**: one seed; the timed comparison.

73. **A bar from the weights does not carry over; the error equation in random features does** (in the package, 3 × 32, Levenberg–Marquardt, seed 0). Finding 70 said to build the Laplace bar. On the package's networks it fails its own test:

    | Network | Laplace bar, size | Within 2 |
    |---|---|---|
    | Eight networks on seven catalog problems, 200 steps of Levenberg–Marquardt | too narrow on seven, by up to 2.8 times; 1.4 times too wide on one | 0.50 to 0.98 |
    | Heat under Adam, 500 to 10,000 steps (error 2 to 4 %) | 12 to 13 times too narrow | 0.00 to 0.15 |

    - **Dropped**: a bar that is narrow by 12 times on the network most users train is worse than none. The bar measures how the rows' noise moves the weights, not the error the network cannot represent.

    What replaces it is M2 without the grid:

    $$
    u = u_\theta + \sum_k c_k \phi_k, \qquad c = \arg\min_c \lVert r + J c \rVert^2, \qquad e = -\sum_k c_k \phi_k, \qquad \text{left} = \frac{\lVert r' + J' c \rVert}{\lVert r' \rVert}
    $$

    - **$\phi_k$**: 800 random features $\tanh(w_k \cdot s + b_k)$. **$r$, $J$**: the rows of the loss at the network and their derivative with respect to $c$: the error equation of finding 64, with its conditions.
    - **left**: the share of the rows the correction leaves on fresh points. It tracks the share of the error missed (0.003 with a miss of 0.00, 0.1 with 0.08, 0.3 with 0.3 to 0.4 on heat in two dimensions).

    | On the 29 catalog problems with an exact solution | Count | Against the true error |
    |---|---|---|
    | Trusted (left under 0.1) | 18 | within 1.4 % at every point, all 18 |
    | Not trusted | 11 | the relative error off by 0.4 % to 79 times |

    - **Trusted**: heat, wave, beam, Klein–Gordon, Schrödinger, Helmholtz and Poisson in two dimensions, heat and wave in two dimensions and time, two-field systems, and an Adam network in float32 at 4 %.
    - **Not trusted**: thin fronts and pulses (Burgers wave, KdV, sine-Gordon, porous medium), three to five space dimensions on 800 features, the Stokes pressure, a network still at its start. No trusted fit was wrong.
    - **Tried and dropped**: 800 more features placed where the residual is large leave 0.3 to 0.5 of the rows on the Burgers front and on KdV, against 0.6 to 0.8 without.
    - **In the package**: `pinnrl.analysis.error_fit`. Related work: multi-stage networks (Wang and Lai, 2024), multi-level networks (Aldirany et al., 2024), the random feature method (Chen et al., 2022); here one linear solve, as a measurement with its own check.

## Verdict against the plan

| Move | Gate | Result |
|---|---|---|
| Stage 0, Levenberg–Marquardt | $10^{-6}$ on heat on one core | Passed |
| M1, residual flow | Beats stage 0 on two of three | Dropped: no gain on any |
| M4, block Kaczmarz | Beats stage 0 on two of three | Dropped as the main optimizer. Kept as a candidate opening move for the agent (M9) |
| M5, variable projection | Beats stage 0 on two of three; a gain on the linear problem | Kept, with a warm start: a large gain on heat, level on the other two |
| M3, filtering | Beats stage 0 on two of three; works without a full-rank covariance | **Kept, and the lead candidate**: ahead on all three at 180 s. Without the full $P$: a block per layer holds on heat and KdV and loses a factor of 20 on Burgers, and is too slow at 12,737 weights; a block per neuron fails; 64 directions keep up with Levenberg–Marquardt at 12,737 weights but lose the full filter's late lead. A memory that grows with the stream (1 batch in 25, at least 20) removes the slow start and is best or level at the end on all three. Against self-scaled Broyden with little or no Adam: ahead until 68 s on heat and 37 s on KdV, and over the whole run on Burgers on the same loss (14 times at the end). Followed by self-scaled Broyden it is the best method on heat; that handoff fails on KdV and Burgers. On Allen–Cahn ahead at every reading, 2.3 times at the end, and never on a wrong solution; at $\nu = 0.003/\pi$ it breaks down from covariance windup (finding 51). A step limit on the change in $u$ stops the sudden breakdown but not a slow drift on one seed of three; at full speed it is level with the plain filter on heat, Burgers and KdV, costs 4 times on Allen–Cahn, and stops near 0.2 on the front (findings 53, 56). Against baselines that draw their points from the residual it loses the Burgers lead, and wins it back from 30 s only by drawing its rows from the residual too (findings 57, 58). Choosing its own rows, by residual and uncertainty from 4 times as many, does better with nothing else added: 1.4 to 6 times below the best baseline on Burgers from 30 s, and no breakdown on the front (finding 59). With the data built into the network as well it fits the front by steps (finding 61; one seed, timed runs queued) |
| M6, continuation | A cold run is not as good | Dropped at this viscosity |
| M8, multipliers | Beats stage 0 on two of three | Dropped |
| M2, a coarse classical solve | The coarse grid stays far below the accuracy wanted | Kept as a measurement of the error, not as an optimizer move: on 128 cells it gives the error to 0.5–3 % on heat and 2–7 % on KdV; fused into the filter's rows it gains early and loses late (findings 64–66). In the package as `pinnrl.analysis.error_map`; without a grid, in random features, as `pinnrl.analysis.error_fit` (finding 73) |
| M10, the filter chooses its rows | Beats rows drawn from the residual on two of five | Kept: the default stream (findings 59–60) |
| M11, a chain of local networks | At equal weights not more than 3 times worse on three of five | Dropped: 4 to 11 times worse on the first three (finding 67) |

Roadmap bet R1 asks for 100 times below Adam then L-BFGS. At 60 s Levenberg–Marquardt meets it on heat and KdV and not on Burgers. At 180 s the filter meets it on all three (finding 20), on this network and these three equations only.

That bar is too low. Self-scaled Broyden, published in 2024, meets it on heat and KdV by itself (findings 33–34). The bar R1 should be held to is the best of the published methods at every moment of the run:

$$
\varepsilon_{\text{new}}(T) \le \min_{b \in \text{baselines}} \varepsilon_b(T) \quad \text{for every } T
$$

The strongest baseline is self-scaled Broyden with little or no Adam first (finding 38), not the paper's 30 % of Adam, and on Burgers with its points drawn from the residual (finding 57). Combinations of published methods count as baselines: Levenberg–Marquardt with residual points is one. Against them, on the same loss:

| Equation | Best method here | Meets the bar |
|---|---|---|
| Heat | The filter for 30 s, then self-scaled Broyden | Yes: within 2 times of the best at every reading, 2 to 4 times below it at the end |
| Burgers | The filter choosing its rows | From 30 s: 1.4 to 6 times below the best baseline at every reading, 2.5 times over the last 30 s. At 10 s 2 times behind (finding 59). The plain filter is 1.5 to 7 times behind at every reading (finding 57) |
| KdV | The filter until 37 s | No: after 37 s self-scaled Broyden leads, by up to 200 times |
| Allen–Cahn | The filter alone | Yes: 2.3 to 250 times below at every reading from 20 s, and no wrong solution on any seed (finding 47). Also with the step limit and residual rows, and when it chooses its rows (findings 58, 59) |
| Burgers, $\nu = 0.003/\pi$ | Levenberg–Marquardt with residual points, itself a baseline | No new method, timed. Two published methods combined fit the front to 1.1e-03, 50 times below plain Levenberg–Marquardt (finding 54). The filter choosing its rows no longer breaks down and stops at 0.32. By steps, one seed, it reaches 8.3e-04 with the data built into the network, and Levenberg–Marquardt with residual points and the same network 7.2e-04 (finding 61) |

No single method meets it on all five. The filter's lead is clear on Allen–Cahn and in the first half-minute of heat and KdV. On Burgers it leads from 30 s once it chooses its rows, by 1.4 to 6 times. On KdV it is not yet an optimizer that finishes. Where the solution has a layer the points decide: on a front 3.3 times thinner than Burgers' usual one every method stops above 3e-02 on uniform points, and Levenberg–Marquardt on points drawn from the residual fits it to 1.1e-03. The same points make self-scaled Broyden 30 times better on Burgers and change little on heat and KdV (findings 55, 57). So a fair baseline places its points too, and a new optimizer has to win with the points placed.

The filter's own way to place them is to choose each batch by residual and uncertainty (finding 59). The residual gives the accuracy and the uncertainty stops the windup (finding 60).

The bar will move once more. The initial and boundary data built into the network are published too, and by steps they gain 9 to 40 times on heat under every optimizer and lose 15 to 190 times on KdV under the filter and self-scaled Broyden (finding 61). The loss on KdV was the problem, not the form: as posed it lacks the slope on the right side, and with that built in too KdV gains like heat (finding 63). The timed runs of each baseline with that network are queued; the table above is against the baselines without it.

## What it does not show

- **Three seeds** (two at 12,737 weights), two network sizes, three equations in one space dimension. The plan asks for ten seeds and the nine equations of I17.
- **Dense linear algebra.** The cost per step grows with the cube of the smaller of rows and weights. Larger networks need the matrix-free solve.
- **Double precision in PyTorch.** The engine runs in single precision; errors near $10^{-8}$ will not survive it unchanged.
- **Baselines at their defaults.** Adam's rate and the L-BFGS history were not tuned per equation, and neither was anything in the new methods.
- **The hybrid's 20 s** was set once and not scanned.
- **The warm-up length of 60** was chosen once, on a 30 s test, and not scanned.
- **The filter's constants** (forgetting 0.995, prior 1, cap $10^{12}$, the factor 2 in the check) were set once. The cap was chosen from one seed at three values, and was the late floor (finding 72): every timed result here is at $10^{12}$.
- **The full filter's cost grows with the square of the number of weights** per step and its memory likewise (40 MB here). The low-rank form scales and loses accuracy late; a Kronecker-factored form is untested.
- **The rank of 64** comes from one 30 s scan on one seed. **The forgetting of 0.95** comes from one 60 s scan on one seed; the growing memory's 20 and 25 were not scanned.
- **Low Power Mode**: the forgetting runs were made on battery at about half speed. They are compared only with controls from the same session.
- **Findings 60 to 62 are screens**: one seed, read by steps and not by seconds. A step of the filter that chooses its rows costs 1.75 times a plain one, and with the data built in the cost per step is not yet timed. They say what to time next, not which method leads.
- **The choice of rows was tried at 2 and 4 times the rows only**, with 48 kept.
- **Two runs were slowed by other load** (Burgers, per-layer filter, seed 1 at 4×64: 2,413 steps against 3,286; heat, low-rank filter, seed 1 at 4×64: 20,291 against 32,455). Both are kept.
- **PINNACLE is not run** (Lau et al., 2024): points chosen from the empirical tangent kernel, the published method nearest to the filter's choice of rows. Under self-scaled Broyden it would be one more baseline.
- **SOAP is not run.** Self-scaled Broyden and BFGS follow the paper's protocol except the line search's constants, which the paper does not give (PyTorch's strong Wolfe search is used), and the two additions in the setup. The restart after a failed line search fired 800 to 5,200 times per run for self-scaled Broyden on heat and KdV, at most once on Burgers, never for self-scaled BFGS. Whether the method does better or worse without it is not tested.
- **The Adam phase of 30 %** is the length used for every hybrid here, not a tuned one. A shorter phase would start the self-scaled methods sooner.
- **The filter does not minimize the same loss as the others.** Its batch is 48 equation rows and 8 initial and 8 boundary rows, unscaled, with weight 10 on the last two. Per point, that is a weight of $80/48 \approx 1.7$ on the initial and boundary terms, against 10 in the loss of every other method:

  $$
  \mathbb{E}\big[\lVert r_{\text{batch}} \rVert^2\big] = 48\,\big(\mathbb{E}\, r_{\text{pde}}^2 + 1.7\, \mathbb{E}\, r_{\text{ic}}^2 + 1.7\, \mathbb{E}\, r_{\text{bc}}^2\big), \qquad L = \mathbb{E}\, r_{\text{pde}}^2 + 10\, \mathbb{E}\, r_{\text{ic}}^2 + 10\, \mathbb{E}\, r_{\text{bc}}^2
  $$

  Tested in finding 43: with rows weighted to match the full loss, the filter's Burgers and heat results hold; on KdV it is 3 times worse. The tables before the self-scaled baselines use the light weighting.
- **The Burgers reference** is the package's Cole–Hopf solution on a 256 by 101 grid. It is exact there to machine precision (2e-16 against 4 times the quadrature nodes and a wider window; an earlier version of this note put its limit at 1e-4, which was wrong). The grid is 0.0078 apart in $x$, against a front about 0.013 wide, so the front adds one or two points per time row to the error.
- **The Allen–Cahn reference** has its own error of about 4e-07 (a solver grid 32 times finer than the output; against 64 times finer, 2.9e-07). The best errors read here are 8 times above it.
- **The fronts runs shared the machine with desktop use.** Runs more than 10 % slow by their step count were rerun; one kept is 15 % slow (finding 48). The heat, Burgers and KdV tables were made on an idle machine.
- **The traces in findings 51–53 count steps, not time.** Their runs shared the machine, so their seconds are not compared.
- **The sharp-Burgers grading grid** has 513 points in $x$, 0.0039 apart: about one front width ($4\nu$). The reference is exact there to 1e-09 (the same Cole–Hopf quotient with 4 times the quadrature nodes and a wider window), but the front adds one or two points per time row to the error.
