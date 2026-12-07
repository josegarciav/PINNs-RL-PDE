# Research plan: an optimizer made for physics-informed losses

**Aim.** The error a PINN reaches per second on one CPU core, far below what Adam and L-BFGS give. Not one more variant of Newton's method: a set of moves that use what a physics-informed loss is, and a rule for choosing among them.

**Measure.** $\varepsilon(T) = \lVert u_\theta - u \rVert_2 / \lVert u \rVert_2$ after wall-clock time $T$. Ten seeds, median and spread, same machine and precision for every method.

## What a physics-informed loss gives an optimizer

$$
L(\theta) = \tfrac12 \lVert r(\theta) \rVert^2, \qquad r(\theta) = \big(\mathcal{N}[u_\theta](x_i),\; u_\theta(x_j) - g_j\big), \qquad J = \frac{\partial r}{\partial \theta}
$$

A generic optimizer sees a scalar and its gradient. Five facts are thrown away:

1. **It is a sum of squares**, and every row belongs to one point in space and time.
2. **The rows are infinite.** A fresh row costs one residual evaluation, anywhere, at any moment.
3. **$r$ comes from a differential operator $\mathcal{N}$** that classical numerics already knows how to invert, coarsely and cheaply.
4. **The unknown is a function** $u_\theta$, linear in the last layer. The weights are a coordinate system, not the object.
5. **Time is a coordinate.** Information flows forward in it; the problem at small $t$ does not depend on the one at large $t$.

Each idea below uses at least one of these. Some exist in the literature in other settings (marked); the plan is to test them on equal terms, keep what survives, and combine the survivors.

## The moves

### M1. Residual flow, integrated like an ODE (facts 1, 4)

Prescribe how the residual should die, then find the weights that make it so:

$$
\dot r = -r \;\;\Longrightarrow\;\; J\,\dot\theta = -r \;\;\Longrightarrow\;\; \dot\theta = -J^{+} r
$$

- **$J^{+}$**: the pseudo-inverse of $J$. Levenberg–Marquardt is one damped Euler step of this flow.
- **The idea**: integrate the flow with the tools of stiff ODEs instead of a trust region: an embedded pair for step control, an exponential or Rosenbrock step, a step size chosen from an error estimate.
- **Test**: against Nielsen's damping rule, same linear algebra. **Kill** if no gain in $\varepsilon(T)$ on two of three problems.

### M2. The classical solver as the preconditioner (fact 3)

Let a coarse finite-difference solve say where the solution should move, and let the network only represent it:

$$
e_k = \mathcal{A}_h^{-1}\, r_k, \qquad \theta_{k+1} = \arg\min_\theta \lVert u_\theta - (u_{\theta_k} - e_k) \rVert^2
$$

- **$\mathcal{A}_h$**: the equation linearized about $u_{\theta_k}$ on a coarse grid. Its inverse costs milliseconds.
- **Why**: gradient methods on PINNs are slow in proportion to the conditioning of the operator (up to the fourth power of the highest frequency for a second-order equation). $\mathcal{A}_h^{-1}$ removes exactly that factor. The fit that remains is a regression, which is easy.
- **Known**: operator preconditioning as an analysis; defect correction in numerical analysis. **Not found**: a classical coarse solve inside a PINN optimizer loop.
- **Test**: heat and Burgers. **Kill** if the coarse grid needed approaches the accuracy wanted, since then the solver alone is the answer.

### M3. Optimization as filtering (facts 1, 2, 5)

Never visit a point twice. Stream fresh rows, in time order, through a recursive estimator that carries the uncertainty of the weights:

$$
K_k = P_k J_k^\top (J_k P_k J_k^\top + R)^{-1}, \qquad \theta_{k+1} = \theta_k - K_k r_k, \qquad P_{k+1} = (I - K_k J_k) P_k + Q
$$

- **$P$**: the covariance of the weights, kept in low rank. **$K$**: the gain. **$Q$**: a forgetting term.
- **Why**: this is Gauss–Newton with memory, so a batch of 64 rows moves the weights as a batch of thousands would. It gives the step and a posterior on the weights in one object, which is the Laplace approximation the package computes afterwards today.
- **Known**: extended Kalman filter training of networks (1990s), recursive least squares. **Not found**: on PINN residual streams with causal ordering and a low-rank covariance.
- **Test**: rows per second and $\varepsilon(T)$ against M1 at equal time. **Kill** if the covariance needs full rank to work.

### M4. Sample and solve: the sampler is the optimizer (facts 1, 2)

Pick a small block of rows and satisfy it exactly:

$$
\theta_{k+1} = \theta_k - J_B^\top (J_B J_B^\top + \lambda I)^{-1} r_B, \qquad B \sim p(\text{rows})
$$

- **$B$**: a block of tens of rows. The solve is a tiny dense system.
- **Why**: randomized block Kaczmarz converges at a rate set by the block choice. Choosing $B$ by residual, by leverage or by a learned policy makes the sampling decision the optimization decision, which is where a reinforcement-learning policy has something real to control.
- **Known**: sketch-and-project, Kaczmarz. **Not found**: as the main PINN optimizer with adaptive blocks.
- **Test**: block size 16 to 256 against M1. **Kill** if it never beats a full Gauss–Newton step per second.

### M5. Solve what is linear, optimize the rest (fact 4)

$$
u_\theta = \sum_j c_j\, \phi_j(x; \vartheta), \qquad c^\star(\vartheta) = \arg\min_c \lVert r(c, \vartheta) \rVert^2, \qquad \min_\vartheta \lVert r(c^\star(\vartheta), \vartheta) \rVert^2
$$

- **Variable projection**: the last layer is solved at every step and never trained.
- **Beyond it**: grow the basis. Add the neuron that best correlates with the current residual (a matching-pursuit step), so the architecture is an output of the optimizer.
- **Known**: variable projection; greedy and Galerkin neural networks. **Not found**: combined with M1 on trained hidden weights in a compiled engine.
- **Test**: heat first (linear), then Burgers. **Kill** if no gain on the linear problem.

### M6. Follow the solution, do not search for it (facts 3, 5)

Start from a problem that is easy and move the physics, predicting each step from the last:

$$
\frac{d\theta}{d\mu} = -\big(J^\top J\big)^{-1} J^\top \frac{\partial r}{\partial \mu}, \qquad \mu:\; \text{easy} \to \text{target}
$$

- **$\mu$**: a physical parameter (viscosity, interface width, the end time). The formula is the implicit-function tangent the package already computes for sensitivities.
- **Why**: Burgers at small viscosity and Allen–Cahn fail from a cold start and are easy from a neighbour. Predictor and corrector along $\mu$ never leaves the basin.
- **Known**: numerical continuation; curriculum training of PINNs. **Not found**: with an exact tangent predictor and step control.
- **Test**: Burgers from $\nu = 0.1$ to $0.01/\pi$; Allen–Cahn. **Kill** if a cold Gauss–Newton run is as good.

### M7. Let the equation's own time do the training (facts 4, 5)

For an evolution equation $u_t = F[u]$, do not minimize over the space–time box at all. Evolve the weights:

$$
M(\theta)\,\dot\theta = f(\theta), \qquad M = J_u^\top J_u, \quad f = J_u^\top F[u_\theta], \quad J_u = \frac{\partial u_\theta}{\partial \theta}
$$

- **Why**: the training loop becomes an ODE in the weights, integrated once with step control. Causality holds by construction.
- **Known**: neural Galerkin schemes and evolutional networks. **Not found**: on a compiled CPU engine against the same equation's space–time PINN at equal time.
- **Test**: heat, Burgers, KdV. **Kill** if the weight ODE is too stiff to integrate faster than M1 trains.

### M8. Constraints as multipliers, not weights (fact 1)

$$
\min_\theta \max_\lambda \;\tfrac12 \lVert r_{\text{pde}} \rVert^2 + \lambda^\top c(\theta) + \tfrac{\rho}{2} \lVert c(\theta) \rVert^2, \qquad c = \text{initial and boundary rows}
$$

- **Why**: the loss weights 10 and 10 are guesses. Multipliers find the balance themselves and remove a tuning knob.
- **Known**: augmented-Lagrangian PINNs. **Test**: inside M1's linear algebra, where the saddle-point system is a small change. **Kill** if hard constraints (roadmap R3) make it unnecessary.

### M9. An agent that chooses the move (all five)

The moves above cost different amounts and help at different moments. Choosing is a sequential decision:

$$
a_k \in \{\text{M1 step},\ \text{M3 stream},\ \text{M4 block},\ \text{M5 solve},\ \text{grow},\ \text{M6 advance},\ \text{restart}\}, \qquad \text{reward} = \frac{\log \varepsilon_k - \log \varepsilon_{k+1}}{\text{seconds spent}}
$$

- **State**: the residual's size and its spectrum by frequency, the gain ratio of the last step, the cost of each move so far.
- **First version**: a bandit over the moves. **Then**: a policy trained across equations and tested on equations it has not seen.
- **Baseline**: the best single move, and a fixed schedule.

## Order of work and gates

| Stage | Work | Gate to pass |
|---|---|---|
| 0 | Levenberg–Marquardt with dense $J$ in PyTorch (`run.py`), against Adam, L-BFGS and their sequence | It reaches the published Gauss–Newton errors (about $10^{-6}$ on heat) on one core |
| 1 | M1, M4, M5 as variants of stage 0 in the same script | Each beats stage 0 on two of three problems, or is dropped |
| 2 | M6 first, then M5b (the last-layer solve on the equation linearized about the current solution), M3, M8 | The same |
| 3 | M2, M7 (each needs a second code path) | The same, and against the classical solver where one exists |
| 4 | The survivors in the compiled engine: $Jv$ and $J^\top w$ as generated passes, single precision | The prototype's $\varepsilon(T)$ at a fraction of the time |
| 5 | M9, then the nine equations of I17 and the public suites | Roadmap bets R4 and R5 |

Rules: every arm is charged its full wall-clock time; nothing is tuned per problem that a user would not tune; a dropped idea is written up with its numbers.

## Results

Stages 0 to 2 are measured in [README.md](README.md) (heat, Burgers, KdV; 60 s and 180 s; 3 seeds).

| Move | Outcome |
|---|---|
| Stage 0 | Passed: $6 \times 10^{-7}$ on heat, 120 and 220 times below Adam then L-BFGS on heat and KdV, 3 times on Burgers |
| M1 | Dropped. The flow with a fixed cut-off does not move ($J$ has numerical rank 93 of 2,241); with the damping set from the linearization error it equals Levenberg–Marquardt |
| M4 | Dropped as the main optimizer: the fastest method in the first seconds on KdV, then it stalls. Kept as an opening move for M9 |
| M5 | Kept: $5 \times 10^{-9}$ on heat, 127 times below stage 0. Level with it on Burgers and KdV, and only after a warm start |
| M5b | No arm needed: it is the Gauss–Newton sweep on the last layer that M5 already runs |
| M3 | **Kept, the lead candidate.** At 180 s: $2 \times 10^{-5}$ on Burgers (65 times below stage 0), $1.5 \times 10^{-9}$ on heat (73 times), $10^{-7}$ on KdV (10 times). Slower than stage 0 for the first minute. Needs a cap on the covariance and a check on each update, or it diverges |
| M3, hybrid | Kept: 20 s of stage 0 first gives stage 0's error at 30 s and the filter's at 180 s. The restart of $P$ costs about 40 s of flat error |
| M3, covariance per layer | Kept with a caveat: level on heat, 24 times better on KdV, 20 times worse on Burgers than the full covariance |
| M3, covariance per neuron | Dropped: behind stage 0 on heat and KdV, diverges on Burgers |
| M3, forgetting 0.95 | Kept: ahead of stage 0 from the first reading on heat and KdV (280 and 55 times at 30 s), and 7 and 5 times below forgetting 0.995 at the end. On Burgers the long memory ends 3 times lower |
| M3, growing memory | **Kept, the new default for M3**: forget $1 - 1/\max(20, k/25)$. As fast as 0.95 early; at 180 s 150, 17 and 12 times below stage 0 on heat, Burgers, KdV |
| M3 against self-scaled Broyden | Mixed. Against its best form (little or no Adam first): ahead until 68 s on heat and 37 s on KdV; on Burgers ahead at every reading, 14 times at the end, on the same loss, but only while Broyden draws uniform points (see below) |
| M3 on fronts | Allen–Cahn: ahead of every baseline at every reading (250 times at 20 s, 2.3 times at 180 s), never on a wrong solution. Burgers at $\nu = 0.003/\pi$: the filter breaks down from covariance windup; with a step limit on the change in $u$ it stops near 0.2, and one seed of three drifts. Levenberg–Marquardt on points drawn from the residual, itself a baseline, fits the front to 1.1e-03 |
| M3 against residual-point baselines | Self-scaled Broyden with points drawn from the residual is 30 times better on Burgers and takes the filter's lead there. The filter with the step limit and residual rows leads Burgers from 30 s by 1.5 to 3 times and is level after 120 s |
| M3 choosing its rows | **Kept, the new default stream for M3.** From 4 times as many equation rows, the 48 that a pivoted Cholesky of $J P J^\top + I$ picks by residual and uncertainty. Burgers: 8.9e-06, 1.4 to 6 times below the best baseline at every reading from 30 s. Allen–Cahn: ahead of every baseline, 1.6 times behind the plain filter. No breakdown on the sharp front (stops at 0.32). KdV 3 times worse than the plain filter. A step costs 1.75 times |
| M3 with the data built in | Open, by steps on one seed: with rows chosen and $u = g + \tau (1 - s^2) N$ the filter fits the sharp front (8.3e-04) and gains 9 times on heat and 2 on Burgers; KdV is 15 times worse. Timed runs queued, against the baselines with the same network |
| M3, then self-scaled Broyden | Kept for heat: best at every reading, 2 to 4 times below self-scaled Broyden at the end. Fails on KdV (slow) and Burgers (the error rises) |
| M3, low rank (64 directions) | Kept for size: level with stage 0 at 12,737 weights and 600 s, 17 times ahead on heat at 60 s; stops at stage 0's level where the full filter goes 10 to 70 times lower |
| M6 | Dropped at this viscosity: no better than a cold start with 4, 8 or 16 stages |
| M8 | Dropped: worse than the same penalty without multipliers. Loss weights of 1 beat the weights of 10 used so far |

What the results change:

1. **The filter is the method to build on.** It is the only move ahead of Levenberg–Marquardt on all three equations, and the only one that moves Burgers.
2. **Its two weaknesses set the next work.**
   - **The slow first minute.** Open with Levenberg–Marquardt or blocks (M4), then hand the weights to the filter. The switch is a decision for M9.
   - **The full covariance.** $P$ costs the square of the number of weights. Test a low-rank plus diagonal form, a Kronecker-factored form per layer, and a square-root update, at 2,241 weights first and then at the 12,000 of I17's network.
3. **Combine the two survivors.** M5 solves the last layer exactly; M3 filters the rest. On heat they reach the same error by different routes.
4. **Order the stream in time** (fact 5). The filter here draws points uniformly; the plan's causal ordering is untested.
5. **A harder equation.** Continuation was not needed at $\nu = 0.01/\pi$. Allen–Cahn and Burgers at a smaller viscosity are where it, and the filter, should be tried next. (Done for the filter: README findings 45–50.)
6. **Baselines to add**: SOAP. Self-scaled Broyden and BFGS are run (below).
7. **Basis growth** (the second half of M5) is still untested.

Stage 2b, measured so far (item 2):

- **The slow first minute is solved by a hybrid**, at the price of a flat stretch after the switch. Starting $P$ at $(J^\top J + I)^{-1}$ on a full sample at the switch was tried and is no better, slightly worse: dropped.
- **The covariance can lose the coupling between layers on smooth solutions, not on a front.** Coupling within a neuron alone is not enough. At I17's 4×64 network (12,737 weights) the per-layer form is too slow (40 to 50 times behind stage 0). A low-rank information form with 64 directions keeps up with stage 0 but loses the full filter's late gains: the long memory lives in the weak directions it drops. Keeping the dropped information on a diagonal and 256 directions in place of 64 were tried (one seed) and do not bring it back.
- **The forgetting factor is the filter's pace.** 0.95 in place of 0.995 removes the slow first minute on heat and KdV; 0.999 is 10,000 times worse on heat. Burgers prefers 0.995 late. A memory that grows with the stream, 1 batch in 25 of those seen and at least 20, gets the fast start and the long-memory end on all three. At 12,737 weights (one seed) the full filter is too slow even so, and the low-rank filter with the growing memory wins the first minute and ends level with stage 0. The 2,241-weight network with the full filter is 5 to 230 times below the 12,737-weight network with stage 0. Next: a forgetting set from the innovation $r^\top (J P J^\top + I)^{-1} r$ (adaptive forgetting, as in recursive least squares) in place of the fixed 25; a form of $P$ that keeps the full filter's correlations at 10,000 weights is the open problem.

- **Against Adam then L-BFGS at 180 s** the filter is 35,000 (heat), 350 (Burgers) and 9,800 (KdV) times lower: the 100 times of bet R1 on all three, at this size.
- **Against self-scaled Broyden** (Urbán, Stefanou and Pons, 2024) after the same Adam phase, the result is mixed. The filter is ahead for the first 85 s on KdV and 129 s on heat, and over the whole run on Burgers (5.6e-05 against 8.2e-04). Over the last 30 s self-scaled Broyden is 5 times below it on heat (2.0e-10) and 80 times below on KdV (3.4e-10). Self-scaled BFGS is between the two. The bar for R1 is now the best published method at every moment of the run.
- **Measured since** (README findings 38–62):
  1. Self-scaled Broyden needs no Adam. From the first step, or after 10 s of Adam, it is the strongest baseline. Against it the filter leads until 68 s on heat and 37 s on KdV, and at every reading on Burgers.
  2. The filter for 30 s, then self-scaled Broyden, is the best method on heat. It fails on KdV and Burgers. Starting $H$ from the filter's $P$ does not help.
  3. The handoff fails because the filter trains a network of about twice the Jacobian rank, and leaves its last error a decade lower in the spectrum, where neither Broyden nor damped Gauss–Newton moves it. On Burgers the filter's weights reach a norm of 2,359, and Broyden then overfits its fixed points.
  4. The filter's light weighting of the initial and boundary terms (5/3 per point, against 10) is not the source of its Burgers lead: with the weighting matched it ends at 5.1e-05, 14 times below self-scaled Broyden.
  5. Allen–Cahn (README findings 45–49): the filter is the best method at every reading, 250 times below the best self-scaled Broyden at 20 s and 2.3 times at 180 s (3.3e-06 against 9.1e-06, the same loss), and the only one that never lands on a wrong solution. Broyden does on 0 to 2 seeds of 3, depending on its weighting and its Adam phase. The first reference (error 6e-06) had made the two look level.
  6. Burgers at $\nu = 0.003/\pi$ (finding 50): on uniform points every method fails (above 3e-02); the filter is the worst, near 1 from 40 s on. The front is 8 times narrower than the spacing of the points.
  7. The filter's breakdown there is covariance windup (findings 51–52, traced by steps). $P \leftarrow P/f$ inflates the weakly measured directions; steps of norm $10^4$ pass the check because each lowers its own batch's residual, and they barely change $u$. A refused step then resets $P$ to the prior, and with weights that large each step fits its 64 rows exactly and changes $u$ by 2. Damping the refused step does not help. Bounding the growth (directional forgetting, additive process noise) stops the breakdown and costs 100 to $10^4$ times on the smooth equations: the growth is the filter's speed. A step limit in function space, at most a quarter of $u$'s scale on a probe of 1,024 points, with $P$ never reset, stops the breakdown and is level with the plain filter by steps on heat, Burgers and KdV. Stable, the filter stops near 0.3 on the front, with or without residual rows.
  8. Levenberg–Marquardt with its 2,000 points redrawn from the residual every 5 steps reaches 1.1e-03 on that front (findings 54–55, full speed), 50 times below uniform points; self-scaled Broyden with the same points stays at 0.20. The placement of the points, not the optimizer, decides the front; the filter's batch of 48 equation rows cannot carry it. Timed, the step limit lets one seed of three drift to 1.1, and costs 4 times on Allen–Cahn (finding 56).
  9. **The bar moved** (findings 57–58). Self-scaled Broyden with points drawn from the residual is two published methods combined, so it is a baseline, and on Burgers it is 30 times better than with uniform points (2.3e-05). Against it the plain filter is behind on Burgers at every reading. With the step limit and rows drawn from the residual the filter leads Burgers from 30 s (1.5 to 3 times, level after 120 s) and keeps its Allen–Cahn lead; it is still behind on heat and KdV late and fails the sharp front.
  10. **The filter chooses its rows** (finding 59, timed). Each pick is the candidate with the largest $\tilde r_j^2 s_j / (s_j + 1)$: its residual after the rows already picked, times its share of variance that is uncertainty. No step limit, no residual pool, no importance weights. Burgers 8.9e-06 on all three seeds (the best baseline 2.3e-05); Allen–Cahn ahead of every baseline; the sharp front without breakdown, at 0.32; heat level with the plain filter; KdV 3 times worse. A step costs 1.75 times.
  11. **What the choice needs** (finding 60, by steps, one seed). The largest residuals alone give 4.5 of the 8.6 times on Burgers and do not stop the breakdown on the front (402 steps refused). Information alone stops it (4 refused) and is 24 times worse on Allen–Cahn. Both together, on 4 times the rows, do both. Twice the rows are too few unless screened by residual from 8 times.
  12. **The data built into the network** (finding 61, by steps, one seed): $u = g + \tau (1 - s^2) N$. With rows chosen as well, the filter fits the sharp front: 8.3e-04, where neither change alone goes below 0.1. Heat gains 9 to 38 times under every optimizer. KdV loses 140 to 190 times under the filter and self-scaled Broyden, cause unknown. The same network under Levenberg–Marquardt on residual points reaches 7.2e-04 on the front in 1,000 steps: it is a baseline, and the bar moves again.
  13. **Dropped** (finding 62): $\sin$ in place of $\tanh$ (worse under the filter and Levenberg–Marquardt, and the windup stays, so saturated units are not its cause); a mean over the last weights (no gain: the weights are still moving).
- **Next** (the bar now includes residual points, and soon the data built in):
  1. **Time it** (queued, needs mains power): the filter choosing its rows with the data built in, against Levenberg–Marquardt and self-scaled Broyden on residual points with the same network, 180 s, 3 seeds, all five equations.
  2. **Why the built-in data fail on KdV** (running): the initial line alone built in, $u = u_0 + \tau N$, under each optimizer. If it holds, the factor $1 - s^2$ on the sides is the cause.
  3. **A cheaper choice.** The Jacobian and $P J^\top$ of 4 times the rows cost 0.75 of a step. Candidates: screen by residual first (no Jacobian), score with a low-rank $P$, choose every few steps and reuse.
  4. **KdV and heat late.** Self-scaled Broyden is 3 to 200 times below the filter after the first minute. Whether a batch that grows late, or a fixed set held for a while, closes it.
  5. **Size.** Every result here is at 2,241 weights. A form of $P$ that keeps the correlations at 10,000 weights is still the open problem; the choice of rows needs only $J P J^\top$ on the candidates.
  6. Order the stream in time (fact 5); SOAP as a baseline; ten seeds and the nine equations of I17.

Still open in stage 2b: items 3, 4 and 7 of the first list, and SOAP. Stage 3 (M2, M7) and the engine work of stage 4 follow as planned.
