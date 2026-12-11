# D11: plan

## Question

D10's five equations are easy: one network of 3 × 32 reaches 1e-6 or below on each. Does the package solve equations whose solution is a travelling front or pulse, up to the Hodgkin–Huxley cable equation, and how is the answer checked?

## The ladder

$$
\begin{aligned}
\text{Nagumo:}\quad & u_t = u_{xx} + u(1-u)(u-a) \\
\text{FitzHugh–Nagumo:}\quad & v_t = v_{xx} + v(v-a)(1-v) - w, \qquad w_t = \varepsilon\,(v - \gamma w) \\
\text{Hodgkin–Huxley:}\quad & C\,V_t = \tfrac{r}{2R}\,V_{xx} - \bar g_{Na} m^3 h\,(V - E_{Na}) - \bar g_K n^4 (V - E_K) - g_L (V - E_L) \\
& m_t = \alpha_m(V)(1-m) - \beta_m(V)\,m, \quad \text{and the same for } h \text{ and } n
\end{aligned}
$$

- **Front**: a moving step between two rest states. Nagumo has one, with an exact form.
- **Pulse**: a front followed by a return to rest. FitzHugh–Nagumo's $w$ and Hodgkin–Huxley's gates $h$, $n$ bring the return.
- **Gate**: a number between 0 and 1, the open share of one kind of ion channel. Each has its own equation in time at every $x$, with rates $\alpha$, $\beta$ that depend on $V$.
- **Reference**: each problem's solution by the method of lines (differences in space on a fine grid, an implicit integrator in time). The error of every run is against it; Nagumo also has the exact front.
- **Error**: per field, $\mathrm{rms}(u - u_\text{ref}) / \mathrm{rms}(u_\text{ref} - u_\text{rest})$ on 4,096 points. Against the departure from rest, so $V$ near −65 mV does not hide an error of millivolts.

## Why these are hard

- **Fixed points**: a constant at a root of the reaction ($u = 0$, $a$, 1; the rest state of a nerve) has residual zero everywhere. Only the data at the edges say it is wrong.
- **A thin set carries the equation**: away from the front the residual of any front-shaped guess is zero. A front that stands still, or a pulse that dies, is wrong only on a small part of the domain.
- **Stiffness**: the sodium gate $m$ moves in 0.1 to 0.5 ms; the pulse takes 4.5 ms to cross.

## Steps

1. **Baselines** (`run.py`): Adam, `lm`, `lm` with the last layer solved, `filter`, each with the data in the loss and built in; 3 × 32, by steps, seed 0.
2. **Marching in windows** (`march.py`): split the time into windows, one network per window, each window's start built in from the one before. Known in parts (see below); what is added here is in step 3.
3. **A window's length set by its measured error**: `error_fit` measures a window's error without the reference. A window whose measured error is above a tolerance is halved and trained again, as a time integrator halves a step.
4. **The filter in the order of time**: its rows from a band of time that moves forward, so the covariance carries what earlier times said.

## Kill rules

- Step 2 stays only if on FitzHugh–Nagumo and Hodgkin–Huxley its error is under a third of the best single network at equal steps of Levenberg–Marquardt in total.
- Step 3 stays only if (a) `error_fit` is trusted on at least three quarters of the windows, and (b) on those its error is within a factor 2 of the true one.
- Step 4 stays only if its error is under a third of the filter's with rows from the whole domain, at equal steps.
- Every claim on one seed is marked as such; a step that stays is repeated on three.

## Measured (2026-12-07)

1. Step 1: every single network fails on the two pulses; `lm` with the conditions built in solves Nagumo (README finding 1).
2. Step 2: passed its kill rule on three seeds. Hodgkin–Huxley 9.2e-04 to 2.2e-03 on $V$ and FitzHugh–Nagumo 1.3e-02 to 1.4e-02 on $v$ at 150 steps a window (finding 2).
3. Step 3: not run. `error_fit` is not trusted on any window (finding 4); features of the network's output and the check `moved` came of it and are in the package (finding 5). Measured on 2026-12-11 (finding 7): trusted on 4 of 12 windows at 150 steps, so the kill rule fails.
4. Step 4: not run.

## Next

1. Other stimuli on the cable: a train of pulses, two pulses meeting.
2. Step 3 is dropped by its kill rule (README, finding 7). At 150 steps `error_fit` is trusted on 4 of 12 windows, where three quarters were asked, though its size is within 4 % on 11. The trust study scored 33 checks on 221 fits: a second measurement (`again`) removes the 7 false trusts and no check separates good fits from bad. Step 3 comes back only with a flag that passes a test written beforehand and trusts errors under 1e-3.
3. Steps to the end of a window by its loss in place of a fixed 150.
4. Done: `march` is in the package, one call that returns the windows as one function (`pinnrl.training.march`, `CustomPDE.march`). `march.py` here stays as the prototype the results were made with.
5. Done (README, finding 6): the conductances from the potential at three points. One network with the records recovers them within 2.4 %; the classical estimator within 0.7 % at a fraction of the cost; with the start unknown the network fails.
6. Step 4, the filter in the order of time.

## Related work to check against

- Fixed points and PINNs: Rohrhofer et al., 2022. Propagation failure: Daw et al., 2023. Causal weights: Wang, Sankaran and Perdikaris, 2022.
- Windows: Wight and Zhao, 2020; Krishnapriyan et al., 2021; Mattey and Ghosh, 2022; Penwarden et al., 2023. Windows with the start built in: Roy and Castonguay, 2024.
- Hodgkin–Huxley with networks: mostly the point model (four equations in time alone) and its parameters from data. A forward solution of the cable equation with a measured error was not found (search of 2026-12-07).
