# D11: excitable media, up to the Hodgkin–Huxley cable equation

Fronts and pulses that travel: the equations of a nerve. Plan and kill rules: [PLAN.md](PLAN.md).

$$
\begin{aligned}
\text{Nagumo:}\quad & u_t = u_{xx} + u(1-u)(u-a) \\
\text{FitzHugh–Nagumo:}\quad & v_t = v_{xx} + v(v-a)(1-v) - w, \qquad w_t = \varepsilon\,(v - \gamma w) \\
\text{Hodgkin–Huxley:}\quad & C\,V_t = \tfrac{r}{2R}\,V_{xx} - \bar g_{Na} m^3 h\,(V - E_{Na}) - \bar g_K n^4 (V - E_K) - g_L (V - E_L) \\
& m_t = \alpha_m(V)(1-m) - \beta_m(V)\,m, \quad \text{and the same for } h \text{ and } n
\end{aligned}
$$

- **$V$**: the potential across the membrane of the axon, mV. **$m$, $h$, $n$**: gates, the open share of the sodium and potassium channels, each between 0 and 1.
- **Hodgkin–Huxley is both**: the four equations in time alone are the model of one patch of membrane; with $V_{xx}$ along the axon they are a partial differential equation, the cable equation. This is the second one.
- **Values**: the squid axon at 6.3 °C (Hodgkin and Huxley, 1952), 6 cm for 4.5 ms, started by a bump of 80 mV at one end. The pulse is 100 mV high and travels at 1.24 cm/ms.
- **Reference**: the method of lines, second-order differences on 1,201 to 6,001 points and an implicit integrator. Checked on a grid twice as fine: 2e-05 (Hodgkin–Huxley) and 5e-05 (FitzHugh–Nagumo). It takes 1 s.
- **Error**: per field, $\mathrm{rms}(u - u_\text{ref}) / \mathrm{rms}(u_\text{ref} - u_\text{rest})$ on 4,096 points.
- **Network**: 3 × 32 `tanh`, inputs scaled to $[-1, 1]$ (`normalize=True`), double precision. Seed 0 and one run each, but the marches of 150 steps: seeds 0, 1 and 2.

## Findings

1. **One network over the whole domain fails on all three, with every optimizer but one case** (`run.py`).

    | Error at the last reading | Steps | Nagumo $u$ | FitzHugh–Nagumo $v$ | Hodgkin–Huxley $V$ |
    |---|---|---|---|---|
    | Adam | 20,000 | 0.95 | 1.0 | 0.99 |
    | `lm` | 400 | 0.95 | 1.0 | 0.98 |
    | `lm`, last layer solved | 400 | 0.93 | 0.98 | 0.97 |
    | `filter` | 8,000 | 0.73 | 0.99 | 0.99 |
    | `lm`, conditions built in | 400 | **1.5e-04** | 0.86 | 0.97 |
    | the same, at the steps of finding 3 | 2,250 / 1,350 | | 0.63 | 0.97 |
    | `lm`, built in, last layer solved | 400 | 0.54 | 1.0 | 0.95 |
    | `filter`, built in | 8,000 | 0.39 | 1.2 | 1.0 |

    - **Fixed point**: a constant at a root of the reaction ($u = 0$, $a$ or 1; the nerve at rest) has residual zero everywhere. With the data in the loss the network goes there: Adam on Nagumo ends at $u \equiv a$ or $u \equiv 0$ by the run.
    - **Built in** (`conditions="built_in"`): $u = u_0(x) + \tau N$, so the start holds exactly and a constant is not a candidate. It is what solves Nagumo. The remaining trap is a front that stands still or a pulse that dies: wrong only on the thin set the front crosses.
    - **The filter**: of its 48 rows a batch about 3 fall on the front (6 % of the domain). Not examined further, nor why the solved last layer fails.

2. **Marching in windows solves the two pulses** (`march.py`).

    $$
    u_k(x, t) = u_{k-1}(x, t_k) + \frac{t - t_k}{t_{k+1} - t_k}\, N_k(x, t), \qquad t \in [t_k, t_{k+1}]
    $$

    - **$N_k$**: the network of window $k$, 3 × 32, trained by `lm` on the residual alone.
    - **$u_{k-1}(x, t_k)$**: the window before at its last time, handed over as a cubic spline on 4,001 points. Window 0 starts from the problem's initial condition.

    | Error over the whole domain | Windows × steps | $v$ or $V$ | $w$ or $m$ | $h$ | $n$ |
    |---|---|---|---|---|---|
    | FitzHugh–Nagumo, one network | 2,250 | 0.63 | 0.53 | | |
    | FitzHugh–Nagumo, marching | 15 × 40 | 0.83 | 0.86 | | |
    | FitzHugh–Nagumo, marching, median of 3 seeds | 15 × 150 | **1.4e-02** | 8.7e-03 | | |
    | Hodgkin–Huxley, one network | 1,350 | 0.97 | 0.97 | 0.92 | 0.94 |
    | Hodgkin–Huxley, marching | 9 × 40 | 5.0e-02 | 6.6e-02 | 1.6e-02 | 1.8e-02 |
    | Hodgkin–Huxley, marching, median of 3 seeds | 9 × 150 | **1.0e-03** | 1.0e-03 | 1.8e-03 | 1.5e-03 |

    - **Hodgkin–Huxley**: over the three seeds 9.2e-04 to 2.2e-03 on $V$ and 1.0e-03 to 3.0e-03 on the gates. On seed 0 no window is above 0.9 %, and in $V$ every window is between 4.5e-04 and 2.0e-03.
    - **FitzHugh–Nagumo**: 1.3e-02 to 1.4e-02 on $v$ over the three seeds. On seed 0 the error grows from 7e-04 in the first window to 3e-02 in the last. A reading, not measured: the place of the pulse drifts and nothing later corrects it.
    - **A window must be trained to the end**: at 40 steps the FitzHugh–Nagumo front runs slow, loses height and the pulse dies by $t = 40$. At 150 it lives.
    - **On Nagumo marching is not needed and is worse**: 10 × 30 steps give 3.8e-03 where one network gives 5e-05 to 3e-04 at 300 steps.
    - **Starting a window from the weights of the one before** (`warm`) is worse on Nagumo, 1.1e-02. Dropped.
    - **Cost**: 1,190 s for Hodgkin–Huxley with four runs at once, against 1 s for the reference. This is not a faster solver. It is a network that follows a stiff pulse, which the inverse problems and the uncertainty tools of the package need first.
    - **Known in parts**: windows in time (Wight and Zhao, 2020; Krishnapriyan et al., 2021; Penwarden et al., 2023), the start of a window built in (Roy and Castonguay, 2024). The parts are not new. A forward solution of the Hodgkin–Huxley cable equation by a network with its error measured was not found in a search on 2026-12-07, nor in the wider one of 2026-12-11 (theses and cardiology venues not searched).

3. **Kill rule of step 2**: passed, on three seeds. Marching is under a third of the best single network at equal steps on both pulses (45 times on FitzHugh–Nagumo, 950 times on Hodgkin–Huxley; the single network on seed 0).

4. **The error measured without the reference is not trusted on any of these runs** (`error_fit`, as it was before this experiment).

    - **Nagumo, solved**: measured 1.4e-05 against 1.5e-04, `left` 0.95, not trusted. Right not to be.
    - **Windows of the marches** (those of 30 and 40 steps): `left` 0.4 to 1.0 on every window.
    - **One wrong `trusted`**: `filter`, built in, on Hodgkin–Huxley: measured 0.48 where the error is about 1. The measurement is first order in the error; at an error of order 1 it says "large" and not how large.
    - **What it led to**: features that also take the network's output, and a second check, both now in the package (finding 5).

5. **A front out of place is measured once the features see the network's output** (in the package, `pinnrl.analysis.error_fit`).

    $$
    \phi_k = \tanh\big(w_k \cdot s + v_k \cdot u_\theta(s) + b_k\big), \qquad \text{moved} = \frac{\lVert e - e' \rVert}{\lVert e \rVert}
    $$

    - **Why**: the error of a front that is out of place by $\delta$ is $\delta\, u_x$: thin in $s = (x, t)$, smooth in $(s, u_\theta)$.
    - **$e'$**: the measured error with the ten times weakest directions of the least-squares solve dropped. **moved**: how much of $e$ hangs on them.
    - **A front displaced by 0.002** (width 0.03, linear advection, exact): features of the point alone miss 29 to 48 % of the error; with the output they miss under 0.1 %.

    | 29 catalog problems, 3 × 32, 50 steps of `lm` | Trusted | Worst miss among the trusted |
    |---|---|---|
    | Features of the point (before) | 18 | 1.4 % |
    | Then of the output too, where the first fit is not trusted | 21 | 6.5 % |

    - **Gained**: `burgers_travelling_wave` (miss 52 % → 2 %), `sine_gordon` (44 % → 0.1 %), `hjb_linear_quadratic` (16 % → 6 %).
    - **The KdV soliton needs the second check**: `left` falls to 0.075 while the measured error is 2.1 times the true one. The soliton can be moved at little cost in residual, so the rows hardly determine where it is. `moved` is 0.34 to 1.7 on four fits of it and at most 0.08 on the 21 trusted ones. With it KdV is not trusted.
    - **Two fits on separate rows agreeing** does not catch it: they agree to 5 % on the same wrong answer. Dropped.
    - **Nagumo**: miss 99 % → 9 %, `left` 0.17. Closer, still not trusted.
    - **The first window of FitzHugh–Nagumo** (150 steps, error 6.2e-04), **corrected on 2026-12-11.** This page said the field is missed by 49 %, with `left` 0.048 and `moved` 0.103, and called it a near false trust. That was wrong twice:
        1. The 49 % was the reference's own error. The reference was read by linear interpolation in time at steps of 0.5, which on this window is off by 51 % of the network's error. Against a reference solved on the window (converged to 0.06 % of that error) the fit is right in size to 2 % and misses 13 % of the field.
        2. The committed `error_fit` gives `left` 0.271 and `moved` 0.155 on this network. The two earlier values could not be reproduced.

        So this is a usable fit that the rule refuses, not a near false trust (`trust_build.py`, `trust_checks.py`).
    - **In sample.** The two tolerances of 0.1 were set on the 29 problems they are scored on. The first test on other models is experiment D13: right in size at true errors of 3 % or less on smooth models, and eight false trusts outside that.
    - **Published before** (literature check of 2026-12-11, in `research_notes/PINN novelty check 2026-12/`):
        - Measuring a network's error from its residual or from the error's own equation: Ainsworth and Dong (2021), Hillebrecht and Unger (2022), Wang and Lai (2024), Aldirany et al. (2024), Weng, Mao and Shen (2025), Krasowski et al. (2026).
        - Features of the network's output: as local functions of $u_\theta(x) - u_\theta(x_i)$ in two correctors (Dang, Wang and Jiang, 2024, arXiv 2408.17225; Weng, Mao and Shen, 2025, arXiv 2502.17203). The global form above in an estimator was not found.
        - `moved` is the quantity of the quasi-optimality rule for choosing a truncation (Bauer and Reiß, arXiv 0710.1045). Using it to accept or refuse a network's error estimate was not found.

6. **The conductances of the cable from the potential at three points: a network recovers them, and the classical estimator is better and cheaper** (`inverse.py`, `inverse_single.py`, `inverse_march.py`, `inverse_unknown_start.py`; table by `inverse_table.py`).

    $$
    \min_{\theta,\, a,\, b}\; w_r \lVert \text{residual}(a\,\bar g_{Na},\, b\,\bar g_K) \rVert^2 + w_d \sum_{s, j} \big(V_\theta(x_s, t_j) - y_{sj}\big)^2
    $$

    - **$a$, $b$**: the two conductances over their true values (120 and 36 mS/cm²). Every estimator starts at $(0.7, 1.3)$.
    - **$y_{sj}$**: the records. $V$ at $x$ = 1.5, 3.0 and 4.5 cm every 0.05 ms (273 values) with noise of 1 mV, from a solve on 2,401 points. Three noise seeds.
    - **What the records allow**: at 1 mV the bound is 0.42 % on $\bar g_{Na}$ and 0.72 % on $\bar g_K$ (one standard deviation, correlation 0.96). The classical estimator on 20 noise seeds: 0.39 % and 0.65 %.
    - **Kill rule**, set before the runs: a network route is kept if both conductances are within 5 % on three seeds.

    | Estimator | $\bar g_{Na}$ off by, % | $\bar g_K$ off by, % | Cost |
    |---|---|---|---|
    | Classical: method of lines and least squares | −0.30, −0.53, +0.32 | −0.56, −0.70, +0.53 | 23 to 26 solves of about 1 s |
    | One network, records in the loss, `lm@built_in` | −0.72, −1.38, +1.76 | −1.24, −1.80, +2.37 | 700 steps |
    | March of 9 windows, the pair carried from window to window (seed 0) | −5.3 | −4.0 | 1,350 steps |
    | March of 3 windows (seed 0) | −2.1 | −1.7 | 1,200 steps |
    | Records from 1 ms on, the start unknown. Classical, the start time a third unknown | −0.87, −0.79, +1.13 | −2.02, −1.53, +2.18 | 29 to 41 solves |
    | The same, one network without an initial condition (two seeds) | +28, +36 | −0.5, −0.5 | 800 steps |

    - **With records in the loss one network holds the pulse.** $V$ is right to 0.3 % over the whole domain, where the same network without records sits at rest (0.97, finding 1). Three traces are enough to keep it off the fixed point.
    - **The kill rule is passed** by the single network: within 2.4 % on three seeds.
    - **It is the worse estimator.** Its errors have the sign of the classical ones on every seed and are 2.2 to 5.5 times as large, 1.7 to 4.2 times the bound. It takes 700 steps of a dense least-squares solve against 25 solves of a second.
    - **Marching does not suit this.** The records of the first window are at rest, so nothing holds the pair there: it leaves window 0 at $(0.27, 0.73)$. Three long windows work, on one seed.
    - **Where the network was meant to gain, it loses.** With the start unknown the classical estimator takes the start time as a third unknown and stays within 2.2 %. The network without an initial condition fits the records (misfit 0.93 mV) with $\bar g_{Na}$ off by 28 to 36 %.
    - **Times were not measured**: the machine was shared. Costs are in steps and solves.

7. **The trust rule on 221 fits: a second measurement removes its false trusts, and no check separates good fits from bad** (`trust_build.py`, `trust_checks.py`, `trust.py`).

    $$
    \text{good fit:}\qquad \left|\frac{\text{measured}}{\text{true}} - 1\right| \le 0.1 \quad\text{and}\quad \frac{\lVert e - e_\text{true} \rVert}{\lVert e_\text{true} \rVert} \le 0.3
    $$

    - **The fits**: `error_fit` on 221 networks whose true error is known. The 29 catalog problems at 15 and 50 steps of `lm` (174), the heat equation by Adam (2), the Nagumo front at 100, 200 and 400 steps (9), and windows 0 and 1 of the two pulses at 40, 80 and 150 steps (36). Three seeds, but for Adam.
    - **A good fit**: the size within 10 % of the true error and the field $e$ within 30 %. Fixed before any check was looked at. 181 fits are good and 40 are bad.
    - **False trust**: a bad fit the rule trusts. **False refusal**: a good fit it refuses.
    - **`again`** (`round2` in the scripts): the network with its measured error taken off, measured once more with other features on other points, $\lVert e_2 \rVert / \lVert e \rVert$. In the package as `ErrorFit.again`.
    - **33 candidate checks**, each with its threshold set on seed 0 and scored on seeds 1 and 2.

    | Rule | Seed 0, 75 fits: false trusts, false refusals | Seeds 1 and 2, 146 fits: false trusts, false refusals |
    |---|---|---|
    | As packaged: `left` and `moved` under 0.1 | 3, 6 | 4, 20 |
    | `left` under 0.1 and `again` under 0.124 (set on seed 0) | 0, 4 | 0, 20 |
    | `left`, `moved` and `again` under 0.1 | 0, 6 | 0, 23 |

    1. **The packaged rule trusts 7 of the 40 bad fits.** Two KdV solitons at 15 steps (the field off by 36 %), two logistic runs that had failed (true error 1.0), and three fits early in training on the front and the FitzHugh–Nagumo pulse (errors of 4 to 13 %, the size off by 11 to 22 %).
    2. **`again` removes all seven at the cost of three more refusals**: 29 of the 181 good fits refused, where 26 were. On the 152 fits the last rule trusts, the size is within 7 % and the field within 11 %.
    3. **It is the only one of the 33 that does.** With `left` under 0.1, six other checks leave no false trust on seeds 1 and 2, and each refuses 50 to 117 of the 121 good fits there.
    4. **No check separates the two kinds.** For every check, on one sample or on both, some good fit scores above some bad one. `again` is 0.75 on a good fit (a KdV soliton at 15 steps) and 0.13 on a bad one. A threshold trades false trusts for refusals and leaves no margin.
    5. **On the pulses the rule refuses the best fits.** Of the 37 good fits on the front and the two pulses it refuses 12, every one at a true error under 1e-3, with `left` or `moved` between 0.10 and 0.66. Why the two rise as the error falls was not examined.
    6. **Step 3 of the plan fails its kill rule.** The rule asked for `trusted` on three quarters of the windows. At 150 steps, the setting the march uses, the fit is trusted on 4 of the 12 measured (windows 0 and 1, both pulses, three seeds), though its size is within 4 % of the true error on 11 of them. With the flag of 2026-12-11 (item 7) it is 6 of 12, still under the 9 asked. A window's length is not set from its measured error.
    7. **In sample here, then tested elsewhere.** `again` was chosen among 33 on these fits, and its threshold on seed 0 of them. The tests on other models are in experiment D13, each with its rule written first. `again` and `moved` under 0.1 left two false trusts, both on a ReLU network. With a check of the model's derivatives added (`jumps`) the rule passed on 205 measurements of models not seen before, and it became `ErrorFit.trusted` on 2026-12-11. On the 221 fits here that rule trusts 157, none wrongly, and refuses 24 good fits (`jumps` was not measured on them; they are `tanh` networks).

## What is new, and how sure

| Candidate | Evidence | In print? (check of 2026-12-11) | Missing |
|---|---|---|---|
| The Hodgkin–Huxley cable equation by a network, 0.1 to 0.3 % against a reference | Finding 2, three seeds | Not found. The marching method itself is published | Other stimuli (a train of pulses, two pulses meeting); theses and cardiology venues |
| Error features that take the network's output | Finding 5, 29 problems | Yes as local features in two correctors; the global form in an estimator not found | A test on problems the tolerances were not set on |
| `moved`: a check for errors the residual hardly determines | Finding 5, KdV on four fits | The quantity is classical; its use as an acceptance test not found | Experiment D13: it can be off without notice in single precision, and no check sees an error too large for first order |

- **No new method here.** The estimator is a published kind. What was not found in print is a flag that says when not to believe it, tested on tens of problems with its false trusts counted.
- **That flag was changed on 2026-12-11** to the rule that passed its test in experiment D13: `again`, `moved` and `jumps` under 0.1. The rule before it had 7 false trusts in the 221 fits of finding 7; this one has none there. It still refuses a third of the good fits on the pulses.

## Files

| File | What it does |
|---|---|
| `problems.py` | The three problems as `CustomPDE` text, and their references |
| `run.py` | One network: `PROBLEM METHOD STEPS [EVERY] [SEED]` |
| `march.py` | Windows: `PROBLEM WINDOWS STEPS [warm] [nofit] [SEED]` |
| `table.py` | The tables above from `results/*.json` |
| `inverse.py`, `inverse_single.py`, `inverse_march.py`, `inverse_unknown_start.py` | Finding 6: the records and the classical estimator; one network; the march; the unknown start |
| `inverse_table.py` | The table of finding 6 from `results/inverse/*.json` |
| `trust_build.py`, `trust_checks.py`, `trust.py` | Finding 7: the networks, every candidate check on each, the score of each rule (`trust.py rules`, `trust.py table`) |
