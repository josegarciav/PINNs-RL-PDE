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
    - **Known in parts**: windows in time (Wight and Zhao, 2020; Krishnapriyan et al., 2021; Penwarden et al., 2023), the start of a window built in (Roy and Castonguay, 2024). The parts are not new. A forward solution of the Hodgkin–Huxley cable equation by a network with its error measured was not found in a search on 2026-12-07.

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
    - **The first window of FitzHugh–Nagumo** (150 steps, error 6.3e-04): the size is right to 5 % and the field is missed by 49 %, with `left` 0.048 and `moved` 0.103. Not trusted, by a hair: on `left` alone it would be a second false one. The pulse's place is weakly determined, as the soliton's is, and the margin of `moved` is thin here.

## What is new, and how sure

| Candidate | Evidence | Missing |
|---|---|---|
| The Hodgkin–Huxley cable equation by a network, 0.1 to 0.3 % against a reference | Finding 2, three seeds | A wider literature search; other stimuli (a train of pulses, two pulses meeting) |
| Error features that take the network's output | Finding 5, 29 problems | The same on the windows of the marches |
| `moved`: a check for errors the residual hardly determines | Finding 5, KdV on four fits | A reason for the factor ten; a wider margin on the pulses (0.103 on a fit that misses 49 %) |

## Files

| File | What it does |
|---|---|
| `problems.py` | The three problems as `CustomPDE` text, and their references |
| `run.py` | One network: `PROBLEM METHOD STEPS [EVERY] [SEED]` |
| `march.py` | Windows: `PROBLEM WINDOWS STEPS [warm] [nofit] [SEED]` |
| `table.py` | The tables above from `results/*.json` |
