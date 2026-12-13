# D12: the package against the best published results

Until now every comparison in this repository was against its own baselines. This one sets the package's training methods beside the best error published for seven problems the field uses.

$$
\text{error} = \frac{\lVert u_\theta - u_\text{ref} \rVert_2}{\lVert u_\text{ref} \rVert_2} \quad \text{on the published test grid}
$$

- **$u_\text{ref}$**: an exact formula (Burgers by the Cole–Hopf integral, convection, reaction, wave, Helmholtz, Poisson) or a spectral solve at tight tolerance (Allen–Cahn, checked by refinement; see the last section).
- **Network**: 3 × 32 `tanh`, 2,241 weights, inputs scaled to $[-1, 1]$, double precision.
- **Budget**: 300 to 800 steps of `lm`, or 4,000 to 6,000 steps of `filter`. One seed. The machine was shared, so the runs were cut short and no time is reported.
- **Published numbers**: [published.md](published.md), with the source, network, optimizer and cost of each.

## Result

| Problem | Best published | Network, optimizer, cost | This package, 3 × 32 | Against the best |
|---|---|---|---|---|
| Burgers, $\nu = 0.01/\pi$ | 1.6e-08 | 8 × 20; Adam then SSBroyden, 30,000 iterations; 2,812 s on a GPU | 2.4e-04 (`lm`, points drawn from the residual, 700 steps) | 15,000 times behind |
| Allen–Cahn | 2.2e-06 | 3 × 30, periodic inputs; Adam then SSBroyden, 20,000 iterations | 1.1e-02 (`lm`, 700 steps) | 4,800 times behind |
| Helmholtz, $\sin(\pi x)\sin(4\pi y)$ | 2.0e-09 | 4 × 30, periodic inputs; natural gradient; 251 to 540 s on a GPU | 3.3e-03 (`lm`, 300 steps) | 1.6 million times behind |
| Wave, $c = 2$, two modes | 6.7e-06 | 1,145 weights; Levenberg–Marquardt, 30,000 iterations; 0.77 h on a GPU | 4.7e-02 (`lm`, last layer solved, conditions built in, 500 steps) | 7,000 times behind |
| Poisson, 2-D | 2.4e-07 | 1 × 64; natural gradient, 500 iterations; 43 s | 2.8e-07 (`lm`, last layer solved, 300 steps) | level |
| Convection, $\beta = 40$ | 1.9e-03 | 3 × (50 to 400); Adam, L-BFGS, NNCG, 41,000 iterations | 8.9e-05 (`lm`, 300 steps) | 21 times ahead |
| Reaction | 9.9e-03 | the same | 3.1e-04 (`filter`, 4,000 steps) | 32 times ahead |

- **Behind by three to six orders of magnitude on four of seven**: the shock (Burgers), the sharp layer (Allen–Cahn), and the two problems with several wavelengths in the domain (Helmholtz, wave).
- **Level on Poisson, ahead on convection and reaction.** The two published numbers it beats are from 2024 and older methods; nothing newer was found for those setups.
- **Against the paper that set the Burgers problem** (Raissi et al., 2019: 6.7e-04 with 9 × 20 and L-BFGS): 2.8 times ahead.
- **A wave result of 1.2e-15** is published (sketched Gauss–Newton, 11,225 weights, double precision, 635 s on an H100). It is left out of the table as one run without seeds; against it the package is 13 orders behind.

## What is not comparable

1. **The budget.** 300 to 800 steps here against 20,000 to 300,000 iterations there. Experiment D10 reached 1e-9 to 1e-10 on the heat equation in 180 s, so a longer run would close part of the gap. How much is not measured.
2. **The network's inputs.** The best Allen–Cahn and Helmholtz results give the network $\cos$ and $\sin$ of the coordinates, so the periodic condition holds exactly. The package had no such option when this table was made. It has one since (`conditions="built_in"`), and experiment D15 measured it at these settings: Allen–Cahn 7.0e-04 where the table has 1.1e-02 (one seed), 320 times behind the best.
3. **One seed.** Every number in the package's column is one run.
4. **Hardware and precision.** A GPU there, one core of a shared laptop here; double precision on both sides for the best numbers.

## What failed inside the package

| Method | Where it failed (error) | Where it worked |
|---|---|---|
| `filter` | Burgers (0.69), Allen–Cahn (1.1), convection (1.6) | Reaction (3.1e-04, the best there) |
| `lm`, last layer solved | Convection (0.87), Helmholtz (92), wave (0.37) | Poisson (2.8e-07, 25 times better than `lm` alone) |
| `lm`, conditions built in | Allen–Cahn (0.84, against 1.1e-02 in the loss) | Burgers (8.4e-04, level with `lm`) |
| Adam then L-BFGS | Wave (0.40) | Burgers (6.1e-03, 25 times behind `lm` with residual points) |

- **The filter of D10 does not carry over as packaged.** D10 measured it ahead on Burgers; that was the prototype with its own rows and settings. With the package's defaults and 48 + 4 + 8 rows a batch it does not leave the start on three of four problems here. Not examined further.
- **Solving the last layer blows up on Helmholtz** (error 92) and stalls on convection and the wave. D10 saw the same on nonlinear equations with a cold start; here it happens on linear ones with several wavelengths.
- **Not run**: Korteweg–de Vries, Kuramoto–Sivashinsky, the heat equation of the published setup, a larger network, seeds 1 and 2.

## Reading

- **The package is not at the state of the art on the standard hard problems**, with the network and budget its documentation recommends. On smooth problems it is level or ahead.
- **Three things the leaders have and the package lacks**: periodic conditions built into the inputs, a quasi-Newton or natural-gradient optimizer run for tens of thousands of iterations, and points drawn from the residual as the default for fronts.
- **Next**, in this order: periodic inputs as a built-in condition; the same table at the published budgets on a quiet machine, three seeds, with times; then the two equations not run.

## A note on the Allen–Cahn reference

- **Our reference**: Fourier collocation with an eighth-order integrator at tolerance 1e-12. Against the solve on 4,096 points, the solve on 512 points differs by 1.1e-05, on 1,024 by 3.4e-06, on 2,048 by 7.0e-07.
- **Why it converges slowly**: the initial condition $x^2\cos(\pi x)$ has a kink at the periodic seam, where $u_x$ jumps from −2 to +2.
- **What follows, if the same holds for the references others used**: several papers state a reference of 512 modes. An error below 1e-05 against such a reference is agreement with that reference, not with the solution. We did not reproduce their solver, so this is a question, not a finding.

## Files

| File | What it does |
|---|---|
| `problems.py` | The seven problems as `CustomPDE` text, their references and test grids |
| `check_references.py` | The accuracy of each reference (`results/check_references.json`) |
| `run.py` | One run: `PROBLEM METHOD NET SEED [STEPS]` |
| `run_jobs.py`, `jobs.txt` | The queue that was run |
| `table.py` | The tables above from `results/*.json` |
| `published.md` | The published numbers and their sources |
