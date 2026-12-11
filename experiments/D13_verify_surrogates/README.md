# D13: does the error measurement work on models the package did not train?

`error_fit` measures the error of a model from the equation alone. Until now it was tested on networks this package trained. Here it is handed models from elsewhere and its answer is compared with the true error.

$$
\text{ratio} = \frac{\lVert e \rVert}{\lVert e_\text{true} \rVert}, \qquad \text{field} = \frac{\lVert e - e_\text{true} \rVert}{\lVert e_\text{true} \rVert}, \qquad e_\text{true} = u_\text{exact} - u_\text{model}
$$

- **$e$**: the correction `error_fit` returns, a function on the whole domain.
- **ratio**: the number `error_fit` reports against the true one. 1 is exact.
- **field**: how far the correction is from the true error at every point. 0 is exact. It is the stricter of the two: a ratio near 1 with a field of 0.7 is a right size by coincidence.
- **trusted**: the flag `error_fit` returns, `left < 0.1 and moved < 0.1`.

## The models

Every model is stopped at several error sizes on its way down, and measured at each stop with no argument of `error_fit` changed.

| Case | Models | Problems | Seeds |
|---|---|---|---|
| 1 | Fitted to samples of the solution, no equation in the loss (3 × 64 `tanh`, Adam, single precision) | heat, travelling Burgers front, a cubic reaction–diffusion with a made-up solution, Burgers shock ($\nu = 0.01/\pi$) | 0, 1 |
| 2 | Trained on the wrong equation: one coefficient 10 %, 1 % or 0.1 % off | heat, travelling Burgers front | 0, 1 |
| 3 | A larger network, 4 × 128, trained on the equation | travelling Burgers front, cubic, sine-Gordon | 0, 1 |
| 4 | Two space dimensions, both kinds of training | Poisson, heat | 0, 1 |
| 5 | Other architectures: random Fourier features (scales 2 and 10), `sin` (frequencies 3 and 30), GELU, ReLU | heat, travelling Burgers front, cubic | 0 |
| 6 | Not a network: a finite-difference solution on a coarse grid, drawn through its nodes by a linear or a cubic spline | heat, travelling Burgers front | 0 |

## The rule, fixed before cases 2 to 6 ran

1. **Accuracy.** Every measurement at a true error of 3 % or less is trusted and within 10 %.
2. **No false trust.** No measurement at any error size is trusted while more than 25 % off.

## Result

Counts by the ratio. "Small" is a true error of 3 % or less.

| Case | Small: measured | Small: trusted and within 10 % | Small: refused | False trust, any size |
|---|---|---|---|---|
| 1, samples only | 38 | 30 | 8 (all the shock) | 2 (the shock) |
| 2, wrong equation | 32 | 32 | 0 | 0 |
| 3, larger network | 23 | 23 | 0 | 2 (sine-Gordon) |
| 4, two dimensions | 22 | 22 | 0 | 0 |
| 5, other architectures | 64 | 32 | 30 (6 of them within 10 %) | 2 (ReLU) |
| 6, grid solutions | 12 | 9 | 1 | 2 (Burgers on 64 cells) |

- **Rule 1 holds in cases 2, 3 and 4, and in case 1 on three of four problems.** On those 107 measurements the worst ratio is 1.042 and the worst field 0.086. From a true error of 1 % down (85 measurements) the worst ratio is 1.011.
- **Rule 2 fails.** Eight measurements are trusted while 39 % to 190 times off. Judged by the field the count is 16.
- **Verdict:** the size is right where it is trusted and the error is small and smooth. The flag cannot be relied on outside that, so it is not yet a verifier.

## Where the flag is wrong

| Model | True error | Measured | Ratio | Field | Why |
|---|---|---|---|---|---|
| Burgers shock, samples only (both seeds) | 0.22, 0.25 | 0.32, 0.36 | 1.44, 1.42 | 0.64, 0.77 | The error is too large for a first-order estimate |
| sine-Gordon, 4 × 128 (both seeds) | 0.29, 0.27 | 0.41, 0.39 | 1.43, 1.44 | 0.58, 0.60 | The same |
| ReLU, heat, samples only | 0.093 | 0.30 | 3.2 | 4.0 | Not examined; see 3 below |
| ReLU, heat, samples only | 0.0016 | 0.31 | 191 | 260 | The same |
| Grid Burgers, 64 cells, cubic spline | 0.019 | 0.026 | 1.39 | 0.69 | Not examined |
| Grid Burgers, 64 cells, linear spline | 0.015 | 0.047 | 3.1 | 2.5 | Not examined |

1. **The flag tests the wrong thing at large errors.** `error_fit` solves the error's equation with every term of second order in the error dropped. `left` and `moved` say how well that linear equation was solved (0.7 % left on the shock at an error of 0.22), not whether dropping the terms was allowed. The documentation says so in prose; the flag still says trusted.
2. **Where first order ends, measured on seed 0:**

   | Problem | Trusted measurement leaves 10 % | At an error of 0.2 to 0.3 |
   |---|---|---|
   | Cubic reaction–diffusion | not up to 0.25 | 5 % low |
   | Travelling Burgers front | between 0.07 and 0.10 | 13 to 17 % high |
   | Burgers shock | wherever it is trusted (0.10 and above) | 20 to 44 % high |

3. **ReLU.** A ReLU network's second derivative is zero almost everywhere, so the residual `error_fit` reads is not that of the function the network draws. This is the likely cause and was not tested. Of the five ReLU measurements on the heat equation three are right to four digits and two are the false trusts above, with nothing in `left` or `moved` to tell them apart.

## Where it refuses a number that could have been used

- **The shock at small errors.** From a true error of 7 % down the fit is refused on every row (`left` 0.1 to 1.3), and its number is 1.2 to 28 times too high. Two causes were proposed and not separated: the error sits in a layer about 0.003 wide, thinner than any feature of the fit, and about 5 of the fit's 3,000 points fall inside it.
- **Other architectures on the travelling front.** A `tanh` network is measured down to a true error of 0.02 %. Networks with Fourier features, `sin` or GELU are refused from a true error of 1 % to 0.3 % down (`moved` 0.2 to 1; Fourier features of scale 10 at every size), with numbers from within 2 % to 2.6 times too high. A ReLU network is refused from 0.8 % down, 1.9 to 17 times too high.
- **Fourier features of scale 2 on the heat equation.** Refused at every size, and 1.6 to 7 times too high from 1 % down. With scale 10, `sin` and GELU the same equation is measured to four digits. Why the two scales differ was not examined.
- **Case 5 is one seed**, so each of these is one training.

## Two things about the checks

1. **`moved` can be off without notice in single precision.** `moved` compares two solves that cut the singular values at $10^{-10}$ and at $10^{-9}$ of the largest. The count of singular values between the two cuts, for the 800 features of the first fit at its three scales:

   | State | Single precision | Double-precision copy |
   |---|---|---|
   | Cubic, samples only, true error 0.9 % | 32, 10, 0 | 34, 60, 46 |
   | Travelling front, samples only, true error 25 % | 371, 213, 40 | 33, 60, 52 |

   - In single precision no singular value lies under $10^{-10}$: rounding puts a floor near $10^{-9}$. The double-precision copies have 99 to 615 of the 800 under it.
   - With none between the cuts (the cubic at scale 4, the scale its fit keeps) the two solves are the same and `moved` is 0 whatever the fit is worth. 85 of the 266 single-precision measurements report exactly 0: every cubic, every 2-D one and 7 of sine-Gordon, the two sine-Gordon false trusts among them.
   - With hundreds between the cuts, what lies there is rounding noise. One travelling-front model at an error of 0.28 was refused in single precision (`moved` 0.17) and trusted as a double-precision copy (`moved` 0.011) with the same weights. The copy's number was 13 % high with a field of 0.28, so here the noise refused a number that deserved it.
   - Two states were examined, so this is a mechanism seen twice, not a count.

2. **`error_map`, the grid-based measurement, on the same 222 rows:** 92 right, 11 trusted and 10 to 25 % off, 11 false trusts, 19 false refusals, 89 refused. Every one of its false trusts is on a ReLU network or a grid solution. On the shock its numbers blow up (it refuses them).

## The second measurement, tested on these models

After the result above, `error_fit` was given a second measurement: the network with its measured error taken off is measured the same way, on other points with other features.

- **`again`**: the size of that second error over the first, $\lVert e_2 \rVert / \lVert e \rVert$ (`ErrorFit.again`).
- **The rule tested**: trusted when `again` and `moved` are both under 0.1. It was written in `again.py` and committed before any model of this experiment was measured with it.
- **Pass**: no measurement trusted while more than 25 % off by the ratio, at any error size, the ReLU and grid models included.
- **Out of sample**: the threshold 0.1 was chosen on the networks of experiment D11. No model here was used for it.

275 measurements: every kept stop of the 47 model files and the grid models, as handed over (`again_table.py`).

| Rule | Trusted | Within 10 % | 10 to 25 % off | False trust | Within 10 % and refused |
|---|---|---|---|---|---|
| As it was: `left`, `moved` | 231 | 202 | 18 | 11 | 8 |
| Tested: `again`, `moved` | 193 | 191 | 0 | 2 | 19 |

1. **The rule fails its test.** Two false trusts remain, both on the ReLU network fitted to the heat solution: 3.2 and 191 times the true error, with `again` at 0.05 and 0.03.
2. **The second measurement takes the same derivatives as the first.** The second derivative of a ReLU network is zero wherever it exists, so the residual computed from it is not that of the function, in either round. No check built on that residual can see it.
3. **On the other models it removes every false trust.** These counts were made after the result was seen; they are not the test.

    | 263 measurements, not ReLU | As it was | `again`, `moved` |
    |---|---|---|
    | False trust | 9 | 0 |
    | Trusted and 10 to 25 % off | 16 | 0 |
    | Worst trusted measurement, by the ratio | 3.1 times | 7.5 % off |
    | Worst trusted measurement, by the field | 2.5 | 0.11 |
    | Within 10 % and refused | 8 | 18 |
    | Trusted at a true error of 3 % or less (168) | 135 | 133 |

    Refused now: the shock at errors of 0.10 to 0.31, sine-Gordon at 0.27 and 0.29, and both grid solutions.
4. **The cost is 10 more refusals of a size that was right.** In the 18, the size is within 10 % and 10 to 39 % of the field is not: `again` under 0.1 asks for the field, which is more than the size.
5. **`again` follows the field error.** Over the 134 of those measurements with `again` above 0.01, the field error over `again` has a median of 1.02 (0.65 to 3.4 for nine in ten).
6. **In double precision** (261 copies) the result is the same: the two ReLU false trusts, none on the other models, and 35 within 10 % refused (20 as it was), because `moved` is no longer blind there.

What follows:

- **`trusted` is not changed by this test.** The rule did not pass as it was stated.
- **The missing check is on the function, not on the fit**: whether the model has the derivatives the equation uses. With it the rule needs a new test, on models that were not seen here.
- **`error_map` has the same gap at large errors** and now reports its own `again`. Its rule and test are in `map_again.py`; the result is below.

## The same second measurement for `error_map`, tested

`error_map` solves the same linearized equation on a grid. Its check, `spread`, compares two grids, so it does not see an error too large for the linearization.

- **`again`** (`ErrorMap.again`): the corrected field put back into the equation, with the differences of $e$ the solve used, and measured once more. Zero for a linear equation.
- **The rule tested**: `trusted` becomes `spread < 0.5 and again < 0.1` when (a) no map is then a false trust, (b) at least one is as it is, and (c) the new rule refuses no more than one in five of the maps that are right as it is. It was written in `map_again.py` and committed before any of these maps was made.
- **The maps**: four nonlinear problems (the travelling Burgers front, the porous-medium equation, a cubic reaction–diffusion problem, the Nagumo front), 3 × 32 networks after 2 to 60 steps of `lm`, seeds 1 to 3, $n = 64$ and $n = 128$: 144 maps.
- **ok**: trusted and within 10 % of the true error. **False trust**: trusted and more than 25 % off. **False refusal**: refused and within 10 %.

| 144 maps | As it is (`spread`) | With `again < 0.1` |
|---|---|---|
| ok | 77 | 44 |
| Trusted and 10 to 25 % off | 16 | 0 |
| False trust | 34 | 0 |
| False refusal | 8 | 41 |
| Refused, and off | 9 | 59 |

1. **(a) holds and (b) holds.** The 34 false trusts are all on the Nagumo front, which one network does not find at any of these stages (true error 0.37 to 0.62). The map reads 1.3 to 2.6 times the true error there with `spread` under 0.05, and `again` is 0.33 to 0.48.
2. **(c) fails: 33 of the 77 good maps are refused**, where the rule allowed one in five. 27 are on the porous-medium equation, where the map is within 9 % of the true error at errors of 1 to 14 % and `again` reads 0.14 to 0.27 (once the second solve blew up, at 4e9). Why it reads that high there was not examined; the solution has a kink at its free boundary. Four are on the Burgers front and two on the Nagumo front.
3. **Verdict: `trusted` stays `spread < 0.5`, and `again` stays a number that is reported.**
4. **What a reader can use**: every false trust has `again` at 0.33 or more, and 73 of the 77 good maps have it under 0.3. A threshold of 0.3 would have met all three conditions on these maps (no false trust, 4 good maps refused). It was read off them, so it is a candidate for a new test on other problems, and a reason to look at `again` above about 0.3. It is not a result.

## What this changes

1. **The flag needs a test of the linearization.** A candidate is measured in the trust study of experiment D11: apply the correction, measure again, and compare the two sizes. Tested on these models [above](#the-second-measurement-tested-on-these-models): it removes every false trust but those of the ReLU network.
2. **A size guard is the cheap part of that.** Refusing every measured error above 10 % removes the shock, sine-Gordon and ReLU false trusts. It does not remove the two on the grid solution, where the measured error is 3 to 5 %.
3. **`moved` should be computed in double precision** or say when it could not be computed.
4. **The documentation's claim needs its limits stated:** smooth models, a true error of a few per cent or less, no shock thinner than the features.

## What was not done

- Seeds 1 and 2 of cases 5 and 6, and seed 2 of cases 1 to 4.
- Models from another package or another group. Every model here was trained by scripts in this folder.
- Operator networks, and more than two space dimensions.
- The causes marked "not examined" or "not tested" above. `vary.py` and `second_order.py` were written for them and not run.

## Files

| File | What it does |
|---|---|
| `problems.py` | The problems, the wrong-coefficient versions, the Cole–Hopf reference for the shock, the grid models |
| `common.py` | The networks, the two training loops, the measurement |
| `run.py CASE SEED` | One case; writes `results/CASE_SEED.json` and keeps the model states |
| `table.py` | Every row and the counts above |
| `again.py all PART OF`, `again.py grid` | The second measurement on every kept state; states the rule it tests |
| `again_table.py [--rows] [--float64]` | The counts of that test, by the ratio and by the field |
| `map_again.py` | The same question for `error_map`: its rule, its networks and its table |
| `probe.py spectrum STATES STEP` | The singular values between the two cuts, single and double precision |
| `vary.py`, `second_order.py` | Variations of the fit on a kept state, and the size of the dropped second-order terms (not run) |
