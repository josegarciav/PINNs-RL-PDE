# F12: does the measured error field take the network's bias out of an identified parameter?

One Gauss–Newton step from the network's estimate, with the corrected network as the model:

$$
a_c = \hat a + (J^\top J)^{-1} J^\top \big(y - u_\theta + e\big)
$$

- **$\hat a$**: the parameter the network identified, with the equation as a term of its loss. The raw estimate.
- **$a_c$**: the corrected estimate.
- **$e$**: the network's error, $u_\theta - u(\hat a)$, measured by `error_fit` with the observations left out.
- **$J$**: the derivative of the solution with respect to the parameter at the observations (`surrogate_sensitivities`).
- **$y$**: the observations.
- **$s$**: the standard deviation of the Laplace posterior (`laplace_posterior`).
- **$z$**: (estimate − truth) / $s$. A calibrated estimate has a root mean square of $z$ near 1, and its 90 % interval holds the truth on about 27 data sets of 30.
- **The reference**: the least-squares estimate through the exact solution. Known for the heat problem only.

## The rule, fixed before any run

The corrected estimate goes into the package when, on both problems:

1. at noise 0.0005 the 90 % interval about $a_c$ holds the truth on at least 24 of the 30 data sets, a data set whose error fit is not trusted counting as a miss;
2. at both noise levels the root mean square of $z$ for $a_c$ is under 1.3;
3. at noise 0.0005 the raw estimate fails 1 or 2 on at least one problem. Otherwise the correction is not needed.

The rule is in `run.py`, committed before the runs.

## Protocol

- **Heat**: $u_t = \alpha u_{xx}$, $\alpha = 0.05$, started at 0.5. Linear.
- **Burgers**: $u_t + u u_x = \nu u_{xx}$ on a travelling front, $\nu = 0.1$, started at 0.3. Nonlinear.
- 200 observations at random points, Gaussian noise of standard deviation 0.005 and 0.0005.
- `pde.build_trainer(optimizer="lm")` as packaged, 60 steps (heat) and 150 (Burgers). Data sets 100 to 129.

## Result

**Conditions 1 and 3 fail. The corrected estimate stays out of the package.**

| Problem | Noise | Error fits trusted | Estimate | Root mean square of $z$ | Truth in the 90 % interval | Distance to the reference in $s$: median, worst |
|---|---|---|---|---|---|---|
| Heat | 0.005 | 30 of 30 | raw | 0.94 | 27 of 30 | 0.169, 0.478 |
| | | | corrected | 0.88 | 28 of 30 | 0.001, 0.004 |
| Heat | 0.0005 | 30 of 30 | raw | 0.93 | 27 of 30 | 0.161, 0.511 |
| | | | corrected | 0.88 | 28 of 30 | 0.001, 0.003 |
| Burgers | 0.005 | 28 of 30 | raw | 1.05 | 26 of 30 | |
| | | | corrected | 0.99 | 24 of 30 | |
| Burgers | 0.0005 | 15 of 30 | raw | 1.05 | 26 of 30 | |
| | | | corrected | 0.98 | 13 of 30 | |

1. **Condition 3 fails: the raw estimate is already calibrated.** With `lm` its interval holds the truth on 26 or 27 data sets of 30 on both problems at both noises, with a root mean square of $z$ of 0.93 to 1.05. There is nothing to correct.
2. **Condition 1 fails on Burgers, on the trust flag.** At the low noise the error fit is trusted on 15 of the 30 data sets, so the corrected interval counts on 13 where 24 were asked. The refused fits are no worse than the trusted ones: the measured error over the true one is 0.79 to 1.04 on the 15 refused and 0.52 to 1.04 on the 15 trusted, at true errors of 2e-05 to 6e-05 (the true error is taken against the solution at the true parameter, the measured one at the estimate). The flag refuses on `left` (0.10 to 0.28), as it does at small errors in experiment D11, finding 7.
3. **Condition 2 holds**: 0.88 to 0.99.

    The flag changed after this verdict (2026-12-11: `again`, `moved` and `jumps` under 0.1, experiment D13). By that flag all 120 fits here are trusted, and the corrected interval holds the truth on 27 and 28 data sets of 30 at the low noise, so condition 1 would hold. Condition 3 fails either way, and the verdict stands.
4. **On the linear problem the step does what it was built for.** It takes the estimate from 0.17 $s$ of the reference (0.5 at worst) to 0.001 $s$. That is a fifth of a standard deviation, which no interval notices.
5. **The premise was wrong.** The docstring of `run.py` says the raw estimate's distance from the reference does not fall with the noise. In units of $s$ it is the same at both noises (0.17 and 0.16), and $s$ is proportional to the noise, so the distance falls with it.

## What follows

1. **No corrected estimate in the package.** An estimate identified with `lm` and its Laplace interval can be used as they are on these two problems.
2. **The inverse page quotes the raw coverage**: 27 of 30 on the heat problem at noise 0.005.
3. **Not tested**: a network trained by Adam, and a problem with more than one parameter.

## Files

| File | What it does |
|---|---|
| `run.py train PROBLEM NOISE SEED [SEED ...]` | One row per data set under `results/rows` |
| `run.py table` | The table above and the rule's verdict |
