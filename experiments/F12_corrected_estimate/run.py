"""F12: does the measured error field take the network's bias out of an identified parameter?

usage:
    python run.py train PROBLEM NOISE SEED [SEED ...]    one row per data set
    python run.py table                                  the result and the rule's verdict

A PINN identifies a parameter ``a`` with the equation as a soft term of the loss, so its
estimate is not the least-squares estimate through the equation's solution, and its distance
from that estimate does not fall with the noise. One Gauss-Newton step toward it, with the
corrected network as the model:

    e = u_theta - u(a_hat)                    measured by ``error_fit``, observations left out
    J = du / da at the observations           ``surrogate_sensitivities``
    a_c = a_hat + (J^T J)^-1 J^T (y - u_theta + e)

- ``u(a_hat)``: the solution of the equation at the estimate. ``u_theta - e`` stands for it.
- ``y``: the observations. ``y - u_theta + e`` is their misfit to that solution.
- The interval: the Laplace posterior's standard deviation ``s`` (``laplace_posterior``, the
  Cramer-Rao bound at the estimate), about ``a_hat`` and about ``a_c``.

Protocol
- ``heat``: ``u_t = alpha u_xx``, alpha = 0.05, started at 0.5. Linear. The least-squares
  estimate through the exact solution is the reference ``a_ml``.
- ``burgers``: ``u_t + u u_x = nu u_xx`` on a travelling front, nu = 0.1, started at 0.3.
  Nonlinear; the initial and side values are those of the true front and do not move with nu.
- 200 observations at uniform random points, Gaussian noise of standard deviation 0.005 and
  0.0005; ``pde.build_trainer(optimizer="lm")`` as packaged, 60 steps (heat) and 150 (burgers),
  new points every 5; data sets and starts 100 to 129.
- ``z = (estimate - truth) / s``. A calibrated estimate has a root mean square of ``z`` near 1
  and its 90 % interval holds the truth on about 27 of 30.

The rule, written before any of these rows was made
- The corrected estimate goes into the package when, on both problems:
  (a) at noise 0.0005 the 90 % interval about ``a_c`` holds the truth on at least 24 of the
      30 data sets (a data set whose error fit is not trusted counts as a miss);
  (b) at both noise levels the root mean square of ``z`` for ``a_c`` is under 1.3;
  (c) at noise 0.0005 the raw estimate fails (a) or (b) on at least one problem: otherwise
      the correction is not needed.
- If (a) or (b) fails it stays out and the result is reported as it is.

Seen before the rule was written (data sets 0, 1, 2 of ``heat`` at noise 0.005, and data set 7
of each problem to see that the script runs): the step lands on ``a_ml`` to 0.01 ``s``, and
the raw estimate is 0.3 ``s`` from it.
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from pinnrl import CustomPDE
from pinnrl.analysis import error_fit, surrogate_sensitivities
from pinnrl.uq import laplace_posterior

warnings.simplefilter("ignore")
torch.set_num_threads(1)

ROWS = Path(__file__).parent / "results" / "rows"
OBSERVATIONS = 200
NOISES = (0.005, 0.0005)
SEEDS = range(100, 130)


def heat() -> CustomPDE:
    return CustomPDE(
        "u_t - alpha*u_xx",
        domain={"x": (0, 1), "t": (0, 1)},
        parameters={"alpha": 0.05},
        trainable_parameters=["alpha"],
        parameter_initial_guesses={"alpha": 0.5},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": 0.0},
        exact_solution="exp(-alpha*pi^2*t)*sin(pi*x)",
    )


def burgers() -> CustomPDE:
    return CustomPDE(
        "u_t + u*u_x - nu*u_xx",
        domain={"x": (-5, 5), "t": (0, 2)},
        parameters={"nu": 0.1, "nu0": 0.1, "c": 1.0},
        trainable_parameters=["nu"],
        parameter_initial_guesses={"nu": 0.3},
        initial_condition="c*(1 - tanh(c*x/(2*nu0)))",
        boundary_conditions={"dirichlet": {"type": "exact"}},
        exact_solution="c*(1 - tanh(c*(x - c*t)/(2*nu0)))",
    )


PROBLEMS = {
    "heat": {"build": heat, "name": "alpha", "truth": 0.05, "steps": 60},
    "burgers": {"build": burgers, "name": "nu", "truth": 0.1, "steps": 150},
}


def heat_reference(x: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """The least-squares estimate of alpha through the exact solution."""

    def misfit(a: float) -> float:
        return float(np.sum((np.exp(-a * math.pi**2 * t) * np.sin(math.pi * x) - y) ** 2))

    return float(
        minimize_scalar(misfit, bounds=(0.01, 0.2), method="bounded", options={"xatol": 1e-11}).x
    )


def one(problem: str, noise: float, seed: int) -> dict:
    spec = PROBLEMS[problem]
    name, truth = spec["name"], spec["truth"]
    torch.manual_seed(seed)
    pde = spec["build"]()
    obs = pde.generate_synthetic_observations(n_points=OBSERVATIONS, noise_std=noise, seed=seed)
    trainer = pde.build_trainer(optimizer="lm")
    start = time.time()
    trainer.train_steps(num_steps=spec["steps"], resample_every=5)
    trained = time.time() - start
    raw = float(pde.get_trainable_parameter_values()[name])
    points = torch.cat([obs["x"].reshape(-1, 1), obs["t"].reshape(-1, 1)], dim=1)
    y = obs["u"].detach().double().numpy().ravel()
    with torch.no_grad():
        dtype = next(trainer.model.parameters()).dtype
        network = trainer.model(points.to(dtype)).double().numpy().ravel()
    std = float(laplace_posterior(pde, trainer.model, [name], sigma=noise).std[0])
    jacobian = surrogate_sensitivities(pde, trainer.model, [name], obs["x"], obs["t"]).jacobian
    jacobian = jacobian.detach().double().numpy().reshape(-1)
    kept, pde.observation_data = pde.observation_data, None  # the equation and its data only
    try:
        start = time.time()
        fit = error_fit(pde, trainer.model)
        fitted = time.time() - start
    finally:
        pde.observation_data = kept
    error = fit.at(points.to(fit.points.dtype)).detach().double().numpy().ravel()
    step = float(jacobian @ (y - network + error)) / float(jacobian @ jacobian)
    row = {
        "problem": problem,
        "noise": noise,
        "seed": seed,
        "truth": truth,
        "raw": raw,
        "corrected": raw + step,
        "std": std,
        "trusted": bool(fit.trusted),
        "left": float(fit.left),
        "moved": float(fit.moved),
        "again": float(fit.again),
        "measured_error": float(fit.relative_error),
        "true_error": float(pde.validate(trainer.model)["l2_error"]),
        "seconds_training": trained,
        "seconds_fit": fitted,
    }
    if problem == "heat":
        x, t = (obs[k].detach().double().numpy().ravel() for k in ("x", "t"))
        row["reference"] = heat_reference(x, t, y)
    return row


def train(problem: str, noise: float, seeds: list[int]) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = ROWS / f"{problem}_{noise:g}_s{seed}.json"
        if path.exists():
            continue
        row = one(problem, noise, seed)
        path.write_text(json.dumps(row))
        z = {k: (row[k] - row["truth"]) / row["std"] for k in ("raw", "corrected")}
        print(
            f"{problem} noise {noise:g} seed {seed}: raw {row['raw']:.6f} ({z['raw']:+.2f} s) "
            f"corrected {row['corrected']:.6f} ({z['corrected']:+.2f} s) s {row['std']:.2e} "
            f"fit {'trusted' if row['trusted'] else 'NOT trusted'} again {row['again']:.3f} "
            f"error {row['true_error']:.1e} {row['seconds_training']:.0f}+{row['seconds_fit']:.0f}s",
            flush=True,
        )


def table() -> None:
    rows = [json.loads(path.read_text()) for path in sorted(ROWS.glob("*.json"))]
    rows = [row for row in rows if row["seed"] in SEEDS]
    verdict = {"a": True, "b": True, "raw fails": False}
    print(f"{'problem':8s} {'noise':>7s} {'sets':>4s} {'trusted':>7s} | {'estimate':9s} "
          f"{'rms z':>6s} {'mean z':>7s} {'in 90 %':>8s} | to the reference, in s (median, worst)")  # fmt: skip
    for problem in PROBLEMS:
        for noise in NOISES:
            sets = [row for row in rows if row["problem"] == problem and row["noise"] == noise]
            if not sets:
                continue
            trusted = sum(row["trusted"] for row in sets)
            for which in ("raw", "corrected"):
                z = np.array([(row[which] - row["truth"]) / row["std"] for row in sets])
                inside = np.abs(z) < 1.6449
                if which == "corrected":  # a fit that is not trusted gives no corrected estimate
                    inside &= np.array([row["trusted"] for row in sets])
                rms, covered = float(np.sqrt(np.mean(z**2))), int(inside.sum())
                reference = ""
                if "reference" in sets[0]:
                    off = np.abs([(row[which] - row["reference"]) / row["std"] for row in sets])
                    reference = f"{np.median(off):.3f}, {off.max():.3f}"
                print(f"{problem:8s} {noise:7g} {len(sets):4d} {trusted:7d} | {which:9s} "
                      f"{rms:6.2f} {z.mean():+7.2f} {covered:5d}/{len(sets)} | {reference}")  # fmt: skip
                enough = covered >= 24 * len(sets) / 30
                if which == "corrected":
                    verdict["b"] &= rms < 1.3
                    if noise == NOISES[1]:
                        verdict["a"] &= enough
                elif noise == NOISES[1] and not (enough and rms < 1.3):
                    verdict["raw fails"] = True
    complete = len(rows) == len(PROBLEMS) * len(NOISES) * len(SEEDS)
    passed = verdict["a"] and verdict["b"] and verdict["raw fails"]
    print(f"\nrule: (a) {'holds' if verdict['a'] else 'fails'}, (b) "
          f"{'holds' if verdict['b'] else 'fails'}, (c) the raw estimate "
          f"{'fails at low noise' if verdict['raw fails'] else 'passes at low noise'} -> "
          f"{'into the package' if passed else 'stays out'}"
          f"{'' if complete else f' (NOT COMPLETE: {len(rows)} rows)'}")  # fmt: skip


def main() -> None:
    if len(sys.argv) > 4 and sys.argv[1] == "train":
        train(sys.argv[2], float(sys.argv[3]), [int(seed) for seed in sys.argv[4:]])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
