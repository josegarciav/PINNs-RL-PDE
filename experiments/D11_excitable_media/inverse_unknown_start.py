"""D11, inverse, step 4: the recording starts at t = 1 ms, with the pulse under way.

The state of the axon at 1 ms (V and the three gates along x) is not known, so the
method of lines has nothing to start from. Records: V at the three sensors on [1, 4.5] ms
(3 x 71 numbers).

The classical side, treated fairly: a pulse forgets how it was started but for where it
is. So the unknown state is taken to be that of a pulse the estimator starts itself, with a
stimulus of its own at an unknown time ``t0``:

    V_model(x_s, t; a, b, t0) = U(x_s, t - t0; a, b)

- ``U``: the method of lines from rest (the rest of the axon with factors ``a``, ``b``)
  plus a bump of 60 mV, 0.5 cm wide, at the left end. The true stimulus (80 mV, 0.3 cm
  at t = 0) is not used.
- Three unknowns ``(a, b, t0)``, from ``(0.7, 1.3, 0)``.

The network's side is ``inverse_single.py lm RECORDS STEPS FROM=1.0``: no initial
condition, the residual on [1, 4.5] and the records.

usage: python inverse_unknown_start.py classical
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq, least_squares

sys.path.insert(0, str(Path(__file__).parent))
import inverse  # noqa: E402
from inverse import HH, SIGMA, TIMES, TRUE  # noqa: E402
from problems import _rates  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

FIRST = 1.0  # ms
KEEP = TIMES >= FIRST - 1e-9
KICK, WIDTH = 60.0, 0.5  # the estimator's own stimulus


def rest_state(a: float, b: float) -> np.ndarray:
    """``(V, m, h, n)`` at rest for the factors ``a``, ``b``: no ionic current, gates settled."""

    def gates(V):
        r = _rates(V)
        return [float(r["a" + g] / (r["a" + g] + r["b" + g])) for g in "mhn"]

    def current(V):
        m, h, n = gates(V)
        return a * TRUE[0] * m**3 * h * (V - HH["ENa"]) + b * TRUE[1] * n**4 * (V - HH["EK"]) + HH["gL"] * (V - HH["EL"])  # fmt: skip

    grid = np.linspace(-90.0, -40.0, 101)  # the first root from below is the rest
    values = np.array([current(V) for V in grid])
    crossing = np.nonzero((values[:-1] < 0) & (values[1:] >= 0))[0]
    V = brentq(current, grid[crossing[0]], grid[crossing[0] + 1], xtol=1e-12) if len(crossing) else HH["rest"]  # fmt: skip
    return np.array([V, *gates(V)])


class Shifted:
    """``(a, b, t0) -> V`` at the sensors at the recorded times; counts its solves."""

    def __init__(self, nx: int = 601):
        self.nx, self.solves = nx, 0
        self.x = np.linspace(*HH["x"], nx)

    def __call__(self, a: float, b: float, t0: float) -> np.ndarray:
        rest = rest_state(a, b)
        initial = np.repeat(rest[:, None], self.nx, axis=1)
        initial[0] += KICK * np.exp(-((self.x / WIDTH) ** 2))
        times = np.concatenate([[0.0], TIMES[KEEP] - t0])
        model = inverse.Lines(self.nx, times=times, initial=initial)
        self.solves += 1
        return model(a, b)[:, 1:]


def fit(y: np.ndarray, start=(*inverse.START, 0.0)) -> dict:
    model = Shifted()
    path = []

    def misfit(theta):
        r = ((model(*theta) - y) / SIGMA).ravel()
        path.append((*map(float, theta), float(r @ r)))
        return r

    out = least_squares(misfit, start, method="trf", diff_step=1e-3, x_scale=(1.0, 1.0, 0.1), bounds=([0.2, 0.2, -2.0], [3.0, 3.0, 0.9]), xtol=1e-8, ftol=1e-10)  # fmt: skip
    J = out.jac
    covariance = np.linalg.inv(J.T @ J)
    s = np.linalg.svd(J, compute_uv=False)
    return dict(
        estimate=out.x.tolist(),
        error_percent=(100 * (out.x[:2] - 1)).tolist(),
        std=(np.sqrt(np.diag(covariance))).tolist(),
        singular_values=s.tolist(),
        solves=model.solves,
        chi2=float(2 * out.cost),
        rows=int(y.size),
        status=int(out.status),
        path=path,
    )


def run_classical():
    out = {}
    for seed in (None, *inverse.SEEDS):
        y = inverse.records(seed)[:, KEEP]
        out[inverse.tag(seed)] = got = fit(y)
        print(f"unknown start, classical {inverse.tag(seed):6s} a {got['estimate'][0]:.4f} b {got['estimate'][1]:.4f} t0 {got['estimate'][2]:+.4f} ms "
              f"error % {got['error_percent'][0]:+.2f} {got['error_percent'][1]:+.2f} solves {got['solves']} chi2 {got['chi2']:.1f} / {got['rows']} "
              f"singular values " + " ".join(f"{v:.0f}" for v in got["singular_values"]), flush=True)  # fmt: skip
    (inverse.OUT / "unknown_start_classical.json").write_text(json.dumps(out))


if __name__ == "__main__":
    start = time.perf_counter()
    {"classical": run_classical}[sys.argv[1]]()
    print(f"{time.perf_counter() - start:.0f} s (machine shared)")
