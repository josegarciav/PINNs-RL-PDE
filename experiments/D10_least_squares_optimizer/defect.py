"""M2's first question: does a coarse classical solve measure a network's error?

usage: uv run python defect.py PROBLEM METHOD STEPS EVERY [SEED]

``coarse.py`` solves the equation linearized about the network for its error, e_h.

At every reading of a run of ``run.py``'s METHOD (by steps), for n = 16, 32, 64, 128:

    miss = rms(e_h - e) / rms(e)    on the grid's nodes, e from the exact solution

- miss < 1: the measurement removes part of the error; one exact correction would leave
  ``miss`` of it.
- The time of the coarse solve, with the network's derivatives on the grid.

Writes ``results/defect/PROBLEM_METHOD_SEED.json`` and prints the table.
"""

import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import run as d10  # noqa: E402
from coarse import coarse_error  # noqa: E402

GRIDS = (16, 32, 64, 128)


def exact(problem, x, t):
    """The solution on the nodes, rows in time."""
    spec = d10.PROBLEMS[problem]
    xx, tt = x.numpy()[None, :], t.numpy()[:, None]
    if spec["exact"] is not None:
        return torch.tensor(spec["exact"](xx, tt) + 0.0 * xx)
    if problem.startswith("burgers"):
        from pinnrl.benchmarks.reference import burgers_cole_hopf

        return torch.tensor(burgers_cole_hopf(xx, tt, spec.get("nu", 0.01 / math.pi)))
    raise SystemExit(f"no exact solution at arbitrary points for {problem}")


def rms(v):
    return float(v.pow(2).mean().sqrt())


def measure(problem, model):
    """One row per grid: n, the error, the miss of the measurement, the solve's seconds."""
    out = []
    for n in GRIDS:
        start = time.perf_counter()
        got = coarse_error(d10.PROBLEMS[problem], model, n)
        seconds = time.perf_counter() - start
        e = got["u"] - exact(problem, got["x"], got["t"])
        out.append((n, rms(e) / rms(got["u"] - e), rms(got["e"] - e) / rms(e), seconds))
    return out


if __name__ == "__main__":
    problem, method = sys.argv[1], sys.argv[2]
    steps, every = float(sys.argv[3]), float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    table = []

    class Probe(d10.StepClock):
        def tick(self, force=False):
            before = len(self.curve)
            out = super().tick(force)
            if len(self.curve) > before:
                table.append((*self.curve[-1], measure(problem, self.model)))
                step, error, grids = table[-1]
                print(
                    f"{step:>7.0f}{error:>11.2e}"
                    + "".join(f"{miss:>9.3f}" for _, _, miss, _ in grids)
                    + "".join(f"{1e3 * s:>8.0f}" for *_, s in grids),
                    flush=True,
                )
            return out

    print(
        f"{'step':>7}{'error':>11}"
        + "".join(f"{'miss ' + str(n):>9}" for n in GRIDS)
        + "".join(f"{'ms ' + str(n):>8}" for n in GRIDS)
    )
    d10.StepClock = Probe
    d10.run_one(problem, method, seed, steps, 32, 3, every, by_steps=True)
    out = Path(__file__).parent / "results" / "defect"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{problem}_{method.replace('@', '_').replace('+', '_')}_{seed}.json"
    (out / name).write_text(json.dumps({"problem": problem, "method": method, "table": table}))
