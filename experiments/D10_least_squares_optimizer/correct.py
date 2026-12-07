"""M2's second question: can the network take the correction a coarse solve measures?

usage: uv run python correct.py PROBLEM METHOD STEPS EVERY [SEED]

At every reading of a run of ``run.py``'s METHOD (by steps), without disturbing the run:

1. ``coarse.py`` measures the network's error e_h on n x n cells (n = 64 and 128).
2. One damped least-squares step moves the weights so that u changes by -e_h at the
   interior nodes:

       delta = -(A^T A + lam I)^{-1} A^T e_h,    A = du/dtheta at the nodes

   - A needs no derivative of u in x or t: a fit of values, not of an equation.
   - lam: a ladder of dampings, each a multiple of the mean diagonal of A^T A.
3. For each lam: the true error of the corrected network (the run's reference points),
   and the error the coarse solver measures again after the step. The second needs no
   exact solution: it is how a method would choose lam.

The weights are put back after each trial. Prints, per reading and n: the error before,
the best error after over the ladder, the error after at the lam with the smallest
re-measured error, and that lam. Writes ``results/correct/PROBLEM_METHOD_SEED.json``.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.func import grad, vmap

sys.path.insert(0, str(Path(__file__).parent))
import run as d10  # noqa: E402
from coarse import coarse_error  # noqa: E402

GRIDS = (64, 128)
LADDER = (1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6)


def rms(v):
    return float(v.pow(2).mean().sqrt())


def trial(problem, clock):
    """One row per grid: (n, error before, best after, after at the chosen lam, the lam)."""
    model, spec = clock.model, d10.PROBLEMS[problem]
    weights = d10.Weights(model)
    theta = weights.read()
    value = d10.residual_rows(problem, model)[0].value

    def error():
        with torch.no_grad():
            pred = model(clock.points)[:, 0].numpy()
        return float(np.linalg.norm(pred - clock.values) / clock.norm)

    before, out = error(), []
    for n in GRIDS:
        got = coarse_error(spec, model, n)
        inner = (slice(1, None), slice(1, -1))  # not the initial line, not the sides
        xs, ts = got["x"][inner[1]], got["t"][inner[0]]
        z = torch.stack([xs.repeat(len(ts)), ts.repeat_interleave(len(xs))], 1)
        e_h = got["e"][inner].reshape(-1)
        tree = weights.tree(theta)
        per_point = vmap(grad(value, argnums=0), in_dims=(None, 0))(tree, z)
        A = torch.cat([per_point[name].reshape(z.shape[0], -1) for name in tree], dim=1)
        gram, rhs = A.T @ A, A.T @ e_h
        eye = torch.eye(gram.shape[0], dtype=gram.dtype)
        level = float(gram.diagonal().mean())
        trials = []
        for lam in LADDER:
            factor, info = torch.linalg.cholesky_ex(gram + lam * level * eye)
            if int(info) != 0:
                continue
            delta = -torch.cholesky_solve(rhs[:, None], factor)[:, 0]
            weights.write(theta + delta)
            again = rms(coarse_error(spec, model, 64)["e"])
            trials.append((lam, error(), again, rms(A @ delta + e_h) / rms(e_h)))
            weights.write(theta)
        best = min(t[1] for t in trials)
        chosen = min(trials, key=lambda t: t[2])
        out.append((n, before, best, chosen[1], chosen[0], chosen[3], rms(got["e"]), chosen[2]))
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
            if len(self.curve) > before and self.curve[-1][0] > 0:
                grids = trial(problem, self)
                table.append((self.curve[-1][0], grids))
                for n, was, best, got, lam, fit, measured, again in grids:
                    print(
                        f"{self.curve[-1][0]:>7.0f}{n:>5}{was:>11.2e}{best:>11.2e}{got:>11.2e}"
                        f"{lam:>9.0e}{fit:>8.3f}{measured:>11.2e}{again:>11.2e}",
                        flush=True,
                    )
            return out

    print(
        f"{'step':>7}{'n':>5}{'before':>11}{'best':>11}{'chosen':>11}{'lam':>9}{'unfit':>8}"
        f"{'measured':>11}{'again':>11}"
    )
    d10.StepClock = Probe
    d10.run_one(problem, method, seed, steps, 32, 3, every, by_steps=True)
    out = Path(__file__).parent / "results" / "correct"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{problem}_{method.replace('@', '_').replace('+', '_')}_{seed}.json"
    (out / name).write_text(json.dumps({"problem": problem, "method": method, "table": table}))
