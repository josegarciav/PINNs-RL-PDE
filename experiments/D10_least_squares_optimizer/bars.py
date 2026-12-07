"""Does the filter's covariance give error bars on the solution?

usage: uv run python bars.py PROBLEM METHOD STEPS EVERY [SEED]

The filter carries P, its covariance of the weights for rows with unit noise. At a point z,
with a(z) = du/dtheta:

    s(z)^2 = a(z)^T P a(z)                            the filter's variance of u at z
    q      = mean of  r^T (J P J^T + I)^-1 r / m      over fresh batches of m rows
    bar(z) = sqrt(q) s(z)

- q: the noise the rows show. For a filter whose model holds, q = 1.
- bar: the error bar the filter gives for free, since it already holds P.

The control is what anyone can compute after training, with no filter (the linearized
Laplace posterior on one sample of N rows, r and J its rows and their Jacobian):

    P_L = (J^T J + I)^-1,    q_L = |r|^2 / max(N - p, 1) or the mean r^2,    bar_L = sqrt(q_L) s_L

At every reading of a run of ``run.py``'s METHOD (by steps), on the interior nodes of the
grid the error is graded on (1024 of them), with e = u_theta - u:

- size   = rms(e) / rms(bar)                   1: the bars have the error's size
- in 2   = share of nodes with |e| <= 2 bar    0.95 for a normal error with that bar
- shape  = rank correlation of |e| and bar     1: the bars are large where the error is
- eq     = rank correlation of |e| and |r|, the equation's residual at the node: the
           indicator every PINN has

Writes ``results/bars/PROBLEM_METHOD_SEED.json`` and prints the table.
"""

import json
import sys
from pathlib import Path

import torch
from torch.func import grad, vmap

sys.path.insert(0, str(Path(__file__).parent))
import run as d10  # noqa: E402

BATCHES = 16  # fresh batches behind q
NODES = 1024


def ranks(v):
    out = torch.empty_like(v)
    out[v.argsort()] = torch.arange(len(v), dtype=v.dtype)
    return out


def rank_correlation(a, b):
    ra, rb = ranks(a) - (len(a) - 1) / 2, ranks(b) - (len(b) - 1) / 2
    return float((ra @ rb) / (ra.norm() * rb.norm()).clamp_min(1e-300))


def rms(v):
    return float(v.pow(2).mean().sqrt())


def interior(problem, points, values):
    """Up to ``NODES`` of the grading points that lie off the initial line and the sides."""
    (x0, x1), (t0, _) = d10.PROBLEMS[problem]["x"], d10.PROBLEMS[problem]["t"]
    span = x1 - x0
    inside = (points[:, 0] > x0 + 1e-9 * span) & (points[:, 0] < x1 - 1e-9 * span)
    index = torch.nonzero(inside & (points[:, 1] > t0 + 1e-12))[:, 0]
    pick = torch.randperm(len(index), generator=torch.Generator().manual_seed(5))[:NODES]
    index = index[pick]
    return points[index], torch.as_tensor(values)[index]


def reading(problem, model, P, z, exact, generator):
    weights = d10.Weights(model)
    tree = weights.tree(weights.read())
    rows, jacobian = d10.residual_rows(problem, model)
    unit = (1, 1, 1)
    per_point = vmap(grad(rows.value, argnums=0), in_dims=(None, 0))(tree, z)
    a = torch.cat([per_point[name].reshape(len(z), -1) for name in tree], dim=1)
    with torch.no_grad():
        e = (model(z)[:, 0] - exact).abs()
    equation = d10.residual_values(problem, model, z)

    # The filter's bar.
    s = (a @ P * a).sum(1).clamp_min(0.0).sqrt()
    shown = []
    for _ in range(BATCHES):
        pts = d10.sample(problem, generator, (48, 8, 8))
        r = rows(tree, *pts, counts=unit).detach()
        J = jacobian(tree, *pts, counts=unit).detach()
        S = J @ P @ J.T + torch.eye(len(r), dtype=r.dtype)
        shown.append(float(r @ torch.linalg.solve(S, r)) / len(r))
    q = sum(shown) / len(shown)
    bar = q**0.5 * s

    # The control: the linearized Laplace posterior on one full sample.
    pts = d10.sample(problem, generator)
    r = rows(tree, *pts, counts=unit).detach()
    J = jacobian(tree, *pts, counts=unit).detach()
    information = J.T @ J + torch.eye(J.shape[1], dtype=J.dtype)
    factor = torch.linalg.cholesky(information)
    half = torch.linalg.solve_triangular(factor, a.T, upper=False)  # L^-1 a^T
    s_l = half.pow(2).sum(0).sqrt()
    q_l = float(r @ r) / (len(r) - J.shape[1]) if len(r) > J.shape[1] else float(r.pow(2).mean())
    bar_l = q_l**0.5 * s_l

    def grade(b):
        return (
            rms(e) / max(rms(b), 1e-300),
            float((e <= 2.0 * b).double().mean()),
            rank_correlation(e, b),
        )

    return {
        "q": q,
        "filter": grade(bar),
        "laplace": grade(bar_l),
        "equation": rank_correlation(e, equation),
        "trace": float(P.diagonal().sum()),
    }


if __name__ == "__main__":
    problem, method = sys.argv[1], sys.argv[2]
    steps, every = float(sys.argv[3]), float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    kept: dict = {}
    table = []
    fresh = torch.Generator().manual_seed(4242)  # its own: the filter's stream is untouched
    original = d10.run_filter

    def with_covariance(*args, **kwargs):
        kwargs.setdefault("keep", kept)
        return original(*args, **kwargs)

    class Probe(d10.StepClock):
        def tick(self, force=False):
            before = len(self.curve)
            out = super().tick(force)
            if len(self.curve) > before and "P" in kept:
                if not hasattr(self, "nodes"):
                    self.nodes = interior(problem, self.points, self.values)
                got = reading(problem, self.model, kept["P"], *self.nodes, fresh)
                table.append((*self.curve[-1], got))
                f, lap = got["filter"], got["laplace"]
                print(
                    f"{self.curve[-1][0]:>7.0f}{self.curve[-1][1]:>10.2e}{got['q']:>10.2e}"
                    f"{f[0]:>9.2f}{f[1]:>7.2f}{f[2]:>7.2f}"
                    f"{lap[0]:>10.2f}{lap[1]:>7.2f}{lap[2]:>7.2f}{got['equation']:>7.2f}",
                    flush=True,
                )
            return out

    print(
        f"{'step':>7}{'error':>10}{'q':>10}{'size':>9}{'in 2':>7}{'shape':>7}"
        f"{'size L':>10}{'in 2':>7}{'shape':>7}{'eq':>7}"
    )
    d10.run_filter = with_covariance
    d10.StepClock = Probe
    d10.run_one(problem, method, seed, steps, 32, 3, every, by_steps=True)
    out = Path(__file__).parent / "results" / "bars"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{problem}_{method.replace('@', '_').replace('+', '_')}_{seed}.json"
    (out / name).write_text(json.dumps({"problem": problem, "method": method, "table": table}))
