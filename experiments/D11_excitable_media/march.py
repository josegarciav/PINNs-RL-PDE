"""D11: marching in windows of time, each window a network of its own.

    u_k(x, t) = u_{k-1}(x, t_k) + (t - t_k) / (t_{k+1} - t_k) N_k(x, t),   t in [t_k, t_{k+1}]

- ``N_k``: the network of window ``k``, trained by Levenberg-Marquardt on the equation's
  residual alone; the start of the window holds exactly (``conditions="built_in"``).
- ``u_{k-1}(x, t_k)``: the window before, read at its last time. Window 0 starts from the
  problem's initial condition.
- A window sees the solution over a short time, so a front that is thin in the whole
  domain is wide in the window.
- The hand-over is a cubic spline of ``u_{k-1}(x, t_k)`` on 4,001 points (``Spline``).

usage: uv run python march.py PROBLEM WINDOWS STEPS [warm] [nofit] [SEED]

``warm`` starts each network from the one before. Prints, per window, the error against the
reference inside the window and the error measured without it (``error_fit``); at the end
the error over the whole domain. Writes ``results/march_PROBLEM_WINDOWS_STEPS[_warm].json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).parent))
import problems  # noqa: E402
from run import REST  # noqa: E402

from pinnrl.analysis import error_fit  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)


class Spline:
    """A field over ``x`` as a cubic spline through its values on a uniform grid.

    - What a window leaves to the next: ``u_k(x, t_{k+1})`` read once on ``nodes`` points,
      so window ``k + 1`` does not evaluate every network before it.
    - Its second derivative in ``x`` is continuous, as the residual needs.
    """

    def __init__(self, function, lo: float, hi: float, nodes: int = 4001):
        x = np.linspace(lo, hi, nodes)
        with torch.no_grad():
            values = function(torch.as_tensor(x, dtype=torch.float64)[:, None]).numpy()
        spline = CubicSpline(x, values, axis=0)
        self.lo, self.h, self.last = lo, (hi - lo) / (nodes - 1), nodes - 2
        self.c = torch.as_tensor(spline.c, dtype=torch.float64)  # (4, nodes - 1, fields)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c.to(x.dtype)
        cell = ((x[:, 0].detach() - self.lo) / self.h).floor().clamp(0, self.last).long()
        s = x[:, :1] - (self.lo + self.h * cell[:, None].to(x.dtype))
        return ((c[0, cell] * s + c[1, cell]) * s + c[2, cell]) * s + c[3, cell]


def at_time(model, t_end: float):
    """``x -> model(x, t_end)``."""
    model.native_values = False

    def u0(x: torch.Tensor) -> torch.Tensor:
        return model(torch.cat([x, torch.full_like(x[:, :1], t_end)], dim=1))

    return u0


def squares(pde, model, name: str, n: int = 2048, seed: int = 11):
    """Per field, the sums of squares of the error and of the reference's departure from rest."""
    generator = torch.Generator().manual_seed(seed)
    (x_lo, x_hi), (t_lo, t_hi) = pde.domain[0], pde.time_domain
    x = x_lo + (x_hi - x_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    t = t_lo + (t_hi - t_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    with torch.no_grad():
        u = model(torch.cat([x, t], dim=1)).double()
    reference = pde.exact_solution(x, t).double()
    rest = torch.tensor(REST[name], dtype=torch.float64)
    return (u - reference).pow(2).sum(0), (reference - rest).pow(2).sum(0)


class Marched:
    """The windows as one function ``u(z)``, ``z = (x, t)``: each point goes to its window."""

    def __init__(self, edges: list[float], models: list):
        self.edges, self.models = edges, models

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        inner = torch.tensor(self.edges[1:-1], dtype=z.dtype)
        window = torch.bucketize(z[:, -1].contiguous(), inner, right=True)
        parts = [None] * len(self.models)
        with torch.no_grad():
            for k, model in enumerate(self.models):
                if bool((window == k).any()):
                    parts[k] = model(z[window == k])
        out = torch.zeros(len(z), next(p for p in parts if p is not None).shape[1], dtype=z.dtype)
        for k, part in enumerate(parts):
            if part is not None:
                out[window == k] = part.to(z.dtype)
        return out


def march(name: str, edges: list[float], steps: int, warm: bool = False, fit: bool = True, seed: int = 0, say=print):  # fmt: skip
    """Train the windows in order. Returns ``(Marched, rows)``, a row of numbers per window."""
    torch.manual_seed(seed)
    initial, state, rows, models, start = None, None, [], [], time.perf_counter()
    for k in range(len(edges) - 1):
        pde = problems.PROBLEMS[name](t=(edges[k], edges[k + 1]), initial=initial)
        trainer = pde.build_trainer(
            "feedforward",
            model={"hidden_dims": [32, 32, 32], "layer_norm": False},
            normalize=True,
            conditions="built_in",
            optimizer="lm",
            batch_size=2000,
            num_collocation_points=2000,
            num_boundary_points=500,
            num_initial_points=500,
            early_stopping={"enabled": False},
        )
        if warm and state is not None:
            trainer.model.load_state_dict(state)
        out = trainer.train_steps(num_steps=steps, resample_every=5)
        e, size = squares(pde, trainer.model, name)
        row = dict(
            window=k,
            t=(edges[k], edges[k + 1]),
            seconds=time.perf_counter() - start,
            loss=float(out["loss"][-1]),
            error=(e / size).sqrt().tolist(),
            squares=(e.tolist(), size.tolist()),
        )
        text = (
            f"{name} window {k:2d} t {edges[k]:7.2f}-{edges[k + 1]:7.2f} {row['seconds']:7.1f}s "
            f"loss {row['loss']:.2e} error " + " ".join(f"{v:.2e}" for v in row["error"])
        )
        if fit:
            measured = error_fit(pde, trainer.model)
            row.update(measured=measured.relative_error, left=measured.left, trusted=measured.trusted)  # fmt: skip
            text += f" | measured {measured.relative_error:.2e} left {measured.left:.1e} trusted {measured.trusted}"  # fmt: skip
        say(text, flush=True)
        rows.append(row)
        models.append(trainer.model)
        state = {key: value.clone() for key, value in trainer.model.state_dict().items()}
        initial = Spline(at_time(trainer.model, edges[k + 1]), *pde.domain[0])
    return Marched(edges, models), rows


def main():
    name, windows, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    warm, fit = "warm" in sys.argv[4:], "nofit" not in sys.argv[4:]
    seed = next((int(a) for a in sys.argv[4:] if a.isdigit()), 0)
    t_lo, t_hi = problems.PROBLEMS[name]().time_domain
    edges = torch.linspace(t_lo, t_hi, windows + 1).tolist()
    _, rows = march(name, edges, steps, warm=warm, fit=fit, seed=seed)
    top = torch.tensor([row["squares"][0] for row in rows]).sum(0)
    bottom = torch.tensor([row["squares"][1] for row in rows]).sum(0)
    total = (top / bottom).sqrt().tolist()
    print(f"{name} march {windows} x {steps}{' warm' if warm else ''}: error " + " ".join(f"{v:.2e}" for v in total), flush=True)  # fmt: skip
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    tag = f"march_{name}_{windows}_{steps}{'_warm' if warm else ''}_{seed}"
    (out_dir / f"{tag}.json").write_text(json.dumps(dict(problem=name, windows=windows, steps=steps, warm=warm, seed=seed, rows=rows, error=total)))  # fmt: skip


if __name__ == "__main__":
    main()
