"""D11: the package's optimizers on the three problems of ``problems.py``.

usage: uv run python run.py PROBLEM METHOD STEPS [EVERY] [SEED]

METHOD is one of

    adam            Adam, the package's defaults for the 3 x 32 network
    lm              Levenberg-Marquardt on 2,000 points
    lm+solved       with the last layer solved (60 warm steps)
    filter          the Kalman filter on 48 + 16 rows a batch
    ...@built_in    any of them with the initial line (and Dirichlet sides) built in

Every run uses a network of 3 x 32 without layer normalization and ``normalize=True``
(inputs to [-1, 1], outputs in the problem's scales). At each reading it prints, per field,

    error_k = rms(u_k - reference_k) / rms(reference_k - its value at rest)

on 4,096 points, and at the end the error measured without the reference
(``pinnrl.analysis.error_fit``). Writes ``results/PROBLEM_METHOD_SEED.json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import problems  # noqa: E402

from pinnrl.analysis import error_fit  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

REST = {
    "nagumo": [0.0],
    "fitzhugh_nagumo": [0.0, 0.0],
    "hodgkin_huxley": [problems.HH["rest"], *problems.hh_rest().values()],
}


def errors(pde, model, name, n=4096):
    """Per field, the error against the reference over the field's departure from rest."""
    generator = torch.Generator().manual_seed(11)
    (x_lo, x_hi), (t_lo, t_hi) = pde.domain[0], pde.time_domain
    x = x_lo + (x_hi - x_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    t = t_lo + (t_hi - t_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        u = model(torch.cat([x, t], dim=1).to(dtype)).double()
    reference = pde.exact_solution(x, t).double()
    rest = torch.tensor(REST[name], dtype=torch.float64)
    size = (reference - rest).pow(2).mean(0).sqrt()
    return ((u - reference).pow(2).mean(0).sqrt() / size).tolist()


def main():
    name, method, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    every = int(sys.argv[4]) if len(sys.argv) > 4 else max(steps // 10, 1)
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    optimizer, _, conditions = method.partition("@")
    optimizer, _, last = optimizer.partition("+")
    torch.manual_seed(seed)
    pde = problems.PROBLEMS[name]()
    options: dict = dict(
        model={"hidden_dims": [32, 32, 32], "layer_norm": False},
        normalize=True,
        conditions=conditions or "loss",
        early_stopping={"enabled": False},
    )
    if optimizer == "lm":
        options.update(optimizer="lm", batch_size=2000, num_collocation_points=2000, num_boundary_points=500, num_initial_points=500)  # fmt: skip
        if last:
            options["lm"] = {"last_layer": "solved"}
    elif optimizer == "filter":
        options.update(optimizer="filter", batch_size=48, num_collocation_points=48, num_boundary_points=4, num_initial_points=8)  # fmt: skip
    else:
        options.update(batch_size=2000, num_collocation_points=2000, num_boundary_points=500, num_initial_points=500, precision="float64")  # fmt: skip
    trainer = pde.build_trainer("feedforward", **options)
    curve, done, start = [], 0, time.perf_counter()
    while done < steps:
        chunk = min(every, steps - done)
        out = trainer.train_steps(num_steps=chunk, **({"resample_every": 5} if optimizer == "lm" else {}))  # fmt: skip
        done += chunk
        e = errors(pde, trainer.model, name)
        curve.append((done, time.perf_counter() - start, float(out["loss"][-1]), e))
        print(
            f"{name} {method} step {done:6d} {curve[-1][1]:7.1f}s loss {curve[-1][2]:.2e} error "
            + " ".join(f"{v:.2e}" for v in e),
            flush=True,
        )
    fit = error_fit(pde, trainer.model)
    print(f"{name} {method} error_fit: measured {fit.relative_error:.2e} left {fit.left:.1e} trusted {fit.trusted}", flush=True)  # fmt: skip
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    record = dict(problem=name, method=method, seed=seed, curve=curve, fit=dict(relative_error=fit.relative_error, left=fit.left, trusted=fit.trusted, tried=fit.tried))  # fmt: skip
    (out_dir / f"{name}_{method.replace('@', '_').replace('+', '_')}_{seed}.json").write_text(json.dumps(record))  # fmt: skip


if __name__ == "__main__":
    main()
