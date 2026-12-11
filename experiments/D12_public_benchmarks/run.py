"""D12: one run of one of the package's training methods on a public benchmark problem.

usage: python run.py PROBLEM METHOD NET SEED [STEPS]

PROBLEM is a key of ``problems.PROBLEMS``. NET is ``3x32`` or ``4x64`` (depth x width, tanh,
no layer normalization). METHOD is one of

    lm                    Levenberg-Marquardt on 2,000 points, redrawn every 5 steps
    lm+solved             with the last layer solved (60 warm steps; none on a linear equation)
    filter                the Kalman filter on 48 + 4 + 8 rows a batch
    ...@built_in          any of them with the initial line (and Dirichlet sides in 1-D) built in
    lm~rad                lm on points drawn from the residual (``residual_based``, the
                          sampler the docs recommend for sharp features)
    lm^8                  lm marching in time as ``PDETrainer.train_windows`` does: STEPS / 8
                          steps on [0, T/8], then on [0, 2T/8], ..., then on the whole domain
    adam_lbfgs            Adam (1e-3, no weight decay, no clipping, float64), then L-BFGS

STEPS defaults to 1,000 (lm), 6,000 (filter), 10,000 + 500 (adam_lbfgs; one L-BFGS step is
up to 20 iterations). Every option not named here is the package's default: the loss weights
(residual 15, boundary 20, initial 10), the damping rule, the filter's memory and cap.
``normalize=True`` everywhere.

At each reading it prints the relative L2 error on the problem's published test grid,

    error = ||u_net - u_ref||_2 / ||u_ref||_2,

and writes ``results/PROBLEM_METHOD_NET_SEED.json`` with the whole curve.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
warnings.simplefilter("ignore")

sys.path.insert(0, str(Path(__file__).parent))
import problems  # noqa: E402

POINTS = dict(batch_size=2000, num_collocation_points=2000, num_boundary_points=500, num_initial_points=500)  # fmt: skip
STREAM = dict(batch_size=48, num_collocation_points=48, num_boundary_points=4, num_initial_points=8)  # fmt: skip
DEFAULT_STEPS = {"lm": 1000, "filter": 6000, "adam_lbfgs": 10000}
LBFGS_STEPS = 500


def error_on_grid(model, points: np.ndarray, reference: np.ndarray) -> float:
    """The relative L2 error of ``model`` on the test grid, in float64."""
    dtype = next(model.parameters()).dtype
    model.eval()
    with torch.no_grad():
        u = model(torch.as_tensor(points, dtype=dtype))[:, 0].double().numpy()
    model.train()
    return float(np.linalg.norm(u - reference) / np.linalg.norm(reference))


def main() -> None:
    name, method, net, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    base, _, conditions = method.partition("@")
    base, _, windows = base.partition("^")
    base, _, sampler = base.partition("~")
    optimizer, _, last = base.partition("+")
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else DEFAULT_STEPS[optimizer]
    depth, width = (int(v) for v in net.split("x"))
    spec = problems.PROBLEMS[name]
    torch.manual_seed(seed)
    pde = spec["pde"]()
    points, reference = spec["grid"]()
    options: dict = dict(
        model={"hidden_dims": [width] * depth, "layer_norm": False},
        normalize=True,
        conditions=conditions or "loss",
        early_stopping={"enabled": False},
    )
    if sampler == "rad":
        options["collocation_distribution"] = "residual_based"
    if optimizer == "lm":
        options.update(optimizer="lm", **POINTS)
        if last:
            options["lm"] = {"last_layer": "solved", **({"warm_steps": 0} if spec["linear"] else {})}  # fmt: skip
        every, extra = 50, {"resample_every": 5}
    elif optimizer == "filter":
        options.update(optimizer="filter", **STREAM)
        every, extra = 250, {}
    else:
        options.update(optimizer="adam", learning_rate=1e-3, weight_decay=0.0, gradient_clipping=0.0, precision="float64", **POINTS)  # fmt: skip
        every, extra = 1000, {}
    trainer = pde.build_trainer("feedforward", **options)
    weights = sum(p.numel() for p in trainer.model.parameters())
    tag = f"{name} {method} {net} seed {seed}"
    print(f"{tag}: {weights} weights, built in: {getattr(trainer.model, 'built_in', None)}", flush=True)  # fmt: skip

    curve: list = []
    done, clock = 0, 0.0

    def phase(total: int, every: int, label: str, **extra) -> None:
        nonlocal done, clock
        target = done + total
        while done < target:
            chunk = min(every, target - done)
            out = trainer.train_steps(num_steps=chunk, **extra)
            done += chunk
            clock += float(out["train_time_s"])
            e = error_on_grid(trainer.model, points, reference)
            curve.append((done, clock, float(out["loss"][-1]), e))
            print(f"{tag} {label} step {done:6d} {clock:7.1f}s loss {curve[-1][2]:.2e} error {e:.3e}", flush=True)  # fmt: skip
            if not np.isfinite(e):
                break

    started = time.perf_counter()
    if windows:  # the loop of PDETrainer.train_windows, with a reading of the error inside
        t0, t1 = (float(v) for v in pde.time_domain)
        try:
            for j in range(1, int(windows) + 1):
                pde.time_cutoff = t0 + (t1 - t0) * j / int(windows)
                phase(steps // int(windows), every, f"{optimizer} to t={pde.time_cutoff:.3f}", **extra)  # fmt: skip
        finally:
            pde.time_cutoff = None
    else:
        phase(steps, every, optimizer if optimizer != "adam_lbfgs" else "adam", **extra)
    if optimizer == "adam_lbfgs":
        trainer._switch_to_lbfgs()
        for group in trainer.optimizer.param_groups:
            group["lr"] = 1.0
        phase(LBFGS_STEPS, 50, "lbfgs", resample_every=100)
    quarters = None  # the error on each quarter of the time span: where a failed run goes wrong
    t = points[:, -1]
    if t.max() > t.min():
        edges = np.linspace(t.min(), t.max(), 5)
        quarters = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            mask = (t >= lo) & (t <= hi)
            quarters.append(error_on_grid(trainer.model, points[mask], reference[mask]))
        print(f"{tag}: error by quarter of the time span " + " ".join(f"{q:.2e}" for q in quarters), flush=True)  # fmt: skip
    record = dict(
        problem=name, method=method, net=net, seed=seed, weights=weights, steps=done, error_by_quarter=quarters,
        train_time_s=clock, wall_time_s=time.perf_counter() - started, curve=curve,
        final_error=curve[-1][3], best_error=min(c[3] for c in curve),
        retried=getattr(trainer.optimizer, "retried", None), rejected=getattr(trainer.optimizer, "rejected", None),
        machine="Apple M4, one thread, machine shared with other jobs",
    )  # fmt: skip
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    file = f"{name}_{method.replace('@', '_').replace('+', '_').replace('~', '_').replace('^', '_w')}_{net}_{seed}.json"
    (out_dir / file).write_text(json.dumps(record))
    print(f"{tag}: final error {record['final_error']:.3e} (best reading {record['best_error']:.3e}) in {clock:.0f}s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
