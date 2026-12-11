"""D13: what float32 does to the solve of ``error_fit``, and whether ``moved`` survives it.

usage: python probe.py spectrum STATES STEP      the singular values of J, float32 and float64
       python probe.py kdv [SEED]                the soliton, where ``moved`` is the check

``spectrum``: for one kept state, the rows ``J`` of the first fit at each scale, in the
model's own dtype and for its float64 copy. Printed per scale: how many singular values of
the column-scaled ``J`` lie under 1e-7, in the window [1e-10, 1e-9) that ``moved`` tests,
and under 1e-10, all relative to the largest; and the noise of the float32 residual,
``|r32 - r64| / |r64|``, on the same points.

``kdv``: the catalog's ``kdv_soliton``, whose place costs little residual (the docs: ``left``
0.075, measured 2.1 times the true error, refused only by ``moved``). A network is fitted to
the exact solution displaced by a small shift, in float32, and measured as handed over and
as a float64 copy. Writes ``results/extra_kdv_SEED.json``.
"""

from __future__ import annotations

import copy
import importlib
import sys

import torch

torch.set_num_threads(1)

from common import (  # noqa: E402
    MLP,
    Snapshots,
    bounds_of,
    exact_of,
    line,
    measure,
    save,
    train_data,
)
from problems import PROBLEMS  # noqa: E402

from pinnrl.pdes.catalog import from_catalog  # noqa: E402

module = importlib.import_module("pinnrl.analysis.error_fit")


def rows_of(pde, model, scale: float, features: int = 800, n_points: int = 3000):
    """``r`` and ``J`` of the first fit at ``scale``, as ``error_fit`` builds them (draw 1)."""
    first = next(model.parameters())
    dtype = first.dtype
    bounds = [*pde.domain, tuple(float(v) for v in pde.time_domain)]
    low = torch.tensor([float(lo) for lo, _ in bounds], dtype=dtype)
    high = torch.tensor([float(hi) for _, hi in bounds], dtype=dtype)
    span = torch.where(high > low, high - low, torch.ones_like(low))
    index = {1.0: 0, 2.0: 1, 4.0: 2}[scale]  # error_fit seeds the features by the scale's place
    corrected = module._Corrected(model, low, span, 1, features, scale, index, None)
    return module._rows(pde, corrected, n_points, draw=1)


def spectrum(path: str, step: int) -> None:
    kept = torch.load(path, weights_only=False)
    name, meta = kept["problem"], kept["meta"]
    model = MLP(bounds_of(PROBLEMS[name]()), seed=meta["seed"], **kept["network"])
    state = next(s for s in kept["kept"] if s["step"] == step)
    model.load_state_dict(state["state"])
    print(f"{meta['label']} seed {meta['seed']} step {step}, true error {state['error']:.2e}")
    for scale in (1.0, 2.0, 4.0):
        found = {}
        for label, measured in (("float32", model), ("float64", copy.deepcopy(model).double())):
            r, J = rows_of(PROBLEMS[name](), measured, scale)
            values = torch.linalg.svdvals(J / J.norm(dim=0).clamp_min(1e-300))
            relative = values / values[0]
            found[label] = (r, relative)
            print(
                f"  scale {scale:g} {label}: {values.numel()} singular values; under 1e-7: {int((relative < 1e-7).sum())}; "
                f"in [1e-10, 1e-9): {int(((relative >= 1e-10) & (relative < 1e-9)).sum())}; under 1e-10: {int((relative < 1e-10).sum())}; "
                f"smallest {float(relative[-1]):.1e}"
            )
        r32, r64 = found["float32"][0], found["float64"][0]
        print(f"  scale {scale:g}: float32 noise in the rows |r32 - r64| / |r64| = {float((r32 - r64).norm() / r64.norm()):.1e}")  # fmt: skip


def kdv(seed: int) -> None:
    """A soliton out of place: the error the residual hardly sees."""
    rows = []
    pde = from_catalog("kdv_soliton")
    truth, bounds = exact_of(pde), bounds_of(pde)
    for shift in (0.3, 0.1, 0.03):

        def displaced(points, shift=shift):  # the exact soliton, late by ``shift`` in x
            moved_points = points.clone()
            moved_points[:, 0] = moved_points[:, 0] - shift
            return truth(moved_points)

        torch.manual_seed(seed)
        model = MLP(bounds, seed=seed, width=64, depth=3)
        # A target no error is under: the loop stops at an empty list of targets, so an
        # empty one would end the training at its first step.
        snapshots = Snapshots(model, displaced, bounds, targets=(0.0,))
        train_data(model, displaced, bounds, 20_000, snapshots, seed=seed, log=lambda text: None)
        print(f"  shift {shift:g}: fitted {snapshots.curve[-1][0]} steps, misfit to the displaced soliton {snapshots.curve[-1][1]:.2e}", flush=True)  # fmt: skip
        for variation, measured in (("default", model), ("float64", copy.deepcopy(model).double())):  # fmt: skip
            record = measure(from_catalog("kdv_soliton"), measured, truth)
            label = f"kdv soliton shifted {shift:g}"
            record.update(case="extra", label=label, problem="kdv_soliton", step=20_000, target=None, variation=variation, seed=seed, training="Adam float32 on samples of the soliton displaced in x", architecture="3x64 tanh")  # fmt: skip
            rows.append(record)
            print(f"{label:34s} {variation:8s} {line(record)}", flush=True)
    save(f"extra_kdv_{seed}", dict(case="extra", seed=seed, rows=rows))


if __name__ == "__main__":
    if sys.argv[1] == "spectrum":
        spectrum(sys.argv[2], int(sys.argv[3]))
    else:
        kdv(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
