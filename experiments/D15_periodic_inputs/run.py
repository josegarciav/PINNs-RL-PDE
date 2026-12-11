"""D15: what do periodic sides built into the network's inputs buy?

usage:
    python run.py train SEED [KEY ...]      the catalog problems, every setting
    python run.py public KEY SETTING        one public problem of D12, seed 0
    python run.py table                     every problem and setting

A periodic side in the loss holds as well as its weight makes it. Built in, the network takes
the cosine and the sine of the coordinate in place of the coordinate (Dong and Ni, 2021,
J. Comput. Phys. 435), so ``u`` and every derivative agree on the two faces whatever the
weights are. ``build_trainer(conditions="built_in")`` now does this for a problem whose
fields all have periodic sides; until this experiment it built in the initial line only.

Protocol, written before any of these runs was made
- The four catalog problems with periodic sides and an exact solution:
  ``advection_diffusion``, ``convection``, ``shallow_water_linear`` (two fields) and
  ``stokes_2d`` (two space dimensions, three fields).
- ``pde.build_trainer(optimizer="lm")`` as packaged (3 x 32 ``tanh``, 2,000 + 500 + 500
  points), 50 steps, new points every 5, seeds 0, 1 and 2.
- Four settings, a 2 x 2:
    loss       ``conditions="loss"``: everything is a term of the loss (the default)
    periodic   ``conditions="loss"`` and periodic inputs: the sides hold, the start is a term
    initial    ``conditions="built_in"`` without periodic inputs: the start holds, the sides
               are terms (what ``built_in`` did on these problems before)
    both       ``conditions="built_in"``: the start and the sides hold (what it does now)
- The error is ``pde.validate(model)["l2_error"]``, relative L2 against the exact solution.
- Public problems, from D12, with its 3 x 32 network, its points, ``normalize=True`` and its
  step counts, seed 0, the same four settings: ``allen_cahn`` (700 steps), ``convection40``
  (300) and ``reaction`` (400). The error is on the problem's published test grid.
- Reported: every problem and every setting, the median over the seeds and its ratio to
  ``loss``. A run that raises is reported as raised. Nothing is left out.

What it decides
- No default: ``conditions="loss"`` stays. The table is what the docs say next to
  ``conditions="built_in"`` for a periodic problem, good or bad.

Seen before this was written: the periodic heat problem of Getting started, seed 0, 30 steps:
3.9e-03 with ``loss`` and 3.1e-05 with ``both``. It is not one of the problems above. And
seed 99 of ``advection_diffusion``, every setting, to see that the script runs.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

from pinnrl.pdes.catalog import from_catalog

warnings.simplefilter("ignore")
torch.set_num_threads(1)

HERE = Path(__file__).parent
ROWS = HERE / "results" / "rows"
KEYS = ("advection_diffusion", "convection", "shallow_water_linear", "stokes_2d")
PUBLIC = {"allen_cahn": 700, "convection40": 300, "reaction": 400}
SETTINGS = ("loss", "periodic", "initial", "both")
SEEDS = (0, 1, 2)
STEPS = 50


def options(pde, setting: str) -> dict:
    """``build_trainer`` arguments of one setting."""
    if setting == "loss":
        return {"conditions": "loss"}
    if setting == "periodic":
        return {"conditions": "loss", "model": {"periodic": pde.periodic_inputs()}}
    if setting == "initial":
        return {"conditions": "built_in", "model": {"periodic": None}}
    return {"conditions": "built_in"}


def record(path: Path, row: dict, make) -> None:
    start = time.time()
    try:
        row["error"] = float(make())
    except Exception as problem:
        row["error"] = None
        row["raised"] = f"{type(problem).__name__}: {problem}"[:300]
    row["seconds"] = time.time() - start
    path.write_text(json.dumps(row))
    shown = "raised" if row["error"] is None else f"error {row['error']:.2e}"
    print(f"{row['key']:22s} seed {row['seed']} {row['setting']:8s} {shown} "
          f"{row['seconds']:.0f}s {row.get('raised', '')}", flush=True)  # fmt: skip


def train(seed: int, keys: list[str]) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for key in keys:
        for setting in SETTINGS:
            path = ROWS / f"{key}_s{seed}_{setting}.json"
            if path.exists():
                continue

            def make(key=key, setting=setting) -> float:
                torch.manual_seed(seed)
                pde = from_catalog(key)
                trainer = pde.build_trainer(optimizer="lm", **options(pde, setting))
                trainer.train_steps(num_steps=STEPS, resample_every=5)
                return pde.validate(trainer.model)["l2_error"]

            record(path, {"key": key, "seed": seed, "setting": setting, "steps": STEPS}, make)


def public(key: str, setting: str) -> None:
    """One public problem as D12 runs it (``run.py KEY lm 3x32 0 STEPS``), in one setting."""
    d12 = HERE.parent / "D12_public_benchmarks"
    sys.path.insert(0, str(d12))
    import problems  # the problems and their test grids

    spec = importlib.util.spec_from_file_location("d12_run", d12 / "run.py")
    assert spec is not None and spec.loader is not None
    d12_run = importlib.util.module_from_spec(spec)  # D12's run.py: this file is ``run`` too
    spec.loader.exec_module(d12_run)
    POINTS, error_on_grid = d12_run.POINTS, d12_run.error_on_grid

    ROWS.mkdir(parents=True, exist_ok=True)
    path = ROWS / f"{key}_s0_{setting}.json"
    if path.exists():
        return
    steps = PUBLIC[key]

    def make() -> float:
        torch.manual_seed(0)
        spec = problems.PROBLEMS[key]
        pde = spec["pde"]()
        points, reference = spec["grid"]()
        chosen = options(pde, setting)
        model = {"hidden_dims": [32] * 3, "layer_norm": False, **chosen.pop("model", {})}
        trainer = pde.build_trainer(
            "feedforward",
            model=model,
            normalize=True,
            optimizer="lm",
            early_stopping={"enabled": False},
            **POINTS,
            **chosen,
        )
        trainer.train_steps(num_steps=steps, resample_every=5)
        return error_on_grid(trainer.model, points, reference)

    record(path, {"key": key, "seed": 0, "setting": setting, "steps": steps}, make)


def table() -> None:
    rows = [json.loads(path.read_text()) for path in sorted(ROWS.glob("*.json"))]
    rows = [row for row in rows if row["seed"] in SEEDS]
    print(f"{'problem':22s} {'seeds':>5s} " + " ".join(f"{s:>10s}" for s in SETTINGS)
          + "   ratio to loss: " + ", ".join(SETTINGS[1:]))  # fmt: skip
    for key in [*KEYS, *PUBLIC]:
        medians, count = {}, 0
        for setting in SETTINGS:
            errors = [
                row["error"] if row["error"] is not None else float("inf")
                for row in rows
                if row["key"] == key and row["setting"] == setting
            ]
            count = max(count, len(errors))
            medians[setting] = statistics.median(errors) if errors else None
        if not count:
            continue
        cells = " ".join(
            f"{'-':>10s}" if medians[s] is None else f"{medians[s]:10.2e}" for s in SETTINGS
        )
        base = medians["loss"]
        ratios = ", ".join(
            "-" if medians[s] is None or not base else f"{medians[s] / base:.3g}"
            for s in SETTINGS[1:]
        )
        print(f"{key:22s} {count:5d} {cells}   {ratios}")
    for row in rows:
        if "raised" in row:
            print(f"raised: {row['key']} seed {row['seed']} {row['setting']}: {row['raised']}")
    wanted = len(KEYS) * len(SEEDS) * len(SETTINGS) + len(PUBLIC) * len(SETTINGS)
    print(f"\nrows {len(rows)} of {wanted}")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "train":
        train(int(sys.argv[2]), sys.argv[3:] or list(KEYS))
    elif len(sys.argv) == 4 and sys.argv[1] == "public":
        public(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
