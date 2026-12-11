"""D13: does ``error_fit`` measure the error of models the package did not train?

usage: python run.py CASE [SEED]

CASE is one of ``CASES`` below. Every model is a plain ``torch.nn.Module`` of ``common.py``
or ``problems.py``, trained by the loops of ``common.py`` (Adam, float32) or not trained at
all (a grid of finite differences). Training is stopped the first time the true error falls
under each target of ``common.TARGETS``; each stop is measured

- ``default``: ``error_fit(pde, model)`` with no argument changed, the model as it is;
- ``float64``: the same weights copied to float64 (``copy.deepcopy(model).double()``), the
  only variation run everywhere;
- ``error_map`` (inside the ``default`` row) where it applies: one space dimension and time.

Writes ``results/CASE_SEED.json``: a list of rows, one per measurement.
"""

from __future__ import annotations

import copy
import sys
import time

import torch

torch.set_num_threads(1)

from common import (  # noqa: E402
    MLP,
    RESULTS,
    Snapshots,
    bounds_of,
    exact_of,
    line,
    measure,
    save,
    train_data,
    train_pinn,
)
from problems import (  # noqa: E402
    PROBLEMS,
    WRONG,
    GridModel,
    burgers_reference,
    burgers_tw_by_lines,
    heat_by_differences,
)

ONE_D = {"heat", "burgers_tw", "burgers_shock", "cubic"}  # error_map applies


def truth_of(name: str):
    pde = PROBLEMS[name]()
    return exact_of(pde, burgers_reference if name == "burgers_shock" else None)


def log(text: str) -> None:
    print(text, flush=True)


def keep_states(name: str, snapshots: Snapshots, meta: dict) -> None:
    """The kept states on disk, for the variations of ``vary.py``."""
    folder = RESULTS / "states"
    folder.mkdir(exist_ok=True)
    file = (
        folder
        / f"{meta['label'].replace(' ', '_').replace('%', 'pct').replace('=', '')}_{meta['seed']}.pt"
    )
    torch.save(dict(problem=name, meta=meta, network=meta["network"], kept=snapshots.kept), file)


def measure_all(name: str, model: torch.nn.Module, snapshots: Snapshots, meta: dict, rows: list, float64: bool = True) -> None:  # fmt: skip
    """Every kept state against the right problem ``name``: the default, then the float64 copy."""
    truth = truth_of(name)
    keep_states(name, snapshots, meta)
    for kept in snapshots.kept:
        model.load_state_dict(kept["state"])
        variations = [("default", model)]
        if float64 and next(model.parameters()).dtype != torch.float64:
            variations.append(("float64", copy.deepcopy(model).double()))
        for variation, measured in variations:
            record = measure(PROBLEMS[name](), measured, truth, with_map=name in ONE_D and variation == "default")  # fmt: skip
            record.update(meta, problem=name, step=kept["step"], target=kept["target"], variation=variation)  # fmt: skip
            rows.append(record)
            log(f"{meta['label']:34s} step {kept['step']:6d} {variation:8s} {line(record)}")


def data_only(name: str, seed: int, rows: list, steps: int = 30_000, case: str = "1", label: str | None = None, targets=None, float64: bool = True, states_only: bool = False, **network) -> None:  # fmt: skip
    """A network fitted to samples of the exact solution: no physics in its loss."""
    pde = PROBLEMS[name]()
    truth, bounds = truth_of(name), bounds_of(pde)
    torch.manual_seed(seed)
    model = MLP(bounds, seed=seed, **network)
    snapshots = Snapshots(model, truth, bounds, **({"targets": targets} if targets else {}))
    start = time.perf_counter()
    train_data(model, truth, bounds, steps, snapshots, seed=seed, every=10 if targets else 50, log=log)  # fmt: skip
    architecture = " ".join(f"{k}={v}" for k, v in network.items()) or "3x64 tanh"
    meta = dict(case=case, label=label or f"data-only {name}", training="Adam float32 on 10,000 exact samples", architecture=architecture, seed=seed, network=network)  # fmt: skip
    log(f"{meta['label']}: trained {snapshots.curve[-1][0]} steps in {time.perf_counter() - start:.0f}s, error {snapshots.curve[-1][1]:.2e}")  # fmt: skip
    if states_only:  # the same training as before, kept for vary.py; nothing measured twice
        keep_states(name, snapshots, meta)
        log("  stops: " + ", ".join(f"{k['step']}: {k['error']:.4e}" for k in snapshots.kept))
        return
    measure_all(name, model, snapshots, meta, rows, float64=float64)


def pinn(name: str, seed: int, rows: list, steps: int, case: str, label: str, trained_on=None, targets=None, **network) -> None:  # fmt: skip
    """A network trained on the loss of ``trained_on`` (the right problem when ``None``)."""
    pde = PROBLEMS[name]()
    truth, bounds = truth_of(name), bounds_of(pde)
    torch.manual_seed(seed)
    model = MLP(bounds, seed=seed, **network)
    snapshots = Snapshots(model, truth, bounds, **({"targets": targets} if targets else {}))
    start = time.perf_counter()
    train_pinn(model, trained_on if trained_on is not None else pde, steps, snapshots, log=log)
    architecture = " ".join(f"{k}={v}" for k, v in network.items()) or "3x64 tanh"
    meta = dict(case=case, label=label, training="Adam float32 on the PINN loss, 2,000 points", architecture=architecture, seed=seed, network=network)  # fmt: skip
    log(f"{label}: trained {snapshots.curve[-1][0]} steps in {time.perf_counter() - start:.0f}s, error {snapshots.curve[-1][1]:.2e}")  # fmt: skip
    measure_all(name, model, snapshots, meta, rows)


# ------------------------------------------------------------------ the cases
def case1(seed: int, rows: list) -> None:
    data_only("heat", seed, rows)
    data_only("burgers_tw", seed, rows)
    data_only("cubic", seed, rows)
    data_only("burgers_shock", seed, rows, steps=40_000, width=64, depth=4)


def case2(seed: int, rows: list) -> None:
    for name, steps in (("heat", 12_000), ("burgers_tw", 15_000)):
        for factor, text in ((1.1, "10 %"), (1.01, "1 %"), (1.001, "0.1 %")):
            # 10 % off: every stop on the way; the smaller offsets: the late stops only
            targets = None if factor == 1.1 else (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
            pinn(name, seed, rows, steps, "2", f"wrong physics {name} {text} off", trained_on=WRONG[name](factor), targets=targets)  # fmt: skip


def case3(seed: int, rows: list) -> None:
    for name, steps in (("burgers_tw", 6000), ("cubic", 6000), ("sine_gordon", 6000)):
        pinn(name, seed, rows, steps, "3", f"4x128 PINN {name}", width=128, depth=4)


def case4(seed: int, rows: list) -> None:
    for name in ("poisson", "heat_2d"):
        data_only(name, seed, rows, steps=20_000, case="4", label=f"2-D data-only {name}")
        pinn(name, seed, rows, 8000, "4", f"2-D PINN {name}")


ARCHITECTURES = {
    "fourier s=2": dict(fourier=64, fourier_scale=2.0),
    "fourier s=10": dict(fourier=64, fourier_scale=10.0),
    "sin w=3": dict(activation="sin", omega=3.0),
    "sin w=30": dict(activation="sin", omega=30.0),
    "gelu": dict(activation="gelu"),
    "relu": dict(activation="relu"),
}


def case5(seed: int, rows: list) -> None:
    for key, network in ARCHITECTURES.items():
        for name in ("heat", "burgers_tw"):
            data_only(name, seed, rows, steps=20_000, case="5", label=f"{key} data-only {name}", **network)  # fmt: skip
    pinn("cubic", seed, rows, 8000, "5", "sin w=3 PINN cubic", activation="sin", omega=3.0)
    pinn("burgers_tw", seed, rows, 8000, "5", "fourier s=2 PINN burgers_tw", fourier=64, fourier_scale=2.0)  # fmt: skip


def case6(seed: int, rows: list) -> None:
    """Not a network: finite differences on a coarse grid, as a spline through the nodes."""
    solvers = {"heat": heat_by_differences, "burgers_tw": burgers_tw_by_lines}
    for name, cells in (("heat", (8, 16, 32, 64)), ("burgers_tw", (32, 64, 128))):
        truth = truth_of(name)
        for n in cells:
            values = solvers[name](n)
            for kind in ("cubic", "linear"):
                model = GridModel(values, bounds_of(PROBLEMS[name]()), kind)
                record = measure(PROBLEMS[name](), model, truth, with_map=True)
                label = f"grid {name} n={n} {kind}"
                record.update(case="6", label=label, problem=name, step=n, target=None, variation="default", training="finite differences, no training", architecture=f"{kind} B-spline interpolant, float64", seed=seed)  # fmt: skip
                rows.append(record)
                log(f"{label:34s} {line(record)}")


#: Where a first-order estimate breaks: stops every sixth of a decade or so from 0.3 to 0.02.
SWEEP = (3e-1, 2e-1, 1.5e-1, 1e-1, 7e-2, 5e-2, 3e-2, 2e-2)


def sweep(seed: int, rows: list) -> None:
    """Data-only networks on the three nonlinear problems, stopped at large errors.

    Default ``error_fit`` only. The training ends at the last target, so the rows are the
    large errors alone; the case is named ``sweep`` and is not one of the five of the rule.
    """
    for name, network in (("cubic", {}), ("burgers_tw", {}), ("burgers_shock", dict(width=64, depth=4))):  # fmt: skip
        data_only(name, seed, rows, steps=20_000, case="sweep", label=f"sweep {name}", targets=SWEEP, float64=False, **network)  # fmt: skip


def states1(seed: int, rows: list) -> None:
    """Case 1's trainings again, for their states only (case 1 ran before states were kept).

    Same seeds, same loop, one thread: the same networks. The stops' errors are printed so
    that they can be held against the rows of ``case1_SEED.json``.
    """
    data_only("heat", seed, rows, states_only=True)
    data_only("burgers_tw", seed, rows, states_only=True)
    data_only("cubic", seed, rows, states_only=True)
    data_only("burgers_shock", seed, rows, steps=40_000, width=64, depth=4, states_only=True)


CASES = {"states1": states1, "sweep": sweep, "case1": case1, "case2": case2, "case3": case3, "case4": case4, "case5": case5, "case6": case6}  # fmt: skip


def main() -> None:
    case = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows: list = []
    start = time.perf_counter()
    try:
        CASES[case](seed, rows)
    finally:
        path = save(f"{case}_{seed}", dict(case=case, seed=seed, rows=rows))
        log(f"{case} seed {seed}: {len(rows)} rows in {time.perf_counter() - start:.0f}s -> {path}")


if __name__ == "__main__":
    main()
