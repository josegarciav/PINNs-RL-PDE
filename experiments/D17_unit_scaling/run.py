"""D17: should a process unit's network form be scaled by default (``normalize=True``)?

usage:
    python run.py train SEED [UNIT ...]   every optimizer, scaled and not, on every unit (or those named)
    python run.py table                   the result and the rule's verdict
    python run.py addendum SEED           the counter-current dryer again, after item 17's fix
    python run.py addendum-table          the addendum's result and the same rule's verdict

Found by the contract tests (2026-12-13, roadmap first hour, item 14): the forms of
``pinnrl.process`` are in physical units, kelvin next to a mass ratio. In a short run of a
2 x 16 network without ``normalize=True`` the loss ended above the untrained network's on 3
of the 20 unit-and-optimizer pairs and did not move on 1, on seed 0; with it the loss fell on
all 20. A loss is not the measure here: ``normalize=True`` also divides each term by its
field's scale, so each setting would be judged by the loss it trained on. This test judges
by the error against the unit's own classical solution.

Protocol
- Units: every class of ``pinnrl.process`` with a network form: ``CounterCurrentDryer``,
  ``DryingDroplet``, ``FallingFilmEvaporator``, ``SprayDryer``, built without arguments; the
  transients over 60 s, as in the contract tests.
- Optimizers and steps: ``adam`` 2,000, ``lbfgs`` 200, ``lm`` 100, ``filter`` 300 steps of
  ``trainer.train_steps(resample_every=5)``. ``adam_lbfgs`` is left out: ``train_steps``
  does not switch.
- The network: ``feedforward`` 3 x 32 without layer normalization (the packaged network of
  ``lm`` and ``filter``) for every optimizer, so that only the scaling differs; Adam at a
  named rate of 1e-3, so the result does not move with the packaged rate. Points as packaged
  for the optimizer.
- Settings: ``normalize=False`` and ``normalize=True``.
- Seeds 1, 2 and 3 (the contract tests use 0).
- error: for each field, the relative L2 error against the unit's reference on that
  reference's grid (``ReferenceSolution.relative_l2``); the run's error is the geometric mean
  over the fields, at most 10. A run that raises, or whose output is not finite, counts as 10.
- ratio: the scaled run's error over the unscaled run's, same unit, optimizer and seed.

The rule, written before any of these runs was made. For each unit on its own:
1. Scaling becomes the default of that unit's form when the geometric mean of the ratio over
   its 12 runs (4 optimizers x 3 seeds) is at most 0.8, and the ratio is below 1 in at least
   8 of the 12.
2. Otherwise the form keeps ``normalize=False`` as its default, and the docs keep saying to
   pass ``normalize=True``, with this table.

Limit, known beforehand: one small network and short runs; the packaged Adam network
(Fourier features, 1.3 million weights) is not tried.

Addendum, written 2027-01-01 before any of its runs (roadmap first hour, item 17). The
counter-current dryer's losses that were not a number (Adam scaled, L-BFGS raw and scaled) came
from the step compiled per equation, not from the scaling: SymPy wrote the derivative of
``max(X - Xeq, 0)**n``, with ``n`` a parameter, as ``n*b**n/b``, which is 0/0 below ``Xeq``.
Autograd gives 0 there. The rows above are kept as run; the verdict above stands for the
package it measured.
- ``addendum SEED`` trains the counter-current dryer's 24 runs again with the fix, by the same
  protocol, into ``results/rows_after_17/``. ``addendum-table`` judges them by the same rule.
- If the rule passes there, the dryer's form becomes scaled by default, as the other three
  units' forms are. If it does not, the form stays unscaled and item 17 is closed with these
  numbers.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.simplefilter("ignore")
torch.set_num_threads(int(os.environ.get("D17_THREADS", "1")))

from pinnrl.benchmarks.reference import ReferenceSolution  # noqa: E402
from pinnrl.process import (  # noqa: E402
    CounterCurrentDryer,
    DryingDroplet,
    FallingFilmEvaporator,
    SprayDryer,
)

HERE = Path(__file__).parent
ROWS = HERE / "results" / "rows"
ADDENDUM_ROWS = HERE / "results" / "rows_after_17"
HORIZON = 60.0
STEPS = {"adam": 2000, "lbfgs": 200, "lm": 100, "filter": 300}
UNITS = ("CounterCurrentDryer", "DryingDroplet", "FallingFilmEvaporator", "SprayDryer")
SEEDS = (1, 2, 3)
CAP = 10.0
BAR, AT_LEAST = 0.8, 8


def form(unit: str):
    """The unit's network form and ``{field: ReferenceSolution}`` of its classical solution."""
    if unit == "SprayDryer":
        dryer = SprayDryer()
        pde, ref = dryer.custom_pde(), dryer.reference()
        x = np.array([float(pde.domain[0][0]), float(pde.domain[0][1])])
        names = {"X": "X", "T": "T_p", "Y": "Y", "Ta": "T_a"}
        refs = {k: ReferenceSolution(x=x, t=ref.tau, u=np.tile(getattr(ref, a), (2, 1))) for k, a in names.items()}  # fmt: skip
        return pde, refs
    if unit == "DryingDroplet":
        droplet = DryingDroplet()
        return droplet.custom_pde(HORIZON), droplet.reference(HORIZON).as_reference_solutions()
    if unit == "FallingFilmEvaporator":
        evaporator = FallingFilmEvaporator()
        ref = evaporator.reference(HORIZON)
        return evaporator.custom_pde(HORIZON), {"W": ref.W, "X": ref.X}
    if unit == "CounterCurrentDryer":
        dryer = CounterCurrentDryer()
        return dryer.custom_pde(HORIZON), dryer.transient(HORIZON).as_reference_solutions()
    raise ValueError(unit)


def field_errors(model, pde, refs) -> dict[str, float]:
    """Relative L2 error of each field on its reference's grid."""
    out = {}
    for k, name in enumerate(pde.fields):
        sol = refs[name]
        zz, tt = np.meshgrid(sol.x, sol.t, indexing="ij")
        inputs = torch.tensor(np.stack([zz.ravel(), tt.ravel()], 1), dtype=torch.float32)
        with torch.no_grad():
            u = model(inputs)[:, k].double().numpy()
        out[name] = float(sol.relative_l2(u)) if np.isfinite(u).all() else CAP
    return out


def geometric(values) -> float:
    values = [min(max(float(v), 1e-12), CAP) if math.isfinite(v) else CAP for v in values]
    return float(math.exp(sum(math.log(v) for v in values) / len(values)))


def one(unit: str, optimizer: str, seed: int, normalize: bool) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    pde, refs = form(unit)
    named = {"learning_rate": 1e-3} if optimizer == "adam" else {}
    row = {"unit": unit, "optimizer": optimizer, "seed": seed, "normalize": normalize}
    tic = time.perf_counter()
    try:
        trainer = pde.build_trainer(
            "feedforward",
            optimizer=optimizer,
            normalize=normalize,
            model={"hidden_dims": [32, 32, 32], "layer_norm": False},
            early_stopping={"enabled": False},
            **named,
        )
        losses = trainer.train_steps(num_steps=STEPS[optimizer], resample_every=5)["loss"]
        errors = field_errors(trainer.model, pde, refs)
        row.update(errors=errors, error=geometric(errors.values()), loss=float(losses[-1]))
        row["learning_rate"] = float(trainer.config.training.learning_rate)
    except Exception as exc:  # a run that fails counts as learning nothing
        row.update(
            errors={}, error=CAP, loss=float("nan"), failed=f"{type(exc).__name__}: {exc}"[:300]
        )
    row["seconds"] = time.perf_counter() - tic
    return row


def path_of(unit, optimizer, seed, normalize) -> Path:
    return ROWS / f"{unit}_{optimizer}_s{seed}_{'scaled' if normalize else 'raw'}.json"


def train(seed: int, units) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for unit in units:
        for optimizer in STEPS:
            for normalize in (False, True):
                path = path_of(unit, optimizer, seed, normalize)
                if path.exists():
                    continue
                row = one(unit, optimizer, seed, normalize)
                path.write_text(json.dumps(row))
                print(f"{unit:22s} {optimizer:7s} s{seed} {'scaled' if normalize else 'raw   '}"
                      f"  error {row['error']:.2e}  {row['seconds']:.0f} s" + ("  FAILED" if "failed" in row else ""), flush=True)  # fmt: skip


def table(units=UNITS) -> None:
    rows = {p.stem: json.loads(p.read_text()) for p in ROWS.glob("*.json")} if ROWS.exists() else {}
    print(f"{len(rows)} runs of {len(units) * len(STEPS) * len(SEEDS) * 2}")
    for unit in units:
        print(f"\n{unit}")
        print(f"  {'optimizer':8s} {'seed':>4s} {'raw':>9s} {'scaled':>9s} {'ratio':>7s}")
        ratios = []
        for optimizer in STEPS:
            for seed in SEEDS:
                raw = rows.get(path_of(unit, optimizer, seed, False).stem)
                scaled = rows.get(path_of(unit, optimizer, seed, True).stem)
                if raw is None or scaled is None:
                    print(f"  {optimizer:8s} {seed:4d}   -")
                    continue
                ratio = scaled["error"] / raw["error"]
                ratios.append(ratio)
                note = "".join(
                    f"  {k} failed" for k, r in (("raw", raw), ("scaled", scaled)) if "failed" in r
                )
                print(
                    f"  {optimizer:8s} {seed:4d} {raw['error']:9.2e} {scaled['error']:9.2e} {ratio:7.2f}{note}"
                )
        if len(ratios) < len(STEPS) * len(SEEDS):
            print(f"  -> not complete ({len(ratios)} of {len(STEPS) * len(SEEDS)} pairs)")
            continue
        mean, below = geometric(ratios), sum(r < 1 for r in ratios)
        verdict = (
            "scaled by default"
            if mean <= BAR and below >= AT_LEAST
            else "stays unscaled by default"
        )
        print(
            f"  -> geometric mean of the ratio {mean:.2f} (bar {BAR}), below 1 in {below} of {len(ratios)} (at least {AT_LEAST}): {verdict}"
        )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "train":
        train(int(sys.argv[2]), sys.argv[3:] or UNITS)
    elif len(sys.argv) == 2 and sys.argv[1] == "table":
        table()
    elif len(sys.argv) == 3 and sys.argv[1] == "addendum":
        ROWS = ADDENDUM_ROWS
        train(int(sys.argv[2]), ("CounterCurrentDryer",))
    elif len(sys.argv) == 2 and sys.argv[1] == "addendum-table":
        ROWS = ADDENDUM_ROWS
        table(("CounterCurrentDryer",))
    else:
        print(__doc__)
        sys.exit(1)
