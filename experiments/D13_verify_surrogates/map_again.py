"""D13, the same second look for ``error_map``: should ``again`` be part of its ``trusted``?

usage:
    python map_again.py train SEED [PROBLEM ...]    measure every stage of training
    python map_again.py table                       the counts and the rule's verdict

``error_map`` solves the equation linearized about the network, so a large error of a
nonlinear equation is measured only to first order, and its check (``spread``, the same solve
on half the cells) does not see that. ``ErrorMap.again`` puts the corrected field back into
the equation and measures it once more: zero for a linear equation, of second order in the
error for a nonlinear one.

Protocol
- Four nonlinear problems with an exact solution that ``error_map`` covers: the travelling
  Burgers front and the porous-medium equation of the catalog, the cubic reaction-diffusion
  problem of this experiment, and the Nagumo front of the docs on [0, 60] x [0, 40].
- ``pde.build_trainer(optimizer="lm")`` as packaged (3 x 32), measured after 2, 4, 8, 15, 30
  and 60 steps, so that the errors run from order 1 down; seeds 1, 2 and 3.
- ``error_map`` at n = 64 and n = 128. Against the exact solution on the map's nodes:
  ``ratio = measured / true`` and ``field = |e - e_true| / |e_true|``.
- ok: trusted and within 10 % by the ratio. 10-25 %: trusted and that far off.
  FALSE TRUST: trusted and more than 25 % off. false refusal: not trusted and within 10 %.

The rule, written before any of these measurements was made
- ``trusted`` becomes ``spread < 0.5 and again < 0.1`` when all three hold:
  (a) with it, no map is a FALSE TRUST;
  (b) as it is (``spread < 0.5`` alone), at least one map is: otherwise nothing is gained;
  (c) of the maps that are ok as it is, the new rule refuses no more than one in five.
- Otherwise ``again`` stays a number that is reported.

Seen before the rule was written (seed 0): on the Burgers front at n = 128, ``again`` 0.0995
at a ratio of 1.08 and falling with the error to 5e-06; on the Nagumo front with one network
at 15 to 200 steps, ratios of 2.3 to 2.9 with ``spread`` under 0.06 and ``again`` 0.33 to 0.35.
One untrained network per problem at n = 16 (seed 99), to see that the map covers the four.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from problems import CUBIC  # noqa: E402

from pinnrl import CustomPDE  # noqa: E402
from pinnrl.analysis import error_map  # noqa: E402
from pinnrl.pdes.catalog import from_catalog  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

ROWS = HERE / "results" / "map_again"
STAGES = (2, 4, 8, 15, 30, 60)
GRIDS = (64, 128)
SEEDS = (1, 2, 3)


def nagumo() -> CustomPDE:
    return CustomPDE(
        "u_t - u_xx - u*(1 - u)*(u - a)",
        domain={"x": (0.0, 60.0), "t": (0.0, 40.0)},
        parameters={"a": 0.25, "x0": 20.0, "c": 0.5 / math.sqrt(2)},
        initial_condition="1/(1 + exp((x - x0)/sqrt(2)))",
        boundary_conditions={"dirichlet": {"type": "exact"}},
        exact_solution="1/(1 + exp((x - x0 - c*t)/sqrt(2)))",
        name="Nagumo front",
    )


PROBLEMS = {
    "burgers_tw": lambda: from_catalog("burgers_travelling_wave"),
    "porous_medium": lambda: from_catalog("porous_medium"),
    "cubic": lambda: CustomPDE.from_dict(dict(CUBIC)),
    "nagumo": nagumo,
}


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def measure(pde, model, n: int) -> dict:
    measured = error_map(pde, model, n=n)
    grid_x, grid_t = np.meshgrid(measured.x, measured.t)
    points = torch.tensor(np.stack([grid_x.ravel(), grid_t.ravel()], axis=1))
    with torch.no_grad():
        exact = pde.exact_solution(points[:, :1], points[:, 1:]).double().numpy()
    exact = np.moveaxis(exact.reshape(*grid_x.shape, -1), 2, 0)
    error = measured.solution - exact
    true = rms(error) / rms(exact)
    return {
        "n": n,
        "true": true,
        "measured": measured.relative_error,
        "ratio": measured.relative_error / true,
        "field": rms(measured.error - error) / rms(error),
        "spread": measured.spread,
        "again": measured.again,
    }


def train(seed: int, names: list[str]) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = ROWS / f"{name}_s{seed}.json"
        if path.exists():
            continue
        torch.manual_seed(seed)
        pde = PROBLEMS[name]()
        trainer = pde.build_trainer(optimizer="lm")
        rows, done = [], 0
        for stage in STAGES:
            trainer.train_steps(num_steps=stage - done, resample_every=5)
            done = stage
            for n in GRIDS:
                row = {
                    "problem": name,
                    "seed": seed,
                    "steps": stage,
                    **measure(pde, trainer.model, n),
                }
                rows.append(row)
                print(
                    f"{name:14s} seed {seed} steps {stage:3d} n {n:3d} true {row['true']:.2e} "
                    f"ratio {row['ratio']:6.2f} field {row['field']:8.3f} spread {row['spread']:.3f} "
                    f"again {row['again']:.2e}",
                    flush=True,
                )
        path.write_text(json.dumps(rows))


def verdict(trusted: bool, ratio: float) -> str:
    off = abs(ratio - 1.0)
    if trusted:
        return "ok" if off <= 0.10 else ("10-25 %" if off <= 0.25 else "FALSE TRUST")
    return "false refusal" if off <= 0.10 else "refused"


RULES = {
    "as it is: spread": lambda row: row["spread"] < 0.5,
    "NEW: spread, again": lambda row: row["spread"] < 0.5 and row["again"] < 0.1,
}


def table(listing: bool) -> None:
    rows = [row for path in sorted(ROWS.glob("*.json")) for row in json.loads(path.read_text())]
    rows = [row for row in rows if row["seed"] in SEEDS]
    kinds = ("ok", "10-25 %", "FALSE TRUST", "false refusal", "refused")
    counts = {}
    for rule, trusts in RULES.items():
        for group in [*PROBLEMS, "all"]:
            chosen = [row for row in rows if group in ("all", row["problem"])]
            tally = dict.fromkeys(kinds, 0)
            for row in chosen:
                tally[verdict(trusts(row), row["ratio"])] += 1
            counts[rule, group] = tally
            print(f"{rule:20s} {group:14s} {len(chosen):4d} | "
                  + ", ".join(f"{kind} {tally[kind]}" for kind in kinds))  # fmt: skip
        print()
    old, new = (RULES[name] for name in RULES)
    lost = sum(1 for row in rows if verdict(old(row), row["ratio"]) == "ok" and not new(row))
    was_ok = counts["as it is: spread", "all"]["ok"]
    a = counts["NEW: spread, again", "all"]["FALSE TRUST"] == 0
    b = counts["as it is: spread", "all"]["FALSE TRUST"] > 0
    c = lost <= was_ok / 5
    complete = len(rows) == len(PROBLEMS) * len(SEEDS) * len(STAGES) * len(GRIDS)
    print(f"ok as it is and refused by the new rule: {lost} of {was_ok}")
    print(f"rule: (a) {'holds' if a else 'fails'}, (b) {'holds' if b else 'fails'}, "
          f"(c) {'holds' if c else 'fails'} -> "
          f"{'again joins trusted' if a and b and c else 'again stays a reported number'}"
          f"{'' if complete else f' (NOT COMPLETE: {len(rows)} measurements)'}")  # fmt: skip
    if listing:
        for row in sorted(rows, key=lambda row: (row["problem"], row["n"], row["seed"], row["steps"])):  # fmt: skip
            print(f"{row['problem']:14s} n {row['n']:3d} seed {row['seed']} steps {row['steps']:3d} "
                  f"true {row['true']:.2e} ratio {row['ratio']:6.2f} field {row['field']:8.3f} "
                  f"spread {row['spread']:.3f} again {row['again']:.2e}  "
                  f"{verdict(old(row), row['ratio']):13s} -> {verdict(new(row), row['ratio'])}")  # fmt: skip


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "train":
        train(int(sys.argv[2]), sys.argv[3:] or list(PROBLEMS))
    elif sys.argv[1:2] == ["table"]:
        table("--rows" in sys.argv)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
