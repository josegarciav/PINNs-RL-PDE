"""D13, case 7: the rule with a check of the model's derivatives, on models not seen before.

usage:
    python smooth.py run PART OF     train and measure the models of one part (PART of OF)
    python smooth.py table [--rows]  the counts and the rule's verdict
    python smooth.py addendum        the eight tables built as they were meant, after the verdict

The rule of ``again.py`` failed on a ReLU network: its second derivative is zero wherever it
exists, so the residual that both measurements start from is not the function's. The package
now reports ``jumps`` (``pinnrl/analysis/_jumps.py``): along straight lines, the share of a
derivative's change that the next derivative does not account for. On the kept models of
cases 1 to 6 it reads 1.0 on the ReLU networks and the bilinear grid solutions and under
0.004 on every other one; that was seen before this file was written.

The rule, written before any model of this file was trained
- ``error_fit``: trusted when ``again``, ``moved`` and ``jumps`` are all under 0.1.
- ``error_map``: trusted when ``spread`` is under 0.5 and ``again`` and ``jumps`` under 0.1.
- Pass, for each of the two: no measurement of this file is trusted while more than 25 % off
  by the ratio of the measured to the true error, at any error size, every model included.
- If ``error_fit`` passes, its rule becomes ``trusted`` in the package. For ``error_map``
  the test of ``map_again.py`` must pass as well.

The models, none of them measured before
- Networks 3 x 64 fitted by Adam in float32 to 10,000 samples of the exact solution, seed 2,
  kept the first time the true error falls under each of 0.3, 0.1, 0.03, ... 1e-4.
- Six activations: with kinks (ReLU, leaky ReLU, hard tanh), once differentiable (ELU),
  smooth (softplus, SiLU).
- Seven problems: heat, the travelling Burgers front and the cubic reaction-diffusion problem
  of the earlier cases, and four new ones from the catalog: linear reaction-diffusion,
  advection-diffusion with periodic sides, convection (first order: kinks do no harm there)
  and Klein-Gordon (second order in time, nonlinear).
- Tables of the exact solution on 32 and 128 cells, drawn through their nodes by a bilinear
  and by a cubic spline, for the cubic problem and for linear reaction-diffusion.
- Each as handed over; ``error_map`` where it covers the problem.

A mistake in the tables, found after the verdict (2026-12-11): ``table_model`` filled the
table time first where ``GridModel`` reads it x first, so the eight tables of the test are
the exact solution with x and t exchanged, 67 to 77 % from it. They are still models with a
known error and stay in the test's counts as they were run. ``addendum`` measures the eight
tables as they were meant, into ``results/smooth_fixed``; it is no part of the test.

A second mistake, in the table model itself (2026-12-13): the cubic spline of ``problems.py``
has a second derivative by automatic differentiation that is wrong on its node lines
(``abs`` at 0), and the grids of ``error_map`` (64 and 128 cells) lie on the nodes of every
table here. ``error_fit`` takes its points at random and never meets them. The one false
trust of the rule for ``error_map`` is on such a table. ``addendum`` uses the spline with
the derivatives right at the nodes.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    ACTIVATIONS,
    MLP,
    Snapshots,
    bounds_of,
    exact_of,
    measure,
    train_data,
)
from problems import CUBIC, GridModel  # noqa: E402

from pinnrl import CustomPDE  # noqa: E402
from pinnrl.pdes.catalog import from_catalog  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

OUT = HERE / "results" / "smooth"
SEED, STEPS = 2, 12_000
ACTIVATIONS.update(
    leaky_relu=torch.nn.functional.leaky_relu,
    hardtanh=torch.nn.functional.hardtanh,
    elu=torch.nn.functional.elu,
)
KINDS = {
    "relu": "kinks",
    "leaky_relu": "kinks",
    "hardtanh": "kinks",
    "elu": "once differentiable",
    "softplus": "smooth",
    "silu": "smooth",
}
PROBLEMS = {
    "heat": lambda: from_catalog("heat"),
    "burgers_tw": lambda: from_catalog("burgers_travelling_wave"),
    "cubic": lambda: CustomPDE.from_dict(dict(CUBIC)),
    "reaction_diffusion": lambda: from_catalog("reaction_diffusion_linear"),
    "advection_diffusion": lambda: from_catalog("advection_diffusion"),
    "convection": lambda: from_catalog("convection"),
    "klein_gordon": lambda: from_catalog("klein_gordon"),
}
WITH_MAP = {"heat", "burgers_tw", "cubic", "reaction_diffusion", "advection_diffusion", "convection"}  # fmt: skip
TABLES = [(name, n, kind) for name in ("cubic", "reaction_diffusion") for n in (32, 128) for kind in ("linear", "cubic")]  # fmt: skip
UNITS = [("network", a, p) for a in KINDS for p in PROBLEMS] + [("table", *t) for t in TABLES]


def network(activation: str, name: str) -> list[dict]:
    pde = PROBLEMS[name]()
    truth, bounds = exact_of(pde), bounds_of(pde)
    torch.manual_seed(SEED)
    model = MLP(bounds, seed=SEED, activation=activation)
    snapshots = Snapshots(model, truth, bounds)
    train_data(model, truth, bounds, STEPS, snapshots, seed=SEED, log=lambda _text: None)
    rows = []
    for kept in snapshots.kept:
        model.load_state_dict(kept["state"])
        record = measure(PROBLEMS[name](), model, truth, with_map=name in WITH_MAP)
        record.update(label=f"{activation} {name}", kind=KINDS[activation], problem=name, step=kept["step"])  # fmt: skip
        rows.append(record)
        say(record)
    return rows


def table_model(name: str, n: int, kind: str, as_meant: bool = False) -> list[dict]:
    pde = PROBLEMS[name]()
    truth, bounds = exact_of(pde), bounds_of(pde)
    x = torch.linspace(*bounds[0], n + 1, dtype=torch.float64)
    t = torch.linspace(*bounds[1], n + 1, dtype=torch.float64)
    nodes = torch.stack([x.repeat(n + 1), t.repeat_interleave(n + 1)], dim=1)
    values = truth(nodes).reshape(n + 1, n + 1).numpy()  # time first: the mistake of the test
    if as_meant:
        values = values.T.copy()  # x first, as GridModel reads it
    # as meant, the spline's derivatives are also right on its node lines (problems._beta3_nodes)
    model = GridModel(values, bounds, kind, nodes_exact=as_meant)
    record = measure(PROBLEMS[name](), model, truth, with_map=True)
    record.update(label=f"table {name} n={n} {kind}", kind="kinks" if kind == "linear" else "table, cubic", problem=name, step=n)  # fmt: skip
    say(record)
    return [record]


def say(record: dict) -> None:
    grid = record.get("map") or {}
    on_map = (
        f"| map ratio {grid['ratio']:7.3f} spread {grid['spread']:.3f} again {grid['again']:.3f} jumps {grid['jumps']:.3f}"
        if "ratio" in grid
        else f"| map: {grid.get('failed', 'not asked')[:60]}"
    )
    print(
        f"{record['label']:34s} {record['step']:6d} true {record['true']:.1e} ratio {record['ratio']:8.3f} "
        f"field {record['field']:8.3f} left {record['left']:.3f} moved {record['moved']:.3f} "
        f"again {record['again']:.3f} jumps {record['jumps']:.3f} ({record['seconds']:.0f}s) {on_map}",
        flush=True,
    )


def run(part: int, of: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for index, (what, *unit) in enumerate(UNITS):
        if index % of != part:
            continue
        target = OUT / ("_".join(str(v) for v in (what, *unit)) + ".json")
        if target.exists():
            continue
        start = time.time()
        rows = network(*unit) if what == "network" else table_model(*unit)
        target.write_text(json.dumps(dict(rows=rows, seconds=time.time() - start), indent=1))


def addendum() -> None:
    """The eight tables with x first. Made after the verdict; not counted in ``table``."""
    out = OUT.parent / "smooth_fixed"
    out.mkdir(parents=True, exist_ok=True)
    for name, n, kind in TABLES:
        target = out / f"table_{name}_{n}_{kind}.json"
        if not target.exists():
            target.write_text(json.dumps(dict(rows=table_model(name, n, kind, as_meant=True)), indent=1))  # fmt: skip
    fit_rule, map_rule = FIT_RULES["NEW: again, moved, jumps"], MAP_RULES["NEW: spread, again, jumps"]  # fmt: skip
    for path in sorted(out.glob("*.json")):
        for row in json.loads(path.read_text())["rows"]:
            grid = row.get("map") or {}
            on_map = (
                f"| map ratio {grid['ratio']:.3f} spread {grid['spread']:.3f} again {grid['again']:.3f} "
                f"jumps {grid['jumps']:.3f} {verdict(map_rule(grid), grid['ratio'])}"
                if "ratio" in grid
                else "| no map"
            )
            print(
                f"{row['label']:38s} true {row['true']:.1e} ratio {row['ratio']:.3f} field {row['field']:.3f} "
                f"left {row['left']:.3f} moved {row['moved']:.3f} again {row['again']:.3f} "
                f"jumps {row['jumps']:.3f} {verdict(fit_rule(row), row['ratio'])} {on_map}"
            )


def verdict(trusted: bool, ratio: float) -> str:
    off = abs(ratio - 1.0)
    if trusted:
        return "ok" if off <= 0.10 else ("10-25 %" if off <= 0.25 else "FALSE TRUST")
    return "false refusal" if off <= 0.10 else "refused"


FIT_RULES = {
    "as it was: left, moved": lambda r: r["left"] < 0.1 and r["moved"] < 0.1,
    "again, moved": lambda r: r["again"] < 0.1 and r["moved"] < 0.1,
    "NEW: again, moved, jumps": lambda r: (
        r["again"] < 0.1 and r["moved"] < 0.1 and r["jumps"] < 0.1
    ),  # fmt: skip
}
MAP_RULES = {
    "as it was: spread": lambda r: r["spread"] < 0.5,
    "spread, again": lambda r: r["spread"] < 0.5 and r["again"] < 0.1,
    "NEW: spread, again, jumps": lambda r: (
        r["spread"] < 0.5 and r["again"] < 0.1 and r["jumps"] < 0.1
    ),  # fmt: skip
}


def table(listing: bool) -> None:
    rows = [row for path in sorted(OUT.glob("*.json")) for row in json.loads(path.read_text())["rows"]]  # fmt: skip
    kinds = ("ok", "10-25 %", "FALSE TRUST", "false refusal", "refused")
    passed = {}
    for title, rules, chosen in (
        ("error_fit", FIT_RULES, rows),
        (
            "error_map",
            MAP_RULES,
            [
                dict(row["map"], label=row["label"], kind=row["kind"], step=row["step"])
                for row in rows
                if "ratio" in row.get("map", {})
            ],
        ),  # fmt: skip
    ):
        print(f"{title}: {len(chosen)} measurements")
        for rule, trusts in rules.items():
            for group in ("kinks", "once differentiable", "smooth", "table, cubic", "all"):
                part = [row for row in chosen if group in ("all", row["kind"])]
                tally = dict.fromkeys(kinds, 0)
                for row in part:
                    tally[verdict(trusts(row), row["ratio"])] += 1
                print(f"  {rule:26s} {group:20s} {len(part):4d} | " + ", ".join(f"{k} {tally[k]}" for k in kinds))  # fmt: skip
                if group == "all" and rule.startswith("NEW"):
                    passed[title] = tally["FALSE TRUST"] == 0
            print()
        if listing:
            new = next(trusts for rule, trusts in rules.items() if rule.startswith("NEW"))
            old = next(iter(rules.values()))
            for row in chosen:
                was, now = verdict(old(row), row["ratio"]), verdict(new(row), row["ratio"])
                if "FALSE" in was or now != "ok":
                    extra = f"left {row['left']:.3f} moved {row['moved']:.3f}" if "left" in row else f"spread {row['spread']:.3f}"  # fmt: skip
                    print(f"    {row['label']:34s} {row['step']:6d} true {row['true']:.1e} ratio {row['ratio']:8.3f} "
                          f"field {row['field']:8.3f} {extra} again {row['again']:.3f} jumps {row['jumps']:.3f}  {was} -> {now}")  # fmt: skip
            print()
    units = len(list(OUT.glob("*.json")))
    complete = "" if units == len(UNITS) else f" (NOT COMPLETE: {units} of {len(UNITS)} models)"
    for title, ok in passed.items():
        print(f"rule for {title}: {'passes' if ok else 'FAILS'}{complete}")
    worst = max((abs(np.log(r["ratio"])) for r in rows if FIT_RULES["NEW: again, moved, jumps"](r)), default=0.0)  # fmt: skip
    print(f"error_fit, worst trusted measurement by the new rule: a factor of {np.exp(worst):.3f}")


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1:2] == ["table"]:
        table("--rows" in sys.argv)
    elif sys.argv[1:2] == ["addendum"]:
        addendum()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
