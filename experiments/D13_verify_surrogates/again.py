"""D13, second part: the check ``again`` on the kept states, its rule fixed beforehand.

usage: python again.py all PART OF      every OF-th file of ``results/states`` from PART
       python again.py grid             case 6: the finite-difference solutions, rebuilt
       python again.py STATES ...       the named files of ``results/states``

``again`` is the error of the network with its measured error taken off, measured the same
way on other points with other features, over the first measurement. It came out of the
trust study of experiment D11, on 197 networks the package trained itself.

Fixed on 2026-12-11, before any model of this folder was measured with it:

- **The rule**: trusted when ``again < 0.1 and moved < 0.1``. Both tolerances are those of
  the trust study, where the rule trusted no bad fit.
- **It passes** if no measurement, at any error size, is trusted while more than 25 % off
  by the ratio (rule 2 of the README), ReLU networks and grid solutions included.
- **Listed beside it, not chosen among afterwards**: the rule as it was (``left`` and
  ``moved``), ``again`` alone, and all three.
- Each state is measured as handed over (single precision) and as a double-precision copy.

Writes ``results/again/NAME.json``; a file that exists is skipped.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

from common import MLP, RESULTS, bounds_of, line, measure  # noqa: E402
from problems import PROBLEMS, GridModel, burgers_tw_by_lines, heat_by_differences  # noqa: E402
from run import truth_of  # noqa: E402

OUT = RESULTS / "again"


def states(path: Path) -> None:
    target = OUT / f"{path.stem}.json"
    if target.exists():
        return
    kept = torch.load(path, weights_only=False)
    name, meta = kept["problem"], kept["meta"]
    truth = truth_of(name)
    model = MLP(bounds_of(PROBLEMS[name]()), seed=meta["seed"], **kept["network"])
    rows = []
    for stop in kept["kept"]:
        model.load_state_dict(stop["state"])
        for variation, measured in (("default", model), ("float64", copy.deepcopy(model).double())):  # fmt: skip
            record = measure(PROBLEMS[name](), measured, truth)
            record.update(meta, problem=name, step=stop["step"], target=stop["target"], variation=variation, file=path.stem)  # fmt: skip
            rows.append(record)
            print(f"{meta['label']:34s} step {stop['step']:6d} {variation:8s} {line(record)} again {record['again']:.3f}", flush=True)  # fmt: skip
    target.write_text(json.dumps(dict(rows=rows), indent=1))


def grid() -> None:
    target = OUT / "grid.json"
    if target.exists():
        return
    solvers = {"heat": heat_by_differences, "burgers_tw": burgers_tw_by_lines}
    rows = []
    for name, cells in (("heat", (8, 16, 32, 64)), ("burgers_tw", (32, 64, 128))):
        truth = truth_of(name)
        for n in cells:
            values = solvers[name](n)
            for kind in ("cubic", "linear"):
                model = GridModel(values, bounds_of(PROBLEMS[name]()), kind)
                record = measure(PROBLEMS[name](), model, truth)
                label = f"grid {name} n={n} {kind}"
                record.update(case="6", label=label, problem=name, step=n, target=None, variation="default", seed=0, file="grid")  # fmt: skip
                rows.append(record)
                print(f"{label:34s} {line(record)} again {record['again']:.3f}", flush=True)
    target.write_text(json.dumps(dict(rows=rows), indent=1))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "grid":
        grid()
    elif sys.argv[1] == "all":
        part, of = int(sys.argv[2]), int(sys.argv[3])
        for path in sorted((RESULTS / "states").glob("*.pt"))[part::of]:
            states(path)
    else:
        for name in sys.argv[1:]:
            states(Path(name))


if __name__ == "__main__":
    main()
