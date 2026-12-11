"""D13: a labelled variation of ``error_fit``'s arguments on states that ``run.py`` kept.

usage: python vary.py STATES VARIATION [STEP ...]

STATES is a file of ``results/states/`` (written by ``run.py``); VARIATION one of
``VARIATIONS`` below; STEP limits it to those stops. The rows go to
``results/case<N>_<seed>_vary_<name>_<variation>.json`` with ``variation`` set, so
``table.py`` prints them next to the default rows and never counts them: the kill rule is
judged on ``error_fit`` with no argument changed.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

from common import MLP, bounds_of, line, measure, save  # noqa: E402
from problems import PROBLEMS  # noqa: E402
from run import truth_of  # noqa: E402

#: name -> (the model in float64 first, the arguments of error_fit)
VARIATIONS: dict[str, tuple[bool, dict]] = {
    "more": (False, dict(features=2000, scales=(1.0, 2.0, 4.0, 8.0, 16.0), n_points=6000)),
    "float64 more": (True, dict(features=2000, scales=(1.0, 2.0, 4.0, 8.0, 16.0), n_points=6000)),
    "points": (False, dict(n_points=6000)),
    "first only": (False, dict(output_features=False)),
}


def main() -> None:
    path, variation = Path(sys.argv[1]), sys.argv[2]
    steps = {int(v) for v in sys.argv[3:]}
    double, options = VARIATIONS[variation]
    kept = torch.load(path, weights_only=False)
    name, meta = kept["problem"], kept["meta"]
    truth = truth_of(name)
    model = MLP(bounds_of(PROBLEMS[name]()), seed=meta["seed"], **kept["network"])
    rows = []
    for stop in kept["kept"]:
        if steps and stop["step"] not in steps:
            continue
        model.load_state_dict(stop["state"])
        measured = copy.deepcopy(model).double() if double else model
        record = measure(PROBLEMS[name](), measured, truth, with_map=False, **options)
        record.update(meta, problem=name, step=stop["step"], target=stop["target"], variation=variation)  # fmt: skip
        rows.append(record)
        print(f"{meta['label']:34s} step {stop['step']:6d} {variation:12s} {line(record)}", flush=True)  # fmt: skip
    tag = f"{path.stem}_{variation.replace(' ', '_')}"
    save(f"case{meta['case']}_{meta['seed']}_vary_{tag}", dict(case=meta["case"], seed=meta["seed"], rows=rows))  # fmt: skip


if __name__ == "__main__":
    main()
