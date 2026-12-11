"""D14: should ``build_trainer(optimizer="lm")`` scale the inputs on its own?

usage:
    python run.py train SEED [KEY ...]     both settings on every problem (or the named ones)
    python run.py table                    the result and the rule's verdict

``normalize=True`` sends each coordinate of the domain to [-1, 1] before the first layer and
scales the terms of the loss by the size of the fields. It is off by default.

Protocol
- The 29 catalog problems with an exact solution.
- ``pde.build_trainer(optimizer="lm")`` as packaged (3 x 32 ``tanh``, 2,000 + 500 + 500 points),
  50 steps, new points every 5, seeds 0, 1 and 2, once with ``normalize=False`` and once with
  ``normalize=True``.
- The error is ``pde.validate(model)["l2_error"]``, relative L2 against the exact solution.
- Per problem: the median over the seeds for each setting, and their ratio
  ``scaled / plain``.

The rule, written before any of these runs was made
- Scaled inputs become the default with ``lm`` and ``filter`` when both hold:
  (a) no problem is worse by more than a factor of 2 (no ratio above 2);
  (b) on the problems whose domain is not the unit box, the geometric mean of the ratio
      is under 0.5.
- Otherwise the default stays as it is, and the docs say where ``normalize=True`` helps.
- A run that raises counts as an error of 1.0 for its setting.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

from pinnrl.pdes.catalog import CATALOG, from_catalog

warnings.simplefilter("ignore")
torch.set_num_threads(1)

ROWS = Path(__file__).parent / "results" / "rows"
KEYS = [key for key, spec in CATALOG.items() if "exact_solution" in spec]
SETTINGS = {"plain": False, "scaled": True}
STEPS = 50


def unit_box(key: str) -> bool:
    return all(tuple(side) == (0, 1) for side in CATALOG[key]["domain"].values())


def train(seed: int, keys: list[str]) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for key in keys:
        for name, normalize in SETTINGS.items():
            path = ROWS / f"{key}_s{seed}_{name}.json"
            if path.exists():
                continue
            torch.manual_seed(seed)
            start = time.time()
            row = {"key": key, "seed": seed, "setting": name, "steps": STEPS}
            try:
                pde = from_catalog(key)
                trainer = pde.build_trainer(optimizer="lm", normalize=normalize)
                trainer.train_steps(num_steps=STEPS, resample_every=5)
                row["error"] = float(pde.validate(trainer.model)["l2_error"])
            except Exception as problem:  # the rule counts it as an error of 1.0
                row["error"] = 1.0
                row["raised"] = f"{type(problem).__name__}: {problem}"[:300]
            row["seconds"] = time.time() - start
            path.write_text(json.dumps(row))
            print(
                f"{key:28s} seed {seed} {name:6s} error {row['error']:.2e} "
                f"{row['seconds']:.0f}s {row.get('raised', '')}",
                flush=True,
            )


def table() -> None:
    rows = [json.loads(path.read_text()) for path in sorted(ROWS.glob("*.json"))]
    errors: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        value = row["error"] if math.isfinite(row["error"]) else 1.0
        errors.setdefault((row["key"], row["setting"]), []).append(value)
    print(f"{'problem':28s} {'box':5s} {'plain':>9s} {'scaled':>9s} {'ratio':>7s}  seeds")
    ratios: dict[str, float] = {}
    for key in KEYS:
        plain, scaled = errors.get((key, "plain"), []), errors.get((key, "scaled"), [])
        if not plain or not scaled:
            continue
        a, b = statistics.median(plain), statistics.median(scaled)
        ratios[key] = b / a
        mark = "  WORSE" if b / a > 2 else ("  better" if b / a < 0.5 else "")
        box = "unit" if unit_box(key) else "other"
        print(
            f"{key:28s} {box:5s} {a:9.2e} {b:9.2e} {b / a:7.2f}  {len(plain)}, {len(scaled)}{mark}"
        )
    raised = [row for row in rows if "raised" in row]
    for row in raised:
        print(f"raised: {row['key']} seed {row['seed']} {row['setting']}: {row['raised']}")
    if not ratios:
        return

    def geometric(keys: list[str]) -> float:
        return math.exp(sum(math.log(ratios[key]) for key in keys) / len(keys)) if keys else 1.0

    other = [key for key in ratios if not unit_box(key)]
    unit = [key for key in ratios if unit_box(key)]
    worse = [key for key in ratios if ratios[key] > 2]
    print(f"\nproblems {len(ratios)} of {len(KEYS)}; worse by more than 2: {len(worse)} {worse}")
    print(f"geometric mean of the ratio: not the unit box ({len(other)}) {geometric(other):.2f}, "
          f"unit box ({len(unit)}) {geometric(unit):.2f}, all {geometric(list(ratios)):.2f}")  # fmt: skip
    complete = all(len(errors.get((key, name), [])) == 3 for key in KEYS for name in SETTINGS)
    passed = not worse and geometric(other) < 0.5
    print(f"rule: (a) {'holds' if not worse else 'fails'}, "
          f"(b) {'holds' if geometric(other) < 0.5 else 'fails'} -> "
          f"{'scaled inputs become the default' if passed else 'the default stays'}"
          f"{'' if complete else ' (NOT COMPLETE: some runs are missing)'}")  # fmt: skip


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "train":
        train(int(sys.argv[2]), sys.argv[3:] or KEYS)
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
