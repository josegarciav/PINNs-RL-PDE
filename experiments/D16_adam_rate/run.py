"""D16: which Adam rate should the packaged trainer start with?

usage:
    python run.py train SEED [ARCH ...]     every setting on every problem (or the named networks)
    python run.py table                     the result and the rule's verdict
    python run.py smoke ARCH SETTING        one run on heat, seed 99; writes no row

Found by the contract tests (2026-12-11): with the packaged ``learning_rate: 0.005`` the loss
of every packaged network rises in its first steps, and SIREN's does not come back. That was
seen on the catalog heat problem, seed 0, 60 steps, where rates of 1e-3 and 2e-4 were tried
too. Heat and seed 0 are therefore left out of this test.

Protocol
- Networks: every name in ``pinnrl.config.ARCHITECTURES``, with its packaged options.
- Problems: ``burgers_travelling_wave``, ``wave`` and ``advection_diffusion`` of the catalog.
- The user's path: ``pde.build_trainer(name, num_epochs=EPOCHS, learning_rate=...,
  warmup_epochs=...)`` and ``trainer.train()``. Everything else as packaged: Adam, the cosine
  schedule, clipping at 1, weight decay, early stopping, 5,000 points in batches of 2,048
  (two steps an epoch).
- Settings: the packaged rate 5e-3, then 1e-3 and 2e-4; 5e-3 and 1e-3 again with a linear
  warm-up over the first 50 epochs.
- Seeds 1 and 2.
- error: ``pde.validate(model)["l2_error"]``, and 1 at most: a network that learned nothing.
  A run that raises, or whose loss stops being a number, counts as 1.
- overshoot: the largest loss of a step over the loss before the first step.

The rule, written before any of these runs was made. For each network on its own:
1. The pick, on seed 1: among the settings with no overshoot above 10 on its three problems,
   the one with the lowest geometric mean of the error. Within 5 % of the lowest, the
   packaged setting comes first, then the higher rate, then no warm-up.
2. The pick is confirmed on seed 2 when (a) it has no overshoot above 10 there and (b) its
   geometric mean of the error there is at most 0.8 times the packaged setting's, or at most
   equal to it when the packaged setting overshoots above 10 on any of the network's six runs.
3. A confirmed pick becomes that network's rate. When every network confirms the same pick
   it becomes ``training.optimizer_config.learning_rate`` (and ``warmup_epochs``); otherwise
   it is set for that network alone and the others keep 0.005.
4. A network without a confirmed pick keeps the packaged rate and stays on the roadmap's list.

Limit, known beforehand: a run here is EPOCHS epochs where the packaged run is 3,000. A short
run favours a high rate, so the test leans towards keeping 0.005.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import torch

from pinnrl.config import ARCHITECTURES
from pinnrl.pdes.catalog import from_catalog

warnings.simplefilter("ignore")
torch.set_num_threads(
    int(os.environ.get("D16_THREADS", "1"))
)  # more for the 3.7 million weights of resnet

ROWS = Path(__file__).parent / "results" / "rows"
KEYS = ["burgers_travelling_wave", "wave", "advection_diffusion"]
EPOCHS = 500
# name: (rate, warm-up epochs), in the order of preference of the rule's step 1
SETTINGS = {
    "5e-3": (5e-3, 0),
    "5e-3 warm": (5e-3, 50),
    "1e-3": (1e-3, 0),
    "1e-3 warm": (1e-3, 50),
    "2e-4": (2e-4, 0),
}
PACKAGED = "5e-3"
OVERSHOOT, CLOSE, GAIN = 10.0, 1.05, 0.8


def one(key: str, name: str, setting: str, seed: int) -> dict:
    rate, warm = SETTINGS[setting]
    row = {"key": key, "arch": name, "setting": setting, "seed": seed, "epochs": EPOCHS}
    start = time.time()
    steps: list[float] = []
    try:
        torch.manual_seed(seed)
        pde = from_catalog(key)
        trainer = pde.build_trainer(name, num_epochs=EPOCHS, learning_rate=rate, warmup_epochs=warm)
        inner = trainer._step

        def record(x, t):
            losses = inner(x, t)
            steps.append(float(losses["total"]))
            return losses

        trainer._step = record
        trainer.train(progress=False)
        error = float(pde.validate(trainer.model)["l2_error"])
        row["raw_error"] = error
        row["error"] = min(error, 1.0) if math.isfinite(error) else 1.0
    except Exception as problem:  # the rule counts it as an error of 1
        row["error"] = 1.0
        row["raised"] = f"{type(problem).__name__}: {problem}"[:300]
    finite = [s for s in steps if math.isfinite(s)]
    if steps and len(finite) < len(steps):
        row["error"] = 1.0
    row["steps"] = len(steps)
    row["first"] = steps[0] if steps else None
    row["last"] = steps[-1] if steps else None
    whole = bool(steps) and len(finite) == len(steps) and steps[0] > 0
    row["overshoot"] = max(finite) / steps[0] if whole else 1e300
    row["seconds"] = time.time() - start
    return row


def say(row: dict) -> None:
    print(
        f"{row['arch']:12s} {row['key']:24s} seed {row['seed']} {row['setting']:10s} "
        f"error {row['error']:.2e} overshoot {row['overshoot']:.1e} steps {row['steps']} "
        f"{row['seconds']:.0f}s {row.get('raised', '')}",
        flush=True,
    )


def train(seed: int, names: list[str]) -> None:
    ROWS.mkdir(parents=True, exist_ok=True)
    for name in names:
        for key in KEYS:
            for setting in SETTINGS:
                path = ROWS / f"{name}_{key}_s{seed}_{setting.replace(' ', '_')}.json"
                if path.exists():
                    continue
                row = one(key, name, setting, seed)
                path.write_text(json.dumps(row))
                say(row)


def geometric(values: list[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-300)) for v in values) / len(values))


def table() -> None:
    rows = [json.loads(path.read_text()) for path in sorted(ROWS.glob("*.json"))]
    cell: dict[tuple[str, str, int], list[dict]] = {}
    for row in rows:
        cell.setdefault((row["arch"], row["setting"], row["seed"]), []).append(row)

    def summary(name: str, setting: str, seed: int) -> tuple[float, float] | None:
        part = cell.get((name, setting, seed), [])
        if len(part) < len(KEYS):
            return None
        return geometric([r["error"] for r in part]), max(r["overshoot"] for r in part)

    print(f"{len(rows)} runs of {len(ARCHITECTURES) * len(KEYS) * len(SETTINGS) * 2}")
    print(f"{'network':12s} {'setting':10s} | seed 1: error, overshoot | seed 2: error, overshoot")
    picks: dict[str, str | None] = {}
    for name in ARCHITECTURES:
        for setting in SETTINGS:
            a, b = summary(name, setting, 1), summary(name, setting, 2)
            show = lambda s: "        -        " if s is None else f"{s[0]:.2e} {s[1]:8.1e}"  # noqa: E731
            print(f"{name:12s} {setting:10s} | {show(a)}        | {show(b)}")
        first = {s: summary(name, s, 1) for s in SETTINGS}
        second = {s: summary(name, s, 2) for s in SETTINGS}
        if any(v is None for v in first.values()) or any(v is None for v in second.values()):
            print(f"{name:12s} -> not complete\n")
            continue
        calm = [s for s in SETTINGS if first[s][1] <= OVERSHOOT]
        if not calm:
            picks[name] = None
            print(
                f"{name:12s} -> no setting without an overshoot above {OVERSHOOT:g} on seed 1: no pick\n"
            )
            continue
        lowest = min(first[s][0] for s in calm)
        pick = next(s for s in SETTINGS if s in calm and first[s][0] <= CLOSE * lowest)
        packaged_overshoots = max(first[PACKAGED][1], second[PACKAGED][1]) > OVERSHOOT
        bar = 1.0 if packaged_overshoots else GAIN
        ratio = second[pick][0] / second[PACKAGED][0]
        if pick == PACKAGED:
            picks[name] = PACKAGED
            verdict = "the pick is the packaged setting: nothing changes"
        elif second[pick][1] <= OVERSHOOT and ratio <= bar:
            picks[name] = pick
            verdict = f"confirmed (seed 2: error {ratio:.2f} of the packaged, bar {bar:g})"
        else:
            picks[name] = None
            verdict = (
                f"NOT confirmed (seed 2: overshoot {second[pick][1]:.1e}, "
                f"error {ratio:.2f} of the packaged, bar {bar:g})"
            )
        print(f"{name:12s} -> pick {pick}: {verdict}\n")
    if len(picks) == len(ARCHITECTURES):
        confirmed = {s for s in picks.values() if s is not None}
        if all(s is not None for s in picks.values()) and len(confirmed) == 1:
            print(
                f"rule: every network confirms {confirmed.pop()} -> it becomes the packaged setting"
            )
        else:
            print("rule: no single setting for every network -> per network:", picks)


def main() -> None:
    if sys.argv[1:2] == ["train"]:
        train(int(sys.argv[2]), sys.argv[3:] or list(ARCHITECTURES))
    elif sys.argv[1:2] == ["table"]:
        table()
    elif sys.argv[1:2] == ["smoke"]:
        KEYS[:] = ["heat"]
        say(one("heat", sys.argv[2], " ".join(sys.argv[3:]), 99))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
