"""D10's bar: a method's error over the best baseline's at every reading (below 1 is ahead).

    error_new(T) <= min over baselines of error_b(T)    for every T

Usage: python experiments/D10_least_squares_optimizer/bar.py METHOD [METHOD ...]

Reads the 180 s runs of ``results/baselines`` (heat, Burgers, KdV) and ``results/fronts``
(Allen-Cahn, Burgers at nu = 0.003/pi). Each reading is the median over seeds; "last 30"
is the geometric mean of the readings in the last 30 s, since one reading moves as the
points are redrawn. Published methods and their combinations are baselines.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BASELINES = (
    "adam",
    "lbfgs",
    "adam_lbfgs",
    "lm",
    "lmrad",  # Levenberg-Marquardt with RAD points: two published methods combined
    "adam_ssbfgs",
    "adam_ssbroyden",
    "adam10_ssbroyden",
    "adam0_ssbroyden",
    "adam0_ssbroydenf",
    "adam0_ssbroydenrad",  # self-scaled Broyden with RAD points, likewise
    # the same with the initial and boundary data built into the network (Lagaris et al.
    # 1998), also published: counted once their timed runs exist
    "lmrad@hard",
    "adam0_ssbroyden@hard",
    "adam0_ssbroydenrad@hard",
)
PROBLEMS = ("heat", "burgers", "kdv", "allen_cahn", "burgers_sharp")
TIMES = (10, 30, 60, 90, 120, 180, "last 30")
BUDGET = 180.0


def at(curve, t):
    """The error held at time ``t``: the last reading at or before it."""
    times = np.array([c[0] for c in curve])
    errors = np.array([c[1] for c in curve])
    return float(errors[np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(errors) - 1)])


def settled(curve):
    late = [e for t, e in curve if t >= BUDGET * 5.0 / 6.0]
    return float(np.exp(np.mean(np.log(late))))


def load():
    runs = []
    for folder in ("baselines", "fronts"):
        path = HERE / "results" / folder / "runs_3x32.json"
        if path.exists():
            runs += [r for r in json.loads(path.read_text())["runs"] if r["budget_s"] == BUDGET]
    return runs


def medians(runs, problem):
    """``{method: [median error at each of TIMES]}`` and the number of seeds of each."""
    mine = [r for r in runs if r["problem"] == problem]
    table, seeds = {}, {}
    for method in sorted({r["method"] for r in mine}):
        curves = [r["curve"] for r in mine if r["method"] == method]
        table[method] = [
            float(np.median([settled(c) if t == "last 30" else at(c, t) for c in curves]))
            for t in TIMES
        ]
        seeds[method] = len(curves)
    return table, seeds


def main():
    methods = sys.argv[1:]
    runs = load()
    for problem in PROBLEMS:
        table, seeds = medians(runs, problem)
        base = [b for b in BASELINES if b in table]
        best = [min(table[b][i] for b in base) for i in range(len(TIMES))]
        who = [min(base, key=lambda b: table[b][i]) for i in range(len(TIMES))]
        print(f"\n{problem:<24}" + "".join(f"{t!s:>10}" for t in TIMES))
        print(f"  {'best baseline':<22}" + "".join(f"{v:>10.1e}" for v in best))
        print(f"  {'':<22}" + "".join(f"{w[-9:]:>10}" for w in who))
        for method in methods:
            if method not in table:
                continue
            name = f"{method} ({seeds[method]})"
            print(f"  {name:<22}" + "".join(f"{v:>10.1e}" for v in table[method]))
            ratio = [a / b for a, b in zip(table[method], best, strict=True)]
            print(f"  {'  over the best':<22}" + "".join(f"{v:>10.2f}" for v in ratio))


if __name__ == "__main__":
    main()
