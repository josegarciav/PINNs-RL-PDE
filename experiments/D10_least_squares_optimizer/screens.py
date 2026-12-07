"""D10's screens by steps: each method's late error per equation (README findings 60-62).

Usage: python experiments/D10_least_squares_optimizer/screens.py [TEXT ...]

Reads every ``results/screens/*/runs_3x32.json`` written by ``run.py --by-steps``. A run's
late error is the geometric mean of its readings over the last quarter of its steps, since
one reading moves as the points are redrawn; a cell is the median over the seeds, with
their number and the steps refused (the filter) after it. ``TEXT`` keeps the methods whose
name contains any of the given strings. ``--window LO HI`` reads between two step counts
instead, to compare runs of different lengths.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PROBLEMS = ("heat", "burgers", "kdv", "allen_cahn", "burgers_sharp")


def late(curve, lo, hi):
    """Geometric mean of the readings with ``lo <= step <= hi``."""
    values = [e for step, e in curve if lo <= step <= hi]
    return float(np.exp(np.mean(np.log(values)))) if values else float("nan")


def load():
    runs = []
    for path in sorted((HERE / "results" / "screens").glob("*/runs_3x32.json")):
        runs += json.loads(path.read_text())["runs"]
    return runs


def main():
    args = sys.argv[1:]
    window = None
    if "--window" in args:
        i = args.index("--window")
        window = (float(args[i + 1]), float(args[i + 2]))
        del args[i : i + 3]
    runs = load()
    methods = sorted({r["method"] for r in runs})
    methods = [m for m in methods if not args or any(a in m for a in args)]
    print(f"{'':<28}" + "".join(f"{p:>20}" for p in PROBLEMS))
    for method in methods:
        cells = []
        for problem in PROBLEMS:
            mine = [r for r in runs if r["problem"] == problem and r["method"] == method]
            if not mine:
                cells.append("-")
                continue
            errors = [
                late(r["curve"], *(window or (0.75 * r["iterations"], r["iterations"] + 1)))
                for r in mine
            ]
            refused = [r["rejected"] for r in mine if "rejected" in r]
            note = f"{len(mine)}" + (f",{int(np.median(refused))}" if refused else "")
            cells.append(f"{np.median(errors):.1e} ({note})")
        print(f"{method:<28}" + "".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    main()
