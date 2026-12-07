"""D11's tables from ``results/*.json``: the last reading of every run, and the marches.

usage: uv run python table.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
METHODS = ("adam", "lm", "lm+solved", "filter", "lm@built_in", "lm+solved@built_in", "filter@built_in")  # fmt: skip


def main():
    runs = {}
    for path in sorted((HERE / "results").glob("*.json")):
        record = json.loads(path.read_text())
        if "method" in record:
            runs[record["problem"], record["method"]] = record
    for problem in ("nagumo", "fitzhugh_nagumo", "hodgkin_huxley"):
        print(
            f"\n{problem}: steps, error per field at the last reading (best reading), measured, left"
        )
        for method in METHODS:
            record = runs.get((problem, method))
            if record is None:
                continue
            steps, _, _, last = record["curve"][-1]
            best = min((max(e) for _, _, _, e in record["curve"]))
            fit = record["fit"]
            print(
                f"  {method:20s} {steps:6d}  "
                + " ".join(f"{v:.1e}" for v in last)
                + f"  (best {best:.1e})  measured {fit['relative_error']:.1e} left {fit['left']:.2f}"
                + (" trusted" if fit["trusted"] else "")
            )
    for path in sorted((HERE / "results").glob("march_*.json")):
        record = json.loads(path.read_text())
        rows = record["rows"]
        print(
            f"\nmarch {record['problem']} {record['windows']} x {record['steps']}"
            f"{' warm' if record['warm'] else ''}: error " + " ".join(f"{v:.1e}" for v in record["error"])
            + f"  in {rows[-1]['seconds']:.0f} s"
        )  # fmt: skip
        for row in rows:
            print(f"  t {row['t'][0]:7.2f}-{row['t'][1]:7.2f}  " + " ".join(f"{v:.1e}" for v in row["error"]))  # fmt: skip


if __name__ == "__main__":
    main()
