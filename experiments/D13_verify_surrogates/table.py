"""D13: the tables and the count for the kill rule, from ``results/*.json``.

usage: python table.py [--all]

Per row: the true relative error, the measured one, their ratio, the error of the field
``|e - e_true| / |e_true|``, ``left``, ``moved``, ``trusted``, the fit kept, and how the row
counts:

    ok                    trusted and within 10 % of the true error
    trusted, 10-25 % off  trusted, further than the rule's target, short of false trust
    FALSE TRUST           trusted and more than 25 % off
    false refusal         not trusted, though the measured error is within 10 %
    refused               not trusted, and the measured error is off

Each row is judged twice: by the norm (``ratio``, the number ``error_fit`` reports) and by
the field (``field`` in place of ``|ratio - 1|``), which is the stricter of the two. The row
shows the first; the second follows it where the two differ.

The count takes the ``default`` rows only (``error_fit`` with no argument changed, the model
as handed over). ``--all`` prints every variation; without it the variations are printed only
where they differ from the default in their verdict.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
SMALL = 3e-2  # "about 1e-2 and below": where a first-order estimate is reasonable


def load() -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob("case*.json")):
        for row in json.loads(path.read_text())["rows"]:
            row["file"] = path.name
            rows.append(row)
    return rows


def by_field(row: dict) -> str:
    """The verdict with the error of the field in place of the miss of the norm."""
    off = row["field"]
    if row["trusted"]:
        return "ok" if off <= 0.10 else ("trusted, 10-25 % off" if off <= 0.25 else "FALSE TRUST")
    return "false refusal" if off <= 0.10 else "refused"


def show(row: dict) -> str:
    text = (
        f"{row['label'][:34]:34s} s{row['seed']} {row['step']:>6} {row['variation'][:14]:14s} "
        f"{row['true']:8.1e} {row['measured']:8.1e} {row['ratio']:7.3f} {row['field']:7.3f} "
        f"{row['left']:7.0e} {row['moved']:7.0e} {'yes' if row['trusted'] else 'NO ':3s} "
        f"{row['fit'][:6]:6s}@{row['scale']:<3g} {row['verdict']}"
    )
    if by_field(row) != row["verdict"]:
        text += f" [by field: {by_field(row)}]"
    grid = row.get("map")
    if grid and "failed" not in grid:
        text += f" | map {grid['ratio']:.3f} f{grid['field']:.2f} sp{grid['spread']:.2f} {grid['verdict']}"
    return text


def main() -> None:
    everything = "--all" in sys.argv
    rows = load()
    head = f"{'model':34s} sd {'step':>6} {'variation':14s} {'true':>8s} {'measured':>8s} {'ratio':>7s} {'field':>7s} {'left':>7s} {'moved':>7s} tr  fit        counts as"  # fmt: skip
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
    for case in sorted(by_case):
        print(f"\n== case {case} ==\n{head}")
        defaults = {(r["label"], r["seed"], r["step"]): r for r in by_case[case] if r["variation"] == "default"}  # fmt: skip
        for row in by_case[case]:
            base = defaults.get((row["label"], row["seed"], row["step"]))
            if everything or row["variation"] == "default" or base is None or base["verdict"] != row["verdict"]:  # fmt: skip
                print(show(row))
    for reading, judge in (("norm", lambda r: r["verdict"]), ("field", by_field)):
        print(f"\n== the count, default rows, judged by the {reading} ==")
        print(f"{'case':6s} {'rows':>5s} | true error <= {SMALL:g}: {'rows':>4s} {'ok':>4s} {'10-25%':>6s} {'FALSE':>5s} {'refused':>7s} {'f.refusal':>9s} | every size: FALSE TRUST, 10-25 %, false refusal")  # fmt: skip
        for case in sorted(by_case):
            mine = [r for r in by_case[case] if r["variation"] == "default"]
            small = [r for r in mine if r["true"] <= SMALL]
            count = lambda group, verdict: sum(judge(r) == verdict for r in group)  # noqa: E731, B023
            print(
                f"{case:6s} {len(mine):5d} | {'':19s} {len(small):4d} {count(small, 'ok'):4d} "
                f"{count(small, 'trusted, 10-25 % off'):6d} {count(small, 'FALSE TRUST'):5d} {count(small, 'refused'):7d} "
                f"{count(small, 'false refusal'):9d} | {count(mine, 'FALSE TRUST'):3d}, "
                f"{count(mine, 'trusted, 10-25 % off'):3d}, {count(mine, 'false refusal'):3d}"
            )
        for name in ("FALSE TRUST", "trusted, 10-25 % off"):
            found = [r for r in rows if judge(r) == name]
            print(f"\n{name}, by the {reading}: {len(found)} rows (every variation)")
            for row in found:
                print("  " + show(row) + f"  [{row['file']}]")
    maps = [r for r in rows if r.get("map") and "failed" not in r["map"]]
    if maps:
        print(f"\nerror_map on {len(maps)} rows: " + ", ".join(f"{v} {sum(r['map']['verdict'] == v for r in maps)}" for v in ("ok", "trusted, 10-25 % off", "FALSE TRUST", "false refusal", "refused")))  # fmt: skip


if __name__ == "__main__":
    main()
