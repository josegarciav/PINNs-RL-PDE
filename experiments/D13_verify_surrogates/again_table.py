"""D13, second part: the rules on the rows of ``again.py``.

usage: python again_table.py [--float64] [--rows]

The verdicts are those of ``table.py``; a row counts as it does there:

    ok              trusted and within 10 % of the true error
    10-25 % off     trusted, further than the target, short of false trust
    FALSE TRUST     trusted and more than 25 % off
    false refusal   not trusted, though the measured error is within 10 %
    refused         not trusted, and the measured error is off

by the ratio, and by the field in a second table. ``--float64`` counts the double-precision
copies in place of the models as handed over; ``--rows`` lists every false trust and every
false refusal of the new rule.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROWS = Path(__file__).parent / "results" / "again"
SMALL = 3e-2

RULES = {
    "as it was: left, moved": lambda r: r["left"] < 0.1 and r["moved"] < 0.1,
    "NEW: again, moved": lambda r: r["again"] < 0.1 and r["moved"] < 0.1,
    "again alone": lambda r: r["again"] < 0.1,
    "all three": lambda r: r["again"] < 0.1 and r["left"] < 0.1 and r["moved"] < 0.1,
}


def verdict(trusted: bool, off: float) -> str:
    if trusted:
        return "ok" if off <= 0.10 else ("10-25 % off" if off <= 0.25 else "FALSE TRUST")
    return "false refusal" if off <= 0.10 else "refused"


def load(variation: str) -> list[dict]:
    rows = []
    for path in sorted(ROWS.glob("*.json")):
        rows += [r for r in json.loads(path.read_text())["rows"] if r["variation"] == variation]
    for r in rows:
        r["group"] = "sweep" if r["file"].startswith("sweep") else r["case"]
    return rows


def count(rows: list[dict], by_field: bool) -> None:
    def off(r):
        return r["field"] if by_field else abs(r["ratio"] - 1.0)

    print(f"{'rule':24s} {'case':>6s} {'rows':>5s} | small: {'rows':>4s} {'ok':>4s} {'10-25':>5s} {'FALSE':>5s} {'refused':>7s} {'f.ref':>5s} | any size: FALSE TRUST, 10-25 %, false refusal")  # fmt: skip
    for name, rule in RULES.items():
        total = Counter()
        for group in sorted({r["group"] for r in rows}):
            part = [r for r in rows if r["group"] == group]
            small = Counter(verdict(rule(r), off(r)) for r in part if r["true"] <= SMALL)
            every = Counter(verdict(rule(r), off(r)) for r in part)
            total += every
            print(
                f"{name:24s} {group:>6s} {len(part):5d} |        {sum(small.values()):4d} {small['ok']:4d} {small['10-25 % off']:5d} "
                f"{small['FALSE TRUST']:5d} {small['refused']:7d} {small['false refusal']:5d} |           "
                f"{every['FALSE TRUST']:3d}, {every['10-25 % off']:3d}, {every['false refusal']:3d}"
            )  # fmt: skip
        print(f"{name:24s} {'all':>6s} {len(rows):5d} | trusted {total['ok'] + total['10-25 % off'] + total['FALSE TRUST']}: ok {total['ok']}, 10-25 % off {total['10-25 % off']}, FALSE TRUST {total['FALSE TRUST']}; not trusted: false refusal {total['false refusal']}, refused {total['refused']}\n")  # fmt: skip


def listing(rows: list[dict]) -> None:
    new = RULES["NEW: again, moved"]
    for title, keep in (
        ("FALSE TRUST of the new rule (by the ratio)", lambda r: new(r) and abs(r["ratio"] - 1) > 0.25),
        ("trusted by the new rule with a field more than 25 % off", lambda r: new(r) and r["field"] > 0.25 and abs(r["ratio"] - 1) <= 0.25),
        ("false trust of the rule as it was, and what the new one says", lambda r: r["left"] < 0.1 and r["moved"] < 0.1 and abs(r["ratio"] - 1) > 0.25),
        ("within 10 % and refused by the new rule", lambda r: not new(r) and abs(r["ratio"] - 1) <= 0.10),
    ):  # fmt: skip
        chosen = [r for r in rows if keep(r)]
        print(f"{title}: {len(chosen)}")
        for r in chosen:
            print(f"   {r['label']:34s} s{r['seed']} {r['step']:6d} true {r['true']:.1e} ratio {r['ratio']:8.3f} field {r['field']:8.3f} left {r['left']:.0e} moved {r['moved']:.0e} again {r['again']:.3f} {'trusted' if new(r) else 'refused'}")  # fmt: skip


def main() -> None:
    variation = "float64" if "--float64" in sys.argv else "default"
    rows = load(variation)
    print(f"{len(rows)} measurements, {variation}\n\nby the ratio")
    count(rows, by_field=False)
    print("by the field")
    count(rows, by_field=True)
    if "--rows" in sys.argv:
        listing(rows)


if __name__ == "__main__":
    main()
