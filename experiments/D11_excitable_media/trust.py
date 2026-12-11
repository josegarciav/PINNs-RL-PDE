"""D11, trust check: score every candidate rule on the rows of ``trust_checks.py``.

usage: python trust.py [table] [rules] [detail CHECK ...]

A good fit, fixed before any check was looked at (truth on the fit's 3,000 points):

    |measured / true - 1| <= 0.10    and    |e - e_true| / |e_true| <= 0.30

- A rule trusts a fit when its score is under 1. For one check ``x`` with threshold ``tau``
  the score is ``x / tau``; for ``left < 0.1 and x < tau`` it is ``max(left / 0.1, x / tau)``.
- false trust: a bad fit trusted. false refusal: a good fit refused.
- margin: ``log10(smallest score of a bad fit) - log10(largest score of a good fit)``;
  negative when they overlap.
- ``tau`` is chosen on seed 0 (the geometric mean of the worst good and the best bad fit
  when they separate, else the cut with the fewest errors, false trusts counted first).
  Seeds 1 and 2 are out of sample.

Files: ``trust_build.py`` trains and caches the networks, ``trust_checks.py`` measures them.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROWS = Path(__file__).parent / "results" / "trust" / "rows"
INF = float("inf")


def load() -> list[dict]:
    rows = [json.loads(p.read_text()) for p in sorted(ROWS.glob("*.json"))]
    for row in rows:
        row["good"] = abs(row["ratio"] - 1.0) <= 0.10 and row["field"] <= 0.30
        row["curve_at"] = {round(math.log10(one["level"])): one for one in row["curve"]}
    return rows


def _get(name):
    def read(row):
        value = row.get(name)
        return INF if value is None or value != value else float(value)

    return read


def _moved(level):
    return lambda row: row["curve_at"][level]["moved"]


def _moved_range(lo, hi):
    return lambda row: max(row["curve_at"][k]["moved"] for k in range(lo, hi + 1))


def _kappa(row):
    """The share of the error missed, from ``left`` and how fast ``e`` moves with the rows left.

    Over the stronger truncations whose ``left`` is at most 0.5: ``moved_k / left_k`` at its
    largest, times ``left``.
    """
    rates = [one["moved"] / max(one["left"], 1e-300) for k, one in row["curve_at"].items() if k > -10 and one["left"] <= 0.5]  # fmt: skip
    return row["left"] * max(rates) if rates else INF


def _equal_left(row):
    """How far ``e`` moves among the truncations that leave at most twice as much."""
    return max(one["moved"] for one in row["curve_at"].values() if one["left"] <= 2.0 * row["left"])  # fmt: skip


def _scales(row):
    near = row.get("agree_scales") or []
    return near[0]["gap"] if near else INF


def _plants(row):
    values = [v for k, v in row.items() if k.startswith("plant_") and k.endswith("_cheap")]
    return max(values) if values else INF


CHECKS = {
    "left": _get("left"),
    "moved": _get("moved"),
    "moved@1e-8": _moved(-8),
    "moved@1e-7": _moved(-7),
    "moved@1e-6": _moved(-6),
    "moved 1e-13..1e-11": _moved_range(-13, -11),
    "moved 1e-12..1e-8": _moved_range(-12, -8),
    "moved 1e-13..1e-7": _moved_range(-13, -7),
    "kappa*left": _kappa,
    "equal_left": _equal_left,
    "left_nl": _get("left_nl"),
    "nonlin": _get("nonlin"),
    "quad": _get("quad"),
    "round2": _get("round2"),
    "plant_x0": _get("plant_x0"),
    "plant_cheap_max": _plants,
    "amp_rms": _get("amp_rms"),
    "amp_2": _get("amp_2"),
    "noise_error": _get("noise_error"),
    "noise_share": _get("noise_share"),
    "agree_alt": _get("agree_alt"),
    "agree_scales": _scales,
    "half_gap": _get("half_gap"),
    "half_moved": _get("half_moved"),
    "half_left": _get("half_left"),
    "reweight": _get("reweight"),
    "left/left_fit": lambda row: row["left"] / max(row["curve_at"][-10]["left_fit"], 1e-300),
    "gain_2/gain": lambda row: _get("gain_2")(row) / row.get("gain_actual", 1.0),
    "gain_rms/gain": lambda row: _get("gain_rms")(row) / row.get("gain_actual", 1.0),
    "null_fn": _get("null_fn"),
    "null_fn6": _get("null_fn6"),
    "left*null_fn": lambda row: row["left"] * _get("null_fn")(row),
    "left*null_fn6": lambda row: row["left"] * _get("null_fn6")(row),
}
TINY = 1e-300


def cut(good: list[float], bad: list[float]) -> float:
    """The threshold from one set of fits (see the module's text)."""
    if not good and not bad:
        return 1.0
    if not bad:
        return max(good) * 10.0
    if not good:
        return min(bad) / 10.0
    worst, best = max(good), min(bad)
    if worst < best:
        return math.sqrt(max(worst, TINY) * max(best, TINY)) if best < INF else worst * 10.0
    values = sorted({v for v in good + bad if v < INF})
    cuts = [
        math.sqrt(max(a, TINY) * max(b, TINY)) for a, b in zip(values, values[1:], strict=False)
    ]
    cuts += [values[0] / 2.0, values[-1] * 2.0]

    def cost(tau):
        return (sum(v < tau for v in bad), sum(v >= tau for v in good))

    return min(cuts, key=cost)


def score_of(rule, row, tau):
    """``rule`` is ``(check,)`` or ``("left", check)`` or ``("left", "moved", check)``."""
    parts = [CHECKS[rule[-1]](row) / max(tau, TINY)]  # a check that is 0 on every fit gives tau = 0
    parts += [CHECKS[name](row) / 0.1 for name in rule[:-1]]
    return max(parts)


def counts(rule, rows, tau):
    good = [score_of(rule, row, tau) for row in rows if row["good"]]
    bad = [score_of(rule, row, tau) for row in rows if not row["good"]]
    false_trust, false_refusal = sum(s < 1.0 for s in bad), sum(s >= 1.0 for s in good)
    if good and bad and min(bad) > 0 and max(good) < INF:
        margin = math.log10(max(min(bad), TINY)) - math.log10(max(max(good), TINY))
    else:
        margin = float("nan")
    return false_trust, false_refusal, margin


def fit_rule(rule, rows):
    """``tau`` of the rule's last check from ``rows``: among the fits its other checks pass."""
    passing = [row for row in rows if all(CHECKS[name](row) < 0.1 for name in rule[:-1])]
    last = CHECKS[rule[-1]]
    return cut([last(row) for row in passing if row["good"]], [last(row) for row in passing if not row["good"]])  # fmt: skip


def name_of(row):
    if row["kind"] == "march":
        return f"{'fhn' if row['key'] == 'fitzhugh_nagumo' else 'hh'} w{row['window']}"
    return row["key"] if row["kind"] != "adam" else "heat (adam)"


def table(rows, checks=("left", "moved", "round2", "half_gap", "amp_rms", "kappa*left", "agree_alt", "plant_x0")):  # fmt: skip
    print(f"{'network':28s} {'seed':>4s} {'steps':>5s} {'true':>8s} {'ratio':>6s} {'field':>6s} good 2nd " + " ".join(f"{c[:10]:>10s}" for c in checks))  # fmt: skip
    for row in rows:
        print(
            f"{name_of(row):28s} {row['seed']:4d} {row['steps']:5d} {row['true']:8.1e} {row['ratio']:6.2f} {row['field']:6.2f} "
            f"{'yes ' if row['good'] else 'NO  '} {'y' if row['second'] else '.'}   "
            + " ".join(f"{CHECKS[c](row):10.2e}" for c in checks)
        )  # fmt: skip


def rules_table(rows, rules):
    seed0 = [row for row in rows if row["seed"] == 0]
    others = [row for row in rows if row["seed"] != 0]
    print(f"fits: seed 0: {sum(r['good'] for r in seed0)} good, {sum(not r['good'] for r in seed0)} bad;  seeds 1, 2: {sum(r['good'] for r in others)} good, {sum(not r['good'] for r in others)} bad")  # fmt: skip
    print(
        f"{'rule':44s} {'tau':>9s} | seed 0 (in sample) FT FR margin | seeds 1,2 (out) FT FR margin"
    )
    out = []
    for rule in rules:
        tau = 0.1 if rule == ("left", "moved") else fit_rule(rule, seed0)
        a, b = counts(rule, seed0, tau), counts(rule, others, tau)
        label = " & ".join(f"{name}<0.1" for name in rule[:-1]) + (" & " if len(rule) > 1 else "") + f"{rule[-1]}<tau"  # fmt: skip
        out.append((label, tau, a, b))
        print(f"{label:44s} {tau:9.2e} | {a[0]:17d} {a[1]:2d} {a[2]:6.2f} | {b[0]:15d} {b[1]:2d} {b[2]:6.2f}")  # fmt: skip
    return out


def detail(rows, check):
    """Every fit sorted by one check."""
    read = CHECKS[check]
    for row in sorted(rows, key=read):
        print(f"{read(row):10.3e} {'good' if row['good'] else 'BAD '} left {row['left']:.3f} moved {row['moved']:.3f} ratio {row['ratio']:.2f} field {row['field']:.2f} {name_of(row)} s{row['seed']} {row['steps']}")  # fmt: skip


def main():
    rows = load()
    args = sys.argv[1:] or ["table", "rules"]
    if "table" in args:
        table(rows)
    if "rules" in args:
        singles = [(name,) for name in CHECKS]
        with_left = [("left", name) for name in CHECKS if name != "left"]
        both = [("left", "moved", name) for name in ("round2", "half_gap", "amp_rms", "kappa*left", "agree_alt")]  # fmt: skip
        print("\none check")
        rules_table(rows, singles)
        print(
            "\nleft < 0.1 and one check (the current rule is the row 'left<0.1 & moved<tau' at tau = 0.1)"
        )
        rules_table(rows, [("left", "moved")])
        rules_table(rows, with_left)
        print("\nleft < 0.1, moved < 0.1 and one check")
        rules_table(rows, both)
    if "detail" in args:
        for check in args[args.index("detail") + 1 :]:
            print(f"\n{check}")
            detail(rows, check)


if __name__ == "__main__":
    main()
