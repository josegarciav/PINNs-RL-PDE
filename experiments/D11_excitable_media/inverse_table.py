"""D11, inverse: the table of every run in ``results/inverse``.

usage: python inverse_table.py

One line per run: the estimate of ``a`` (gNa over 120) and ``b`` (gK over 36), their errors
in percent, the misfit at the sensors and the cost (forward solves, or steps of
Levenberg-Marquardt).
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "results" / "inverse"


def line(name, a, b, cost, more=""):
    ok = "within 5 %" if abs(a - 1) <= 0.05 and abs(b - 1) <= 0.05 else "OUTSIDE 5 %"
    print(f"{name:52s} a {a:8.4f} b {b:8.4f}  error % {100 * (a - 1):+8.2f} {100 * (b - 1):+8.2f}  {ok:11s}  {cost:22s} {more}")  # fmt: skip


def main():
    for file in ("classical.json", "unknown_start_classical.json"):
        path = OUT / file
        if path.exists():
            for key, fit in json.loads(path.read_text()).items():
                more = f"chi2 {fit['chi2']:.0f}/{fit['rows']}" + (f" t0 {fit['estimate'][2]:+.3f} ms" if len(fit["estimate"]) > 2 else "")  # fmt: skip
                line(f"{file[:-5]} {key}", fit["estimate"][0], fit["estimate"][1], f"{fit['solves']} solves", more)  # fmt: skip
    for path in sorted(OUT.glob("single_*.json")):
        run = json.loads(path.read_text())
        last = run["curve"][-1]
        line(path.stem, last["a"], last["b"], f"{last['step']} LM steps", f"misfit {last['misfit_mV']:.2f} mV, V error {last['errors'][0]:.1e}")  # fmt: skip
        marks = [row for row in run["curve"] if row["step"] in (100, 200, 300, 400, 500, 700, 1000)]
        print(
            "      " + "  ".join(f"{row['step']}: {row['a']:.3f} {row['b']:.3f}" for row in marks)
        )
    for path in sorted(OUT.glob("march_carry_*.json")):
        run = json.loads(path.read_text())
        for p, one in enumerate(run["passes"]):
            line(f"{path.stem} pass {p}", *one["estimate"], f"{one['lm_steps'] * (p + 1)} LM steps", f"misfit {one['misfit_mV']:.2f} mV, V error {one['errors'][0]:.1e}")  # fmt: skip
            print("      per window: " + "  ".join(f"{row['a']:.3f} {row['b']:.3f}" for row in one["rows"]))  # fmt: skip
    for path in sorted(OUT.glob("march_forward_*.json")):
        run = json.loads(path.read_text())
        print(f"{path.stem:52s} march against the method of lines at the sensors: rms {run['rms_mV']:.3f} mV, {run['lm_steps']} LM steps")  # fmt: skip


if __name__ == "__main__":
    main()
