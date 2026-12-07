"""What a method's late error is made of: the error in u next to the residuals it is fitting.

usage: uv run python late.py PROBLEM METHOD STEPS EVERY [SEED]

Runs ``run.py``'s method by steps and, at every reading, also records on fixed points the
root mean square of the equation's residual (20,000 uniform points), of the misfit on the
initial line and of the misfit on the sides (2,000 points each). Two methods at the same
error in u with different residuals differ in where that error sits: an error with a small
residual lies in the directions the equation barely sees.

Writes ``results/late/PROBLEM_METHOD_SEED.json`` and prints the table.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import run as d10  # noqa: E402

problem, method = sys.argv[1], sys.argv[2]
steps, every = float(sys.argv[3]), float(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
spec = d10.PROBLEMS[problem]
(x0, x1), (t0, t1) = spec["x"], spec["t"]
fixed = torch.Generator().manual_seed(77)
rand = lambda n: torch.rand(n, dtype=torch.float64, generator=fixed)  # noqa: E731
inside = torch.stack([x0 + (x1 - x0) * rand(20000), t0 + (t1 - t0) * rand(20000)], 1)
start = torch.stack([x0 + (x1 - x0) * rand(2000), torch.full((2000,), t0).double()], 1)
side = torch.where(torch.arange(2000) % 2 == 0, x0, x1).double()
sides = torch.stack([side, t0 + (t1 - t0) * rand(2000)], 1)
table = []


def rms(v):
    return float(v.pow(2).mean().sqrt())


class Probe(d10.StepClock):
    def tick(self, force=False):
        before = len(self.curve)
        out = super().tick(force)
        if len(self.curve) > before:
            equation = rms(d10.residual_values(problem, self.model, inside))
            with torch.no_grad():
                first = rms(self.model(start)[:, 0] - spec["initial"](start[:, 0]))
                edge = rms(self.model(sides)[:, 0] - spec["boundary"](sides[:, 0], sides[:, 1]))
            table.append((*self.curve[-1], equation, first, edge))
        return out


d10.StepClock = Probe
run = d10.run_one(problem, method, seed, steps, 32, 3, every, by_steps=True)
out = Path(__file__).parent / "results" / "late"
out.mkdir(parents=True, exist_ok=True)
name = f"{problem}_{method.replace('@', '_').replace('+', '_')}_{seed}.json"
(out / name).write_text(json.dumps({"problem": problem, "method": method, "table": table}))
print(f"{'step':>7}{'error in u':>12}{'equation':>12}{'initial':>12}{'sides':>12}")
for row in table:
    print(f"{row[0]:>7.0f}" + "".join(f"{v:>12.2e}" for v in row[1:]))
