"""Is a method's late error a jitter that averages out in the solution, where it did not in
the weights (finding 62)?

usage: uv run python tail.py PROBLEM METHOD STEPS EVERY [SEED]

Every 5 steps the network is read on the grading grid, and two tail averages of those
readings are kept, with a = 20 and a = 4:

    ubar_k = ubar_{k-1} + (u_theta_k - ubar_{k-1}) / max(1, k / a)      (k counts readings)

- ubar: the mean of u over about the last 1/a of the run. It is not a network.
- With e_k = b + n_k (a part b that stays, a part n_k that changes sign from step to step),
  the mean over N readings has error near sqrt(b^2 + n^2 / N): far below the error of
  u_theta_k if the error is jitter, level with it if it is a bias, above it if the error
  is still falling and the mean lags.

At every reading of ``run.py``'s METHOD (by steps): the relative error of u_theta, of the
two tail averages, and of the mean of the readings since the last table row.

Writes ``results/tail/PROBLEM_METHOD_SEED.json`` and prints the table.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import run as d10  # noqa: E402

STRIDE = 5
TAILS = (20.0, 4.0)

if __name__ == "__main__":
    problem, method = sys.argv[1], sys.argv[2]
    steps, every = float(sys.argv[3]), float(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    table = []

    class Probe(d10.StepClock):
        def tick(self, force=False):
            before = len(self.curve)
            out = super().tick(force)
            if not hasattr(self, "means"):
                self.means, self.count = [None] * len(TAILS), 0
                self.block, self.block_n = None, 0
            if not force and int(out) % STRIDE == 0:
                with torch.no_grad():
                    u = self.model(self.points)[:, 0].numpy()
                self.count += 1
                for i, a in enumerate(TAILS):
                    if self.means[i] is None:
                        self.means[i] = u.copy()
                    else:
                        self.means[i] += (u - self.means[i]) / max(1.0, self.count / a)
                self.block = u.copy() if self.block is None else self.block + u
                self.block_n += 1
            if len(self.curve) > before and self.block_n:

                def error(v):
                    return float(np.linalg.norm(v - self.values) / self.norm)

                row = (
                    *self.curve[-1],
                    *(error(m) for m in self.means),
                    error(self.block / self.block_n),
                )
                table.append(row)
                print(f"{row[0]:>7.0f}" + "".join(f"{v:>12.2e}" for v in row[1:]), flush=True)
                self.block, self.block_n = None, 0
            return out

    print(f"{'step':>7}{'u_theta':>12}{'last 1/20':>12}{'last 1/4':>12}{'this row':>12}")
    d10.StepClock = Probe
    d10.run_one(problem, method, seed, steps, 32, 3, every, by_steps=True)
    out = Path(__file__).parent / "results" / "tail"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{problem}_{method.replace('@', '_').replace('+', '_')}_{seed}.json"
    (out / name).write_text(json.dumps({"problem": problem, "method": method, "table": table}))
