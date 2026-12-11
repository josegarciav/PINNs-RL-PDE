"""D12: the runs of ``results/`` as tables, next to the published numbers.

usage: python table.py

- First table: every run group (problem, method, network): the final error of each seed, the
  error at half the steps, the steps and the training time (machine shared: a rough figure).
- Second table: per problem, the best published error and the package's best group (lowest
  median final error over its seeds), with the ratio package / published.

The published numbers are typed in ``PUBLISHED`` with their sources; the notes of the study
hold the full list.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).parent / "results"

#: problem -> [(error, source, network, optimizer, cost), ...], lowest first: published errors
#: found for the same setup. Webb et al. 2026 report 8.0e-14 on Burgers, but at nu = 0.01 with
#: periodic sides, so it is not listed there.
PUBLISHED = {
    "burgers": [
        (1.62e-8, "Kiyani et al. 2025 (arXiv 2501.16371)", "8x20 tanh, 3,021 w", "Adam + SSBroyden 30k, float64", "2,812 s, A6000"),
        (6.89e-7, "Dai et al. 2026, TINNs (arXiv 2601.20361)", "1,145 w", "Levenberg-Marquardt, 30k its", "0.75 h, A6000"),
        (4.03e-5, "Wang et al. 2025, SOAP (arXiv 2502.00604)", "PirateNet 3x256", "SOAP 1e5 steps", "4.05 h, A6000"),
        (6.7e-4, "Raissi et al. 2019 (arXiv 1711.10561)", "9x20 tanh, 3,021 w", "L-BFGS", "about 60 s, Titan X"),
    ],
    "allen_cahn": [
        (2.2e-6, "Urban et al. 2025 (arXiv 2405.04230)", "3x30 tanh, periodic inputs", "Adam 5k + SSBroyden 15k", "PC or laptop"),
        (3.48e-6, "Wang et al. 2025, SOAP (arXiv 2502.00604)", "PirateNet 3x256", "SOAP 3e5 steps", "5.83 h, A6000"),
    ],
    "convection40": [
        (1.94e-3, "Rathore et al. 2024 (arXiv 2402.01868)", "3 x (50..400) tanh", "Adam + L-BFGS + NNCG, 41k its", "Titan V"),
    ],
    "convection80": [
        (6.88e-4, "Wang et al. 2023, jaxpi (arXiv 2308.08468)", "modified MLP 4x256, periodic in x and t", "Adam", "9 min, GPU"),
    ],
    "reaction": [
        (9.92e-3, "Rathore et al. 2024 (arXiv 2402.01868)", "3 x (50..400) tanh", "Adam + L-BFGS + NNCG, 41k its", "Titan V"),
    ],
    "wave": [
        (1.20e-15, "Webb et al. 2026 (arXiv 2607.02194)", "11,225 w", "sketched Gauss-Newton, float64", "635 s, H100"),
        (6.71e-6, "Dai et al. 2026, TINNs (arXiv 2601.20361)", "1,145 w", "Levenberg-Marquardt, 30k its", "0.77 h, A6000"),
        (8.05e-6, "Wang et al. 2025, SOAP (arXiv 2502.00604)", "PirateNet 3x256", "SOAP 1e5 steps", "4.35 h, A6000"),
    ],
    "helmholtz": [
        (2.0e-9, "arXiv 2604.05230 (SPRING; NG 4.2e-9)", "4x30, 2,971 w, periodic inputs", "natural gradient, float64", "251-540 s, GPU"),
        (6e-8, "Urban et al. 2025 (arXiv 2405.04230)", "2x20 tanh, periodic inputs", "Adam 5k + SSBroyden 15k", "PC or laptop"),
    ],
    "poisson": [
        (2.4e-7, "Mueller, Zeinhofer 2023 (arXiv 2302.13163)", "1x64 tanh, 257 w", "ENGD 500 its, float64, median of 10", "43 s, laptop GPU"),
    ],
}  # fmt: skip


def load() -> dict:
    groups: dict = defaultdict(list)
    for path in sorted(RESULTS.glob("*.json")):
        if path.name.startswith("check_"):
            continue
        run = json.loads(path.read_text())
        groups[(run["problem"], run["method"], run["net"])].append(run)
    return groups


def half(run: dict) -> float:
    """The error at the reading nearest to half the steps."""
    target = run["steps"] / 2
    return min(run["curve"], key=lambda c: abs(c[0] - target))[3]


def main() -> None:
    groups = load()
    print("| Problem | Method | Net | Seeds | Final error per seed | At half the steps | Steps | Train time, s (machine shared) |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for (problem, method, net), runs in sorted(groups.items()):
        runs.sort(key=lambda r: r["seed"])
        print(
            f"| {problem} | {method} | {net} | {','.join(str(r['seed']) for r in runs)} | "
            + ", ".join(f"{r['final_error']:.1e}" for r in runs)
            + " | "
            + ", ".join(f"{half(r):.1e}" for r in runs)
            + f" | {runs[0]['steps']} | "
            + ", ".join(f"{r['train_time_s']:.0f}" for r in runs)
            + " |"
        )
    print()
    print("| Problem | Best published (source; network; optimizer; cost) | Package's best (method, net, steps; seeds) | Ratio |")  # fmt: skip
    print("|---|---|---|---|")
    by_problem: dict = defaultdict(list)
    for (problem, method, net), runs in groups.items():
        errors = [r["final_error"] for r in runs]
        by_problem[problem].append((statistics.median(errors), method, net, runs))
    for problem, entries in sorted(by_problem.items()):
        median, method, net, runs = min(entries, key=lambda e: e[0])
        errors = ", ".join(f"{r['final_error']:.1e}" for r in sorted(runs, key=lambda r: r["seed"]))
        ours = f"{median:.1e} median ({method}, {net}, {runs[0]['steps']} steps; seeds: {errors})"
        for i, (error, source, network, optimizer, cost) in enumerate(PUBLISHED.get(problem, [])):
            print(f"| {problem if i == 0 else ''} | {error:.1e} ({source}; {network}; {optimizer}; {cost}) | {ours if i == 0 else ''} | {median / error:.1e} |")  # fmt: skip
        if problem not in PUBLISHED:
            print(f"| {problem} | - | {ours} | - |")


if __name__ == "__main__":
    main()
