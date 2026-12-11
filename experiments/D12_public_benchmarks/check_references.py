"""D12: how accurate are the references the networks are scored against?

usage: python check_references.py [--kdv]

- Allen-Cahn: the Fourier solve repeated on 512 to 4,096 points and at a looser tolerance,
  compared on the 512 by 201 test grid (relative L2 of the difference).
- KdV (only with ``--kdv``): the same with the points and the time step halved or doubled.
- Burgers: the Cole-Hopf quadrature at three resolutions. It converges spectrally, so the
  difference between resolutions is its error.
- Every problem with a closed form: the residual of the package's equation at the exact
  solution, by autograd in float64 (it should be at rounding).

Writes ``results/check_references.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).parent))
import problems  # noqa: E402

from pinnrl.benchmarks.reference import burgers_cole_hopf  # noqa: E402


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class Exact(torch.nn.Module):
    """The exact solution of ``pde`` as a model, so its residual can be taken."""

    def __init__(self, pde) -> None:
        super().__init__()
        self.pde, self.dim = pde, int(pde.dimension)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pde.exact_solution(inputs[:, : self.dim], inputs[:, self.dim : self.dim + 1])


def main() -> None:
    out: dict = {}
    # Allen-Cahn: 1024, 2048 (the reference), 4096 points; and a looser tolerance
    fields = {}
    for n in (512, 1024, 2048, 4096):
        x, t, u = problems.allen_cahn_spectral(n)
        fields[n] = u[:: n // 512]
    _, _, loose = problems.allen_cahn_spectral(2048, rtol=1e-9)
    out["allen_cahn"] = {
        "512 vs 4096": rel(fields[512], fields[4096]),
        "1024 vs 4096": rel(fields[1024], fields[4096]),
        "2048 vs 4096": rel(fields[2048], fields[4096]),
        "rtol 1e-9 vs 1e-12 at 2048": rel(loose[::4], fields[2048]),
        "max abs 2048 vs 4096": float(np.abs(fields[2048] - fields[4096]).max()),
    }
    print("allen_cahn", out["allen_cahn"], flush=True)
    if "--kdv" in sys.argv:  # points and time step, each halved or doubled
        coarse = problems.kdv_spectral(512, dt=1e-5)[2]
        fine = problems.kdv_spectral(1024, dt=1e-5)[2][::2]
        finer_dt = problems.kdv_spectral(1024, dt=5e-6)[2][::2]
        out["kdv"] = {
            "512 vs 1024 points": rel(coarse, fine),
            "dt 1e-5 vs 5e-6 at 1024": rel(fine, finer_dt),
            "mass drift": float(np.abs(fine.mean(0) - fine.mean(0)[0]).max()),
            "energy drift": float(np.abs((fine**2).mean(0) / (fine**2).mean(0)[0] - 1).max()),
        }
        print("kdv", out["kdv"], flush=True)
    # Burgers: quadrature resolution and window
    x, t = np.linspace(-1.0, 1.0, 256), np.linspace(0.0, 0.99, 100)
    nu = 0.01 / np.pi
    a = burgers_cole_hopf(x[:, None], t[None, :], nu, n_quad=12001, z_max=15.0)
    b = burgers_cole_hopf(x[:, None], t[None, :], nu, n_quad=24001, z_max=20.0)
    c = burgers_cole_hopf(x[:, None], t[None, :], nu, n_quad=6001, z_max=15.0)
    out["burgers"] = {
        "12001/15 vs 24001/20": rel(a, b),
        "6001/15 vs 24001/20": rel(c, b),
        "max abs": float(np.abs(a - b).max()),
    }
    print("burgers", out["burgers"], flush=True)
    # closed forms: the residual of the package's equation at the exact solution
    for name in ("convection30", "reaction", "wave", "helmholtz", "poisson", "heat"):
        pde = problems.PROBLEMS[name]["pde"]()
        points, reference = problems.PROBLEMS[name]["grid"]()
        gen = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(points), generator=gen)[:2000]
        z = torch.as_tensor(points[idx], dtype=torch.float64)
        dim = int(pde.dimension)

        pde.derivatives = "autograd"
        x_, t_ = z[:, :dim].clone().requires_grad_(True), z[:, dim : dim + 1].clone().requires_grad_(True)  # fmt: skip
        r = pde.compute_residual(Exact(pde), x_, t_)
        grid_gap = float((pde.exact_solution(z[:, :dim], z[:, dim : dim + 1])[:, 0] - torch.as_tensor(reference[idx])).abs().max())  # fmt: skip
        out[name] = {"max residual at exact": float(r.abs().max()), "exact vs grid": grid_gap}
        print(name, out[name], flush=True)
    (problems.RESULTS / "check_references.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
