"""D13: the problems, the references that are not in the catalog, and the grid models.

- ``PROBLEMS[name]()``: the right problem, the one every model is measured against.
- ``WRONG[name](factor)``: the same problem with one coefficient multiplied by ``factor``;
  the initial line and the sides stay those of the right problem.
- ``burgers_reference``: Cole-Hopf for the catalog's ``burgers`` (nu = 0.01 / pi), by the
  trapezoid rule on the Gaussian's variable.
- ``GridModel``: values on a grid as a differentiable function, by cardinal B-splines of
  degree 1 (bilinear) or 3 (not-a-knot cubic), for a finite-difference solution.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from pinnrl import CustomPDE
from pinnrl.pdes.catalog import from_catalog

CUBIC = dict(
    name="Cubic reaction-diffusion with a source (manufactured)",
    equations="u_t - 0.01*u_xx + 5*u^3 - ((0.01*pi^2 - 1)*exp(-t)*sin(pi*x) + 5*exp(-3*t)*sin(pi*x)^3)",
    domain={"x": (0, 1), "t": (0, 1)},
    initial_condition="sin(pi*x)",
    boundary_conditions={"dirichlet": {"value": 0.0}},
    exact_solution="exp(-t)*sin(pi*x)",
)

PROBLEMS: dict[str, Callable[[], Any]] = {
    "heat": lambda: from_catalog("heat"),
    "burgers_tw": lambda: from_catalog("burgers_travelling_wave"),
    "burgers_shock": lambda: from_catalog("burgers"),
    "cubic": lambda: CustomPDE.from_dict(dict(CUBIC)),
    "sine_gordon": lambda: from_catalog("sine_gordon"),
    "poisson": lambda: from_catalog("poisson"),
    "heat_2d": lambda: from_catalog("heat_2d"),
}

WRONG: dict[str, Callable[[float], Any]] = {
    # alpha is only in the equation: the initial line and the sides do not use it
    "heat": lambda factor: from_catalog("heat", parameters={"alpha": 0.1 * factor}),
    # nu is also in the catalog's initial line and sides: those are written with the right 0.1
    "burgers_tw": lambda factor: from_catalog(
        "burgers_travelling_wave",
        parameters={"nu": 0.1 * factor, "c": 1.0},
        initial_condition="c*(1 - tanh(c*x/(2*0.1)))",
        exact_solution="c*(1 - tanh(c*(x - c*t)/(2*0.1)))",
    ),
}

NU = 0.01 / 3.141592653589793


def burgers_reference(x: torch.Tensor, t: torch.Tensor, nu: float = NU, nodes: int = 8001, reach: float = 14.0) -> torch.Tensor:  # fmt: skip
    """The solution of ``u_t + u u_x = nu u_xx``, ``u(x, 0) = -sin(pi x)``, by Cole-Hopf.

    ``u = -int sin(pi y) f(y) G dz / int f(y) G dz`` with ``y = x - sqrt(4 nu t) z``,
    ``f(y) = exp(-cos(pi y) / (2 pi nu))`` and ``G = exp(-z^2)``; trapezoid rule on
    ``z in [-reach, reach]`` (the integrand is analytic and decays, so it converges fast).
    """
    xs = x.double().numpy().ravel()
    ts = np.clip(t.double().numpy().ravel(), 0.0, None)
    z = np.linspace(-reach, reach, nodes)
    out = np.empty_like(xs)
    for start in range(0, xs.size, 400):
        part = slice(start, start + 400)
        y = xs[part, None] - np.sqrt(4.0 * nu * ts[part, None]) * z[None, :]
        log_weight = -np.cos(np.pi * y) / (2.0 * np.pi * nu) - z[None, :] ** 2
        weight = np.exp(log_weight - log_weight.max(axis=1, keepdims=True))
        out[part] = -(np.sin(np.pi * y) * weight).sum(1) / weight.sum(1)
    return torch.from_numpy(out).reshape(-1, 1)


def burgers_reference_hermite(x: torch.Tensor, t: torch.Tensor, nu: float = NU, order: int = 100) -> torch.Tensor:  # fmt: skip
    """The same by Gauss-Hermite quadrature: the check of ``burgers_reference``."""
    z, w = np.polynomial.hermite.hermgauss(order)
    xs, ts = x.double().numpy().ravel(), t.double().numpy().ravel()
    y = xs[:, None] - np.sqrt(4.0 * nu * ts[:, None]) * z[None, :]
    log_f = -np.cos(np.pi * y) / (2.0 * np.pi * nu)
    f = np.exp(log_f - log_f.max(axis=1, keepdims=True)) * w[None, :]
    return torch.from_numpy(-(np.sin(np.pi * y) * f).sum(1) / f.sum(1)).reshape(-1, 1)


# ------------------------------------------------------------------ a grid as a function
def _beta3(s: torch.Tensor) -> torch.Tensor:
    """The centred cubic B-spline: C2, support [-2, 2]."""
    a = s.abs()
    return ((2.0 - a).clamp_min(0.0) ** 3 - 4.0 * (1.0 - a).clamp_min(0.0) ** 3) / 6.0


def _beta3_nodes(s: torch.Tensor) -> torch.Tensor:
    """The same spline, with derivatives by automatic differentiation that are right at the nodes.

    ``_beta3`` goes through ``abs``, whose derivative at 0 is taken as 0: at a node the second
    derivative of the basis function centred there comes out as 0 where it is -2, so the
    table's ``u_xx`` is off by ``2 u / h^2`` on the node lines and right everywhere else.
    Found on 2026-12-13; ``_beta3`` is kept as it was for the results made with it.
    """
    a = s.abs()
    inner = 2.0 / 3.0 - s * s + 0.5 * s * s * a
    outer = (2.0 - a).clamp_min(0.0) ** 3 / 6.0
    return torch.where(a < 1.0, inner, outer)


def _beta1(s: torch.Tensor) -> torch.Tensor:
    """The hat function: C0, support [-1, 1]."""
    return (1.0 - s.abs()).clamp_min(0.0)


def _cubic_coefficients(values: np.ndarray) -> np.ndarray:
    """Along axis 0: the ``n + 3`` cubic B-spline coefficients through ``n + 1`` values.

    Not-a-knot ends: the third derivative is continuous at the first and last inner node,
    ``c[k-2] - 4 c[k-1] + 6 c[k] - 4 c[k+1] + c[k+2] = 0`` there.
    """
    n = values.shape[0] - 1
    matrix = np.zeros((n + 3, n + 3))
    right = np.zeros((n + 3, *values.shape[1:]))
    for k in range(n + 1):  # coefficient i sits at position i + 1
        matrix[k, k : k + 3] = (1 / 6, 4 / 6, 1 / 6)
        right[k] = values[k]
    stencil = (1.0, -4.0, 6.0, -4.0, 1.0)
    matrix[n + 1, 0:5] = stencil  # at node 1: coefficients -1 .. 3
    matrix[n + 2, n - 2 : n + 3] = stencil  # at node n - 1: coefficients n - 3 .. n + 1
    return np.linalg.solve(matrix, right)


class GridModel(torch.nn.Module):
    """``u(x, t) = sum_ij C_ij b((x - x_i) / hx) b((t - t_j) / ht)`` through values on a grid.

    ``kind="linear"`` is the bilinear interpolant (``C`` are the values); ``"cubic"`` the
    not-a-knot bicubic spline. Pure arithmetic, so ``torch.func`` differentiates it. The
    coefficients are a parameter only so that ``error_fit`` can read a dtype from the model.
    """

    def __init__(self, values: np.ndarray, bounds, kind: str = "cubic", nodes_exact: bool = False):
        super().__init__()
        self.nodes_exact = nodes_exact  # the cubic basis with derivatives right at the nodes
        nx, nt = values.shape[0] - 1, values.shape[1] - 1
        (x0, x1), (t0, t1) = bounds
        self.kind = kind
        if kind == "cubic":
            c = _cubic_coefficients(values)
            c = _cubic_coefficients(c.T).T
            first = -1
        elif kind == "linear":
            c, first = values, 0
        else:
            raise ValueError(kind)
        self.coefficients = torch.nn.Parameter(torch.tensor(c, dtype=torch.float64))
        self.register_buffer("origin", torch.tensor([x0, t0], dtype=torch.float64))
        self.register_buffer("step", torch.tensor([(x1 - x0) / nx, (t1 - t0) / nt], dtype=torch.float64))  # fmt: skip
        self.register_buffer("index_x", torch.arange(first, first + c.shape[0], dtype=torch.float64))  # fmt: skip
        self.register_buffer("index_t", torch.arange(first, first + c.shape[1], dtype=torch.float64))  # fmt: skip

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        s = (z - self.origin) / self.step
        basis = (_beta3_nodes if self.nodes_exact else _beta3) if self.kind == "cubic" else _beta1
        bx = basis(s[:, :1] - self.index_x)
        bt = basis(s[:, 1:2] - self.index_t)
        return ((bx @ self.coefficients) * bt).sum(1, keepdim=True)


def heat_by_differences(n: int, alpha: float = 0.1) -> np.ndarray:
    """The catalog's heat problem by Crank-Nicolson on ``n x n`` cells: ``(n + 1, n + 1)``, x first."""
    x = np.linspace(0.0, 1.0, n + 1)
    h = dt = 1.0 / n
    u = np.sin(np.pi * x)
    inner = n - 1
    lap = (np.diag(-2.0 * np.ones(inner)) + np.diag(np.ones(inner - 1), 1) + np.diag(np.ones(inner - 1), -1)) / h**2  # fmt: skip
    eye = np.eye(inner)
    forward = np.linalg.solve(eye - 0.5 * dt * alpha * lap, eye + 0.5 * dt * alpha * lap)
    out = np.zeros((n + 1, n + 1))
    out[:, 0] = u
    for k in range(1, n + 1):
        u = u.copy()
        u[1:-1] = forward @ u[1:-1]
        out[:, k] = u
    return out


def burgers_tw_by_lines(n: int, nu: float = 0.1, c: float = 1.0) -> np.ndarray:
    """The travelling Burgers wave by central differences on ``n`` cells in x and an accurate
    integration in time (``solve_ivp``, tolerance 1e-10), read at ``n + 1`` times: x first."""
    from scipy.integrate import solve_ivp

    x = np.linspace(-5.0, 5.0, n + 1)
    times = np.linspace(0.0, 2.0, n + 1)
    h = x[1] - x[0]

    def exact(xv, t):
        return c * (1.0 - np.tanh(c * (xv - c * t) / (2.0 * nu)))

    def rhs(t, inner):
        u = np.concatenate([[exact(x[0], t)], inner, [exact(x[-1], t)]])
        return -u[1:-1] * (u[2:] - u[:-2]) / (2 * h) + nu * (u[2:] - 2 * u[1:-1] + u[:-2]) / h**2

    solved = solve_ivp(rhs, (0.0, 2.0), exact(x[1:-1], 0.0), t_eval=times, method="LSODA", rtol=1e-10, atol=1e-12)  # fmt: skip
    out = np.empty((n + 1, n + 1))
    out[1:-1, :] = solved.y
    out[0, :], out[-1, :] = exact(x[0], times), exact(x[-1], times)
    return out


def _self_check() -> None:  # pragma: no cover - run by hand: python problems.py
    generator = torch.Generator().manual_seed(0)
    x = 2 * torch.rand(2000, 1, generator=generator, dtype=torch.float64) - 1
    t = torch.rand(2000, 1, generator=generator, dtype=torch.float64)
    a, b = burgers_reference(x, t), burgers_reference_hermite(x, t)
    c = burgers_reference(x, t, nodes=16001, reach=16.0)
    print("burgers: trapezoid vs Gauss-Hermite(100), max", float((a - b).abs().max()), "; vs finer trapezoid, max", float((a - c).abs().max()))  # fmt: skip
    pde = PROBLEMS["cubic"]()

    class Exact(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.one = torch.nn.Parameter(torch.ones((), dtype=torch.float64))

        def forward(self, z):
            return self.one * torch.exp(-z[:, 1:2]) * torch.sin(math.pi * z[:, :1])

    xs, ts = torch.rand(500, 1, dtype=torch.float64, requires_grad=True), torch.rand(500, 1, dtype=torch.float64, requires_grad=True)  # fmt: skip
    print("cubic: residual of the exact solution, max", float(pde.compute_residual(Exact(), xs, ts).abs().max()))  # fmt: skip
    from scipy.interpolate import CubicSpline

    values = heat_by_differences(16)
    model = GridModel(values, [(0.0, 1.0), (0.0, 1.0)], "cubic")
    nodes = np.linspace(0, 1, 17)
    grid = torch.tensor(np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2))
    print("grid model: at the nodes, max", float((model(grid).detach().reshape(17, 17) - torch.tensor(values)).abs().max()))  # fmt: skip
    points = torch.rand(300, 2, generator=generator, dtype=torch.float64)
    along_x = CubicSpline(nodes, values, axis=0, bc_type="not-a-knot")
    reference = np.array([CubicSpline(nodes, along_x(float(p[0])), bc_type="not-a-knot")(float(p[1])) for p in points])  # fmt: skip
    print("grid model: vs scipy's not-a-knot spline, max", float((model(points).detach().ravel() - torch.tensor(reference)).abs().max()))  # fmt: skip
    exact = np.exp(-0.1 * np.pi**2 * nodes[None, :]) * np.sin(np.pi * nodes[:, None])
    print("heat by differences, n = 16: relative error at the nodes", float(np.sqrt(((values - exact) ** 2).mean() / (exact**2).mean())))  # fmt: skip
    wave = burgers_tw_by_lines(64)
    xw, tw = np.linspace(-5, 5, 65), np.linspace(0, 2, 65)
    exact = 1.0 - np.tanh((xw[:, None] - tw[None, :]) / 0.2)
    print("burgers wave by lines, n = 64: relative error at the nodes", float(np.sqrt(((wave - exact) ** 2).mean() / (exact**2).mean())))  # fmt: skip


if __name__ == "__main__":
    torch.set_num_threads(1)
    _self_check()
