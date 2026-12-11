"""D12's problems: benchmark setups from the PINN literature, each with its test grid.

Every entry of ``PROBLEMS`` gives

- ``pde()``: the problem as the package sees it (a catalogue entry where the setup matches
  exactly, a ``CustomPDE`` otherwise);
- ``grid()``: the published test grid as ``(points, reference)``, ``points`` of shape
  ``(N, inputs)`` in the order the network takes them and ``reference`` of shape ``(N,)``;
- ``linear``: whether the equation is linear in ``u`` (the last layer is then solved from the
  first step, ``warm_steps: 0``, as ``docs/training.md`` says);
- ``source``: where the setup comes from.

References without a closed form (Allen-Cahn, KdV) are Fourier pseudo-spectral solves,
checked by refinement in ``check_references.py`` and cached under ``results/``.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from pinnrl import CustomPDE
from pinnrl.benchmarks.reference import burgers_cole_hopf
from pinnrl.pdes.catalog import from_catalog

RESULTS = Path(__file__).parent / "results"
PI = math.pi


def _mesh(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points ``(x_i, t_j)`` in the order of ``u[i, j].ravel()``."""
    X, T = np.meshgrid(x, t, indexing="ij")
    return np.stack([X.ravel(), T.ravel()], axis=1)


# ------------------------------------------------------------------ spectral references
def allen_cahn_spectral(n: int = 2048, nt: int = 201, rtol: float = 1e-12) -> tuple:
    """``u_t = 1e-4 u_xx - 5 u^3 + 5 u`` on ``[-1, 1)``, periodic, ``u0 = x^2 cos(pi x)``.

    Fourier collocation on ``n`` points, DOP853 in time. Returns ``x (n,), t (nt,), u (n, nt)``.
    """
    x = -1.0 + 2.0 * np.arange(n) / n
    k = PI * np.fft.rfftfreq(n, 1.0 / n)  # wavenumbers of period 2
    t = np.linspace(0.0, 1.0, nt)

    def rhs(_t, u):
        return 1e-4 * np.fft.irfft(-(k**2) * np.fft.rfft(u), n) - 5.0 * u**3 + 5.0 * u

    sol = solve_ivp(rhs, (0.0, 1.0), x**2 * np.cos(PI * x), t_eval=t, method="DOP853", rtol=rtol, atol=rtol * 1e-2)  # fmt: skip
    if not sol.success:
        raise RuntimeError(sol.message)
    return x, t, sol.y


def kdv_spectral(n: int = 1024, nt: int = 201, dt: float = 1e-5) -> tuple:
    """``u_t + u u_x + 0.022^2 u_xxx = 0`` on ``[-1, 1)``, periodic, ``u0 = cos(pi x)``.

    Fourier collocation with the dispersion taken exactly (an integrating factor) and the
    classical Runge-Kutta scheme of order 4 on what is left, at the fixed step ``dt``.
    Returns ``x (n,), t (nt,), u (n, nt)``.
    """
    mu2 = 0.022**2
    x = -1.0 + 2.0 * np.arange(n) / n
    k = PI * np.fft.rfftfreq(n, 1.0 / n)
    k[-1] = 0.0 if n % 2 == 0 else k[-1]  # the unpaired mode carries no odd derivative
    t = np.linspace(0.0, 1.0, nt)
    per = round((t[1] - t[0]) / dt)
    dt = (t[1] - t[0]) / per
    half, full = np.exp(1j * mu2 * k**3 * dt / 2), np.exp(1j * mu2 * k**3 * dt)

    def nonlinear(u_hat):
        u = np.fft.irfft(u_hat, n)
        return -0.5j * k * np.fft.rfft(u * u)

    u_hat = np.fft.rfft(np.cos(PI * x))
    out = np.empty((n, nt))
    out[:, 0] = np.cos(PI * x)
    for j in range(1, nt):
        for _ in range(per):
            a = nonlinear(u_hat)
            b = nonlinear(half * (u_hat + 0.5 * dt * a))
            c = nonlinear(half * u_hat + 0.5 * dt * b)
            d = nonlinear(full * u_hat + dt * half * c)
            u_hat = full * u_hat + dt / 6.0 * (full * a + 2.0 * half * (b + c) + d)
        out[:, j] = np.fft.irfft(u_hat, n)
    return x, t, out


def _cached(name: str, make) -> tuple:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"reference_{name}.npz"
    if not path.exists():
        x, t, u = make()
        np.savez(path, x=x, t=t, u=u)
    data = np.load(path)
    return data["x"], data["t"], data["u"]


# ------------------------------------------------------------------------- the problems
def burgers():
    """Raissi, Perdikaris and Karniadakis (2019): the catalogue's entry, unchanged."""
    return from_catalog("burgers")


@cache
def burgers_grid():
    """256 points on [-1, 1] by 100 times 0, 0.01, ..., 0.99 (the grid of ``burgers_shock.mat``)."""
    x, t = np.linspace(-1.0, 1.0, 256), np.linspace(0.0, 0.99, 100)
    u = burgers_cole_hopf(x[:, None], t[None, :], 0.01 / PI, n_quad=12001, z_max=15.0)
    return _mesh(x, t), u.ravel()


def allen_cahn():
    """``u_t - 1e-4 u_xx + 5 u^3 - 5 u = 0``, periodic: Raissi et al. (2019), jaxpi, PirateNets."""
    return CustomPDE(
        "u_t - eps2*u_xx + 5*u^3 - 5*u",
        domain={"x": (-1, 1), "t": (0, 1)},
        parameters={"eps2": 1e-4},
        initial_condition="x^2*cos(pi*x)",
        boundary_conditions={"periodic": {}},
        name="Allen-Cahn (periodic)",
    )


@cache
def allen_cahn_grid():
    """512 points on [-1, 1) by 201 times on [0, 1] (the grid of ``AC.mat`` / jaxpi)."""
    x, t, u = _cached("allen_cahn", lambda: allen_cahn_spectral(4096))
    step = len(x) // 512
    return _mesh(x[::step], t), u[::step].ravel()


def kdv():
    """``u_t + u u_x + 0.022^2 u_xxx = 0``, periodic, ``u0 = cos(pi x)``: jaxpi, PirateNets."""
    return CustomPDE(
        "u_t + u*u_x + mu2*u_xxx",
        domain={"x": (-1, 1), "t": (0, 1)},
        parameters={"mu2": 0.022**2},
        initial_condition="cos(pi*x)",
        boundary_conditions={"periodic": {}},
        name="KdV (Zabusky-Kruskal)",
    )


@cache
def kdv_grid():
    """512 points on [-1, 1) by 201 times on [0, 1] (jaxpi's grid)."""
    x, t, u = _cached("kdv", lambda: kdv_spectral(1024))
    step = len(x) // 512
    return _mesh(x[::step], t), u[::step].ravel()


def convection(beta: float):
    """``u_t + beta u_x = 0`` on ``[0, 2 pi] x [0, 1]``, ``u0 = sin x``, periodic.

    Krishnapriyan et al. (2021) for beta = 30 to 50; Rathore et al. (2024) for beta = 40;
    jaxpi's advection for beta = 80.
    """
    return from_catalog(
        "convection",
        domain={"x": (0, 2 * PI), "t": (0, 1)},
        parameters={"v": float(beta)},
        initial_condition="sin(x)",
        exact_solution="sin(x - v*t)",
    )


def convection_grid(beta: float):
    """256 points on [0, 2 pi) by 100 times on [0, 1] (Krishnapriyan et al.'s grid)."""
    x, t = np.linspace(0.0, 2 * PI, 256, endpoint=False), np.linspace(0.0, 1.0, 100)
    points = _mesh(x, t)
    return points, np.sin(points[:, 0] - beta * points[:, 1])


def reaction():
    """``u_t = 5 u (1 - u)``, a Gaussian at the start, periodic: Krishnapriyan et al. (2021)."""
    h = "exp(-(x - pi)^2/(2*(pi/4)^2))"
    return CustomPDE(
        "u_t - rho*u*(1 - u)",
        domain={"x": (0, 2 * PI), "t": (0, 1)},
        parameters={"rho": 5.0},
        initial_condition=h,
        boundary_conditions={"periodic": {}},
        exact_solution=f"{h}*exp(rho*t)/({h}*exp(rho*t) + 1 - {h})",
        name="Reaction (logistic)",
    )


@cache
def reaction_grid():
    x, t = np.linspace(0.0, 2 * PI, 256, endpoint=False), np.linspace(0.0, 1.0, 100)
    points = _mesh(x, t)
    h = np.exp(-((points[:, 0] - PI) ** 2) / (2 * (PI / 4) ** 2))
    e = np.exp(5.0 * points[:, 1])
    return points, h * e / (h * e + 1 - h)


def wave(mode: int = 4):
    """``u_tt = 4 u_xx`` on the unit square, ``u0 = sin(pi x) + 0.5 sin(mode pi x)``, at rest.

    mode 4: Wang, Yu and Perdikaris (the tangent-kernel paper) and the SOAP paper; mode 5:
    Rathore et al. (2024); mode 3: PINNsFormer.
    """
    return from_catalog(
        "wave",
        parameters={"c": 2.0},
        initial_condition=f"sin(pi*x) + 0.5*sin({mode}*pi*x)",
        exact_solution=f"sin(pi*x)*cos(2*pi*t) + 0.5*sin({mode}*pi*x)*cos({2 * mode}*pi*t)",
    )


def wave_grid(mode: int = 4):
    """A uniform 201 by 201 grid on the unit square."""
    x, t = np.linspace(0.0, 1.0, 201), np.linspace(0.0, 1.0, 201)
    points = _mesh(x, t)
    X, T = points[:, 0], points[:, 1]
    u = np.sin(PI * X) * np.cos(2 * PI * T) + 0.5 * np.sin(mode * PI * X) * np.cos(2 * mode * PI * T)  # fmt: skip
    return points, u


def helmholtz():
    """``u_xx + u_yy + u = q`` on ``[-1, 1]^2``, ``u = sin(pi x) sin(4 pi y)``, zero on the sides.

    Wang, Teng and Perdikaris (2021); also the low-wavenumber case of Urban et al. (2025).
    """
    return CustomPDE(
        "u_xx + u_yy + k^2*u - (k^2 - pi^2 - 16*pi^2)*sin(pi*x)*sin(4*pi*y)",
        domain={"x": (-1, 1), "y": (-1, 1)},
        parameters={"k": 1.0},
        boundary_conditions={"dirichlet": {"value": 0.0}},
        exact_solution="sin(pi*x)*sin(4*pi*y)",
        name="Helmholtz (1, 4)",
    )


@cache
def helmholtz_grid():
    """A uniform 201 by 201 grid on the square; the network's third input (time) is 0."""
    x = np.linspace(-1.0, 1.0, 201)
    X, Y = np.meshgrid(x, x, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    return points, np.sin(PI * points[:, 0]) * np.sin(4 * PI * points[:, 1])


def poisson():
    """``-(u_xx + u_yy) = 2 pi^2 sin(pi x) sin(pi y)`` on the unit square: the catalogue's entry.

    Mueller and Zeinhofer (2023), energy natural gradient descent.
    """
    return from_catalog("poisson")


@cache
def poisson_grid():
    x = np.linspace(0.0, 1.0, 201)
    X, Y = np.meshgrid(x, x, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    return points, np.sin(PI * points[:, 0]) * np.sin(PI * points[:, 1])


def heat():
    """``u_t = u_xx / 4`` on the unit square, ``u0 = sin(pi x)``: Mueller and Zeinhofer (2023)."""
    return from_catalog("heat", parameters={"alpha": 0.25})


@cache
def heat_grid():
    x, t = np.linspace(0.0, 1.0, 201), np.linspace(0.0, 1.0, 201)
    points = _mesh(x, t)
    return points, np.exp(-0.25 * PI**2 * points[:, 1]) * np.sin(PI * points[:, 0])


PROBLEMS = {
    "burgers": dict(pde=burgers, grid=burgers_grid, linear=False, source="Raissi et al. 2019"),
    "allen_cahn": dict(
        pde=allen_cahn, grid=allen_cahn_grid, linear=False, source="Raissi et al. 2019; jaxpi"
    ),  # fmt: skip
    "kdv": dict(pde=kdv, grid=kdv_grid, linear=False, source="jaxpi; PirateNets"),
    "convection30": dict(
        pde=lambda: convection(30),
        grid=lambda: convection_grid(30),
        linear=True,
        source="Krishnapriyan et al. 2021",
    ),  # fmt: skip
    "convection40": dict(
        pde=lambda: convection(40),
        grid=lambda: convection_grid(40),
        linear=True,
        source="Rathore et al. 2024",
    ),  # fmt: skip
    "convection50": dict(
        pde=lambda: convection(50),
        grid=lambda: convection_grid(50),
        linear=True,
        source="Krishnapriyan et al. 2021; PINNsFormer",
    ),  # fmt: skip
    "convection80": dict(
        pde=lambda: convection(80),
        grid=lambda: convection_grid(80),
        linear=True,
        source="jaxpi (advection)",
    ),  # fmt: skip
    "reaction": dict(
        pde=reaction, grid=reaction_grid, linear=False, source="Krishnapriyan et al. 2021"
    ),  # fmt: skip
    "wave": dict(
        pde=lambda: wave(4),
        grid=lambda: wave_grid(4),
        linear=True,
        source="Wang, Yu, Perdikaris 2022; SOAP paper",
    ),  # fmt: skip
    "wave5": dict(
        pde=lambda: wave(5), grid=lambda: wave_grid(5), linear=True, source="Rathore et al. 2024"
    ),  # fmt: skip
    "helmholtz": dict(
        pde=helmholtz, grid=helmholtz_grid, linear=True, source="Wang, Teng, Perdikaris 2021"
    ),  # fmt: skip
    "poisson": dict(pde=poisson, grid=poisson_grid, linear=True, source="Mueller, Zeinhofer 2023"),
    "heat": dict(pde=heat, grid=heat_grid, linear=True, source="Mueller, Zeinhofer 2023"),
}
