"""D11's three problems, each as a ``CustomPDE`` with a classical reference solution.

A ladder to the Hodgkin-Huxley cable equation:

    nagumo            u_t = u_xx + u (1 - u)(u - a)                       one front, exact
    fitzhugh_nagumo   v_t = v_xx + v (v - a)(1 - v) - w,  w_t = eps (v - gamma w)      a pulse
    hodgkin_huxley    C V_t = (r / 2R) V_xx - I_Na - I_K - I_L,  three gate equations   a pulse

- The references are by the method of lines: second-order differences on a fine grid in
  space, an implicit integrator in time (``solve_ivp``, BDF, tolerances 1e-9 and 1e-11).
- Every problem is written with the package's expressions: no code per equation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import diags, eye, kron

from pinnrl import CustomPDE


@dataclass
class Reference:
    """Fields on a grid: ``u[k, i, j]`` is field ``k`` at ``x[i]``, ``t[j]``."""

    x: np.ndarray
    t: np.ndarray
    u: np.ndarray

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The fields at scattered points, ``(N, fields)``: linear interpolation on the grid."""
        points = np.stack([x.detach().cpu().numpy().ravel(), t.detach().cpu().numpy().ravel()], 1)
        columns = [
            RegularGridInterpolator((self.x, self.t), field, bounds_error=False, fill_value=None)(
                points
            )
            for field in self.u
        ]
        return torch.as_tensor(np.stack(columns, axis=1), dtype=x.dtype, device=x.device)


def _lines(reaction, diffusion, x, t, initial, rtol=1e-9, atol=1e-11) -> np.ndarray:
    """Method of lines with zero-flux ends: ``y_t = diffusion_k (y_k)_xx + reaction(y)``.

    ``initial`` is ``(fields, nx)``; returns ``(fields, nx, nt)``.
    """
    fields, nx = initial.shape
    h = x[1] - x[0]
    main = -2.0 * np.ones(nx)
    upper, lower = np.ones(nx - 1), np.ones(nx - 1)
    upper[0], lower[-1] = 2.0, 2.0  # a mirror node at each end: zero flux
    second = diags([lower, main, upper], [-1, 0, 1]) / h**2
    pattern = kron(np.ones((fields, fields)), eye(nx)) + kron(eye(fields), abs(second))

    def rhs(_t, y):
        y = y.reshape(fields, nx)
        out = reaction(y)
        for k, d in enumerate(diffusion):
            if d:
                out[k] += d * (second @ y[k])
        return out.ravel()

    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        initial.ravel(),
        t_eval=t,
        method="BDF",
        rtol=rtol,
        atol=atol,
        jac_sparsity=pattern,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.reshape(fields, nx, len(t))


# ---------------------------------------------------------------------------- Nagumo
NAGUMO = dict(a=0.25, x0=20.0, x=(0.0, 100.0), t=(0.0, 100.0))


def nagumo(t=None, initial=None) -> CustomPDE:
    """One front with an exact form: ``u = 1 / (1 + exp((x - x0 - c t) / sqrt(2)))``.

    - ``c = (1 - 2a) / sqrt(2)``: the front's speed. Its width (10 to 90 %) is 6.2, 6 % of
      the domain.
    - ``t``, ``initial``: a window of time and the field at its start, ``u0(x) -> (N, 1)``,
      in place of the whole time domain and the problem's initial condition (``march.py``).
    """
    p = NAGUMO
    return CustomPDE(
        "u_t - u_xx - u*(1 - u)*(u - a)",
        domain={"x": p["x"], "t": t or p["t"]},
        parameters={"a": p["a"], "x0": p["x0"], "c": (1 - 2 * p["a"]) / math.sqrt(2)},
        initial_condition=initial or "1/(1 + exp((x - x0)/sqrt(2)))",
        boundary_conditions={"dirichlet": {"type": "exact"}},
        exact_solution="1/(1 + exp((x - x0 - c*t)/sqrt(2)))",
        name="Nagumo front",
    )


# ------------------------------------------------------------------- FitzHugh-Nagumo
FHN = dict(a=0.1, eps=0.01, gamma=0.5, x=(0.0, 150.0), t=(0.0, 150.0), width=5.0)


@cache
def fitzhugh_nagumo_reference(nx: int = 6001, nt: int = 301) -> Reference:
    p = FHN
    x = np.linspace(*p["x"], nx)
    t = np.linspace(*p["t"], nt)
    initial = np.stack([np.exp(-((x / p["width"]) ** 2)), np.zeros(nx)])

    def reaction(y):
        v, w = y
        return np.stack([v * (v - p["a"]) * (1 - v) - w, p["eps"] * (v - p["gamma"] * w)])

    return Reference(x, t, _lines(reaction, (1.0, 0.0), x, t, initial))


def fitzhugh_nagumo(t=None, initial=None) -> CustomPDE:
    """A pulse: the front of ``v`` and, behind it, the slow recovery ``w`` that ends it.

    - ``v``: the excitation, started by a bump at the left end. ``w``: the recovery, slower
      by ``eps = 0.01``. No flux of ``v`` at the ends; ``w`` has no condition in space.
    """
    p = FHN
    return CustomPDE(
        ["v_t - v_xx - v*(v - a)*(1 - v) + w", "w_t - eps*(v - gamma*w)"],
        fields=["v", "w"],
        domain={"x": p["x"], "t": t or p["t"]},
        parameters={k: p[k] for k in ("a", "eps", "gamma", "width")},
        initial_condition=initial or {"v": "exp(-(x/width)^2)", "w": "0*x"},
        boundary_conditions={"v": {"neumann": {"value": 0.0}}},
        exact_solution=fitzhugh_nagumo_reference(),
        name="FitzHugh-Nagumo pulse",
    )


# -------------------------------------------------------------------- Hodgkin-Huxley
#: The squid axon at 6.3 C (Hodgkin and Huxley, 1952), rest at -65 mV. Units: mV, ms, cm,
#: mS/cm^2, uF/cm^2. ``D = r / (2 R C)`` with radius 0.0238 cm and 35.4 ohm cm.
HH = dict(
    C=1.0, gNa=120.0, gK=36.0, gL=0.3, ENa=50.0, EK=-77.0, EL=-54.387,
    D=0.0238 / (2 * 35.4) * 1e3, rest=-65.0, x=(0.0, 6.0), t=(0.0, 4.5), kick=80.0, width=0.3,
)  # fmt: skip


def _rates(V):
    """The six rate functions, 1/ms. ``V`` in mV; works on numpy arrays and floats."""
    exp = np.exp
    return dict(
        am=0.1 * (V + 40.0) / (1.0 - exp(-(V + 40.0) / 10.0)),
        bm=4.0 * exp(-(V + 65.0) / 18.0),
        ah=0.07 * exp(-(V + 65.0) / 20.0),
        bh=1.0 / (1.0 + exp(-(V + 35.0) / 10.0)),
        an=0.01 * (V + 55.0) / (1.0 - exp(-(V + 55.0) / 10.0)),
        bn=0.125 * exp(-(V + 65.0) / 80.0),
    )


def hh_rest() -> dict[str, float]:
    """The gates at rest: ``m = am / (am + bm)`` at ``V = rest``, and so on."""
    r = _rates(HH["rest"])
    return {g: float(r["a" + g] / (r["a" + g] + r["b" + g])) for g in "mhn"}


@cache
def hodgkin_huxley_reference(nx: int = 1201, nt: int = 301) -> Reference:
    p = HH
    x = np.linspace(*p["x"], nx)
    t = np.linspace(*p["t"], nt)
    rest = hh_rest()
    V0 = p["rest"] + p["kick"] * np.exp(-((x / p["width"]) ** 2))
    initial = np.stack([V0] + [np.full(nx, rest[g]) for g in "mhn"])

    def reaction(y):
        V, m, h, n = y
        r = _rates(V)
        ionic = (
            p["gNa"] * m**3 * h * (V - p["ENa"])
            + p["gK"] * n**4 * (V - p["EK"])
            + p["gL"] * (V - p["EL"])
        )
        return np.stack(
            [
                -ionic / p["C"],
                r["am"] * (1 - m) - r["bm"] * m,
                r["ah"] * (1 - h) - r["bh"] * h,
                r["an"] * (1 - n) - r["bn"] * n,
            ]
        )

    return Reference(x, t, _lines(reaction, (p["D"], 0.0, 0.0, 0.0), x, t, initial))


def hodgkin_huxley(t=None, initial=None) -> CustomPDE:
    """The cable equation of the squid axon: a pulse of 100 mV travelling at about 1.2 cm/ms.

    - ``V``: the membrane potential, mV. ``m``, ``h``, ``n``: the gates of the sodium and
      potassium currents, between 0 and 1, each with its own equation in time at every x.
    - Started by a bump of 80 mV at the left end, the gates at rest. No flux of ``V`` at the
      ends; the gates have no condition in space.
    - ``scales``: the network predicts ``(V + 65) / 100`` and the gates as they are.
    """
    p = HH
    rest = hh_rest()
    am, bm = "0.1*(V + 40)/(1 - exp(-(V + 40)/10))", "4*exp(-(V + 65)/18)"
    ah, bh = "0.07*exp(-(V + 65)/20)", "1/(1 + exp(-(V + 35)/10))"
    an, bn = "0.01*(V + 55)/(1 - exp(-(V + 55)/10))", "0.125*exp(-(V + 65)/80)"
    return CustomPDE(
        [
            "V_t - D*V_xx + (gNa*m^3*h*(V - ENa) + gK*n^4*(V - EK) + gL*(V - EL))/C",
            f"m_t - ({am})*(1 - m) + ({bm})*m",
            f"h_t - ({ah})*(1 - h) + ({bh})*h",
            f"n_t - ({an})*(1 - n) + ({bn})*n",
        ],
        fields=["V", "m", "h", "n"],
        domain={"x": p["x"], "t": t or p["t"]},
        parameters={
            k: p[k]
            for k in ("C", "gNa", "gK", "gL", "ENa", "EK", "EL", "D", "rest", "kick", "width")
        },  # fmt: skip
        initial_condition=initial
        or {
            "V": "rest + kick*exp(-(x/width)^2)",
            "m": f"{rest['m']!r} + 0*x",
            "h": f"{rest['h']!r} + 0*x",
            "n": f"{rest['n']!r} + 0*x",
        },
        boundary_conditions={"V": {"neumann": {"value": 0.0}}},
        exact_solution=hodgkin_huxley_reference(),
        scales={"V": (-65.0, 100.0)},
        name="Hodgkin-Huxley cable",
    )


PROBLEMS = {
    "nagumo": nagumo,
    "fitzhugh_nagumo": fitzhugh_nagumo,
    "hodgkin_huxley": hodgkin_huxley,
}
