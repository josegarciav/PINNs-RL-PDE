"""The error of a trained network, measured without the exact solution.

The error ``e = u_theta - u`` solves, to first order, the equation linearized about the
network, with the network's own residual as the source and its misfit on the data as the
data:

    L e = r,    L = sum_a c_a(x, t) d^a,    c_a = d f / d (d^a u)  at u_theta

- ``r``: the residual of ``u_theta``, exact by automatic differentiation.
- ``c_a``: the partial derivative of the equation's formula ``f`` with respect to each
  derivative of ``u`` it uses, at the network's values. One backward pass, no code per
  equation.
- The data of ``e``: ``u_theta`` minus the given values on the initial line and the sides;
  on periodic sides, the network's own jump from one end to the other.

``L e = r`` is linear even when the equation is not, and it only has to be solved roughly:
its answer is a measurement, not the solution. Here it is discretized by second-order
differences on ``n x n`` cells, the time direction by the trapezoid rule, and solved as one
sparse system. The same solve on ``n / 2`` cells is the check: where the two disagree the
grid does not resolve the error and the measurement is not to be trusted.

The defect equation solved by finite differences after training is in Krasowski et al.,
"Building Trust in PINNs: Error Estimation through Finite Difference Methods" (2026,
arXiv:2603.15526), for linear equations with the data built in. This module linearizes
about the network, so nonlinear equations and systems are covered, takes the data's misfit
as the data, and adds the second grid.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from pinnrl.training.least_squares import Linearization, _multi_indices, _TaylorModel

#: Derivatives looked for in the equations: up to this total order in (x, t).
_SEARCH_ORDER = 4


@dataclass
class ErrorMap:
    """A measured error field on a grid of ``(n + 1) x (n + 1)`` nodes.

    Attributes:
        x: The nodes in space, ``(n + 1,)``.
        t: The nodes in time, ``(n + 1,)``.
        error: The measured ``u_theta - u``, ``(fields, n + 1, n + 1)``, time first.
        solution: The network on the nodes, same shape.
        residual: The equations' residual on the nodes, ``(equations, n + 1, n + 1)``.
        relative_error: ``rms(error) / rms(solution - error)``, the measured relative
            L2 error.
        spread: ``rms(error - error on n / 2 cells) / rms(error)`` on the coarse nodes;
            ``None`` without the check.
        trusted: Whether ``spread`` is under the tolerance (``True`` without the check).
    """

    x: np.ndarray
    t: np.ndarray
    error: np.ndarray
    solution: np.ndarray
    residual: np.ndarray
    relative_error: float
    spread: float | None
    trusted: bool

    @property
    def corrected(self) -> np.ndarray:
        """``solution - error``: the network with its measured error taken off."""
        return self.solution - self.error


def _difference(n: int, h: float, order: int) -> np.ndarray:
    """The ``order``-th derivative on ``n + 1`` equally spaced nodes, second-order accurate.

    Centred where the stencil fits, shifted inwards at the two ends.
    """
    width = order + 1 + order % 2
    matrix = np.zeros((n + 1, n + 1))
    for j in range(n + 1):
        start = min(max(j - width // 2, 0), n + 1 - width)
        offsets = np.arange(start, start + width) - j
        powers = np.array(
            [[o**p / math.factorial(p) for o in offsets] for p in range(width)], dtype=float
        )
        unit = np.zeros(width)
        unit[order] = 1.0
        matrix[j, start : start + width] = np.linalg.solve(powers, unit) / h**order
    return matrix


def _data(pde: Any, points: torch.Tensor, outputs: int) -> tuple[torch.Tensor, list[str]]:
    """The given values on the initial line and the sides, and each field's kind of sides.

    The values are right at the ``points`` that lie on the initial line or on a dirichlet
    side. A field's sides are ``"dirichlet"`` (values on both) or ``"periodic"``.
    """

    class _Holder:  # takes what ``build_in`` would give a network
        conditions: Any = None
        built_in: Any = None

    holder = _Holder()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # corners and odd orders: not this function's subject
        try:
            held = pde.build_in(holder)
        except ValueError:
            held = {"initial": False, "sides": []}
    per_field = getattr(pde, "_conditions_per_field", None)
    if per_field is not None:
        conditions = per_field()
        given_kinds = [set(conditions.get(field) or {}) for field in pde.fields]
    else:
        given_kinds = [set(pde.boundary_conditions or {})] * outputs
    kinds = []
    for f in range(outputs):
        side = held["sides"][f] if f < len(held["sides"]) else None
        if side == (True, True):
            kinds.append("dirichlet")
        elif f < len(given_kinds) and given_kinds[f] == {"periodic"}:
            kinds.append("periodic")
    if not held["initial"] or len(kinds) != outputs:
        raise NotImplementedError(
            "error_map needs an initial condition and, for every field, dirichlet values on "
            f"both sides or periodic sides; this problem gives {held} and {given_kinds}."
        )
    zero = torch.zeros(points.shape[0], outputs, dtype=points.dtype)
    return holder.conditions(points, zero), kinds


def _solve(pde: Any, model: Any, lin: Linearization, n: int) -> dict[str, np.ndarray]:
    """One solve of ``L e = r`` on ``n x n`` cells."""
    dtype = lin._dtype
    (x_lo, x_hi), (t_lo, t_hi) = pde.domain[0], pde.time_domain
    x = torch.linspace(float(x_lo), float(x_hi), n + 1, dtype=torch.float64)
    t = torch.linspace(float(t_lo), float(t_hi), n + 1, dtype=torch.float64)
    nodes = n + 1
    points = torch.stack([x.repeat(nodes), t.repeat_interleave(nodes)], dim=1).to(dtype)

    # The network's jet, the residual on it, and the residual's derivative by each entry.
    alphas = _multi_indices(2, _SEARCH_ORDER)
    jet = lin._jet(points, alphas).detach()
    stand_in = _TaylorModel(lambda _call, _points: (alphas, jet))
    residual = pde.compute_residual(stand_in, points[:, :1], points[:, 1:])
    (_, _, leaf), *more = stand_in.calls
    if more:  # pragma: no cover - no equation of the package does
        raise NotImplementedError("error_map needs equations that evaluate the network once.")
    fields, equations = jet.shape[1], residual.shape[1]
    if fields != equations:  # pragma: no cover - CustomPDE asks for one equation per field
        raise NotImplementedError(
            f"error_map needs as many equations as fields; got {equations} and {fields}."
        )
    by_equation = [
        torch.autograd.grad(residual[:, m].sum(), leaf, retain_graph=True)[0]
        for m in range(equations)
    ]
    # (equations, points, fields, derivatives)
    coefficient = torch.stack(by_equation).detach().double().numpy()
    scale = np.abs(coefficient).max() + 1e-300
    kept = {(0, 0): None, (1, 0): 1, (2, 0): 2, (0, 1): None}
    for a, alpha in enumerate(alphas):
        if alpha not in kept and np.abs(coefficient[..., a]).max() > 1e-12 * scale:
            raise NotImplementedError(
                "error_map covers equations of first order in time and up to second order "
                f"in space, without mixed derivatives; this one uses the derivative {alpha} "
                "of (x, t)."
            )
    index = {alpha: alphas.index(alpha) for alpha in kept}

    def on_grid(values: np.ndarray) -> np.ndarray:  # (points, ...) -> (time, space, ...)
        return values.reshape(nodes, nodes, *values.shape[1:])

    c = {alpha: on_grid(np.moveaxis(coefficient[..., a], 1, 0)) for alpha, a in index.items()}
    # c[alpha][k, j, m, f]: equation m, field f, node j at time level k
    r = on_grid(residual.detach().double().numpy())  # [k, j, m]
    u = on_grid(jet[:, :, alphas.index((0, 0))].double().numpy())  # [k, j, f]
    given, kinds = _data(pde, points, fields)
    misfit = u - on_grid(given.detach().double().numpy())

    h = (float(x_hi) - float(x_lo)) / n
    dt = (float(t_hi) - float(t_lo)) / n
    d1, d2 = _difference(n, h, 1), _difference(n, h, 2)
    # Per node: the nodes of its stencil, the weights for d/dx and d2/dx2, and where the
    # node itself is among them. On periodic sides node 0 reaches back to node n - 1.
    stencil = []
    for j in range(nodes):
        near = np.nonzero(np.abs(d1[j]) + np.abs(d2[j]))[0]
        stencil.append((near, d1[j, near], d2[j, near], near == j))
    wrapped = (
        np.array([n - 1, 0, 1]),
        np.array([-0.5, 0.0, 0.5]) / h,
        np.array([1.0, -2.0, 1.0]) / h**2,
        np.array([False, True, False]),
    )
    # The network is not periodic, so neither is its error: e(x_0 - h) = e(x_{n-1}) + shift,
    # with shift = u_theta(x_0 - h) - u_theta(x_{n-1}), the solution being periodic.
    before = torch.stack([torch.full_like(t, float(x_lo) - h), t], dim=1).to(dtype)
    with torch.no_grad():
        shift = model(before).double().numpy() - u[:, n - 1, :]  # [k, f]

    def unknown(f: int, k: int, j: Any) -> Any:
        return (f * nodes + k) * nodes + j

    rows: list[Any] = []
    cols: list[Any] = []
    vals: list[Any] = []
    rhs = np.zeros(fields * nodes * nodes)
    row = 0

    def put(i: int, columns: Any, values: Any) -> None:
        columns = np.atleast_1d(columns)
        rows.append(np.full(columns.shape, i))
        cols.append(columns)
        vals.append(np.broadcast_to(values, columns.shape))

    for f in range(fields):  # the data: the initial line and the sides
        for j in range(nodes):
            put(row, unknown(f, 0, j), 1.0)
            rhs[row] = misfit[0, j, f]
            row += 1
        for k in range(1, nodes):
            if kinds[f] == "periodic":  # the solution is the same at both ends
                put(row, np.array([unknown(f, k, n), unknown(f, k, 0)]), np.array([1.0, -1.0]))
                rhs[row] = u[k, n, f] - u[k, 0, f]
                row += 1
                continue
            for j in (0, n):
                put(row, unknown(f, k, j), 1.0)
                rhs[row] = misfit[k, j, f]
                row += 1
    for m in range(equations):  # the equations, between two time levels (trapezoid rule)
        first = 0 if kinds[m] == "periodic" else 1  # equation m takes the nodes field m leaves
        for k in range(n):
            for j in range(first, n):
                rhs[row] = 0.5 * (r[k, j, m] + r[k + 1, j, m])
                for f in range(fields):
                    around = j == 0 and kinds[f] == "periodic"
                    near, by_x, by_xx, here = wrapped if around else stencil[j]
                    mass = 0.5 * (c[(0, 1)][k, j, m, f] + c[(0, 1)][k + 1, j, m, f]) / dt
                    for level, sign in ((k, -1.0), (k + 1, 1.0)):
                        space = c[(1, 0)][level, j, m, f] * by_x + c[(2, 0)][level, j, m, f] * by_xx
                        if around:
                            rhs[row] -= 0.5 * space[0] * shift[level, f]
                        space[here] += c[(0, 0)][level, j, m, f]
                        values = 0.5 * space
                        values[here] += sign * mass
                        put(row, unknown(f, level, near), values)
                row += 1
    size = fields * nodes * nodes
    matrix = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)
    ).tocsc()
    e = spsolve(matrix, rhs).reshape(fields, nodes, nodes)
    return {
        "x": x.numpy(),
        "t": t.numpy(),
        "error": e,
        "solution": np.moveaxis(u, 2, 0),
        "residual": np.moveaxis(r, 2, 0),
    }


def error_map(
    pde: Any, model: Any, n: int = 64, check: bool = True, tolerance: float = 0.5
) -> ErrorMap:
    """Measure the error of ``model`` on ``pde`` by a coarse solve, without the exact solution.

    The equation is linearized about the network and solved for the error on ``n x n``
    cells by finite differences, with the network's residual as the source and its misfit
    on the initial line and the sides as the data (see the module's text). With ``check``
    the same solve on ``n / 2`` cells gives ``spread``; the map is ``trusted`` when the two
    differ by less than ``tolerance`` of the error's size.

    Covers problems in one space dimension and time: first order in time, up to second
    order in space, any number of fields, with an initial condition and, per field,
    dirichlet values on both sides (in the loss or built in) or periodic sides.

    Args:
        pde: The problem.
        model: The trained network.
        n: Cells per direction; even when ``check`` is on.
        check: Solve on ``n / 2`` cells too and compare.
        tolerance: The largest ``spread`` of a trusted map.

    Raises:
        NotImplementedError: For a problem outside the cases above.
    """
    if int(getattr(pde, "_n_physical", pde.dimension)) != 1 or int(pde.dimension) != 1:
        raise NotImplementedError("error_map covers one space dimension and time.")
    t_lo, t_hi = (float(v) for v in pde.time_domain)
    if not t_hi > t_lo:
        raise NotImplementedError("error_map covers problems with a time direction.")
    if n < 4 or (check and n % 2):
        raise ValueError("n must be at least 4, and even when check is on.")
    lin = Linearization(pde, model)
    fine = _solve(pde, model, lin, n)
    spread = None
    if check:
        coarse = _solve(pde, model, lin, n // 2)
        on_coarse = fine["error"][:, ::2, ::2]
        size = float(np.sqrt(np.mean(on_coarse**2))) + 1e-300
        spread = float(np.sqrt(np.mean((on_coarse - coarse["error"]) ** 2))) / size
    error, solution = fine["error"], fine["solution"]
    truth = float(np.sqrt(np.mean((solution - error) ** 2))) + 1e-300
    return ErrorMap(
        x=fine["x"],
        t=fine["t"],
        error=error,
        solution=solution,
        residual=fine["residual"],
        relative_error=float(np.sqrt(np.mean(error**2))) / truth,
        spread=spread,
        trusted=spread is None or spread < tolerance,
    )
