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

``L`` is the equation to first order in ``e``, so a large error of a nonlinear equation is
measured only roughly. ``again`` says how roughly: the corrected field ``u_theta - e`` is put
back into the equation, with the derivatives of ``e`` taken as the solve took them, and
measured the same way. For a linear equation nothing is left; for a nonlinear one what is
left is of second order in the error, and ``again`` is its size over the size of ``e``.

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

from pinnrl.analysis._jumps import derivative_jumps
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
        again: The corrected field ``solution - error`` measured the same way, over the size
            of ``error``: nothing for a linear equation, and for a nonlinear one about the
            share of the error that the linearization misses. ``None`` when not asked for.
        jumps: The share of a derivative's change along straight lines that the next
            derivative does not account for, for the highest derivatives the equation uses.
            Zero for a smooth model; about 1 for a ReLU network in an equation of second
            order, whose residual by automatic differentiation is not the function's.
    """

    x: np.ndarray
    t: np.ndarray
    error: np.ndarray
    solution: np.ndarray
    residual: np.ndarray
    relative_error: float
    spread: float | None
    trusted: bool
    again: float | None = None
    jumps: float = 0.0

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


def _solve(pde: Any, model: Any, lin: Linearization, n: int, again: bool = False) -> dict[str, Any]:
    """One solve of ``L e = r`` on ``n x n`` cells; with ``again``, a second one about ``u - e``."""
    dtype = lin._dtype
    (x_lo, x_hi), (t_lo, t_hi) = pde.domain[0], pde.time_domain
    x = torch.linspace(float(x_lo), float(x_hi), n + 1, dtype=torch.float64)
    t = torch.linspace(float(t_lo), float(t_hi), n + 1, dtype=torch.float64)
    nodes = n + 1
    points = torch.stack([x.repeat(nodes), t.repeat_interleave(nodes)], dim=1).to(dtype)
    alphas = _multi_indices(2, _SEARCH_ORDER)
    kept = {(0, 0): None, (1, 0): 1, (2, 0): 2, (0, 1): None}
    index = {alpha: alphas.index(alpha) for alpha in kept}

    def evaluate(jet: torch.Tensor, at: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """The residual on a jet and its derivative by each entry of the jet.

        Shapes ``(points, equations)`` and ``(points, equations, fields, derivatives)``.
        """
        stand_in = _TaylorModel(lambda _call, _points: (alphas, jet))
        residual = pde.compute_residual(stand_in, at[:, :1], at[:, 1:])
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
        coefficient = torch.stack(by_equation, dim=1).detach().double().numpy()
        scale = np.abs(coefficient).max() + 1e-300
        for a, alpha in enumerate(alphas):
            if alpha not in kept and np.abs(coefficient[..., a]).max() > 1e-12 * scale:
                raise NotImplementedError(
                    "error_map covers equations of first order in time and up to second order "
                    f"in space, without mixed derivatives; this one uses the derivative {alpha} "
                    "of (x, t)."
                )
        return residual.detach().double().numpy(), coefficient

    # The network's jet, the residual on it, and the residual's derivative by each entry.
    jet = lin._jet(points, alphas).detach()
    residual, coefficient = evaluate(jet, points)
    fields = equations = jet.shape[1]

    def on_grid(values: np.ndarray) -> np.ndarray:  # (points, ...) -> (time, space, ...)
        return values.reshape(nodes, nodes, *values.shape[1:])

    c = {alpha: on_grid(coefficient[..., a]) for alpha, a in index.items()}
    # c[alpha][k, j, m, f]: equation m, field f, node j at time level k
    r = on_grid(residual)  # [k, j, m]
    whole = on_grid(jet.double().numpy())  # [k, j, f, derivative]
    u = whole[..., index[(0, 0)]]  # [k, j, f]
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

    def system(ends: Any, misfit: np.ndarray, jump: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Assemble and solve.

        ``ends[s] = (r, c)`` at the start (s = 0) and the end (s = 1) of each time step:
        ``r[k, j, m]`` and ``c[alpha][k, j, m, f]`` for step ``k``.
        """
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
                    rhs[row] = jump[k, f]
                    row += 1
                    continue
                for j in (0, n):
                    put(row, unknown(f, k, j), 1.0)
                    rhs[row] = misfit[k, j, f]
                    row += 1
        (r0, c0), (r1, c1) = ends
        for m in range(equations):  # the equations, between two time levels (trapezoid rule)
            first = 0 if kinds[m] == "periodic" else 1  # equation m takes the nodes field m leaves
            for k in range(n):
                for j in range(first, n):
                    rhs[row] = 0.5 * (r0[k, j, m] + r1[k, j, m])
                    for f in range(fields):
                        around = j == 0 and kinds[f] == "periodic"
                        near, by_x, by_xx, here = wrapped if around else stencil[j]
                        mass = 0.5 * (c0[(0, 1)][k, j, m, f] + c1[(0, 1)][k, j, m, f]) / dt
                        for level, sign, at in ((k, -1.0, c0), (k + 1, 1.0, c1)):
                            space = at[(1, 0)][k, j, m, f] * by_x + at[(2, 0)][k, j, m, f] * by_xx
                            if around:
                                rhs[row] -= 0.5 * space[0] * shift[level, f]
                            space[here] += at[(0, 0)][k, j, m, f]
                            values = 0.5 * space
                            values[here] += sign * mass
                            put(row, unknown(f, level, near), values)
                    row += 1
        size = fields * nodes * nodes
        matrix = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)
        ).tocsc()
        return spsolve(matrix, rhs).reshape(fields, nodes, nodes)

    ends = [(r[:-1], {a: v[:-1] for a, v in c.items()}), (r[1:], {a: v[1:] for a, v in c.items()})]
    e = system(ends, misfit, u[:, n, :] - u[:, 0, :], shift)
    biggest = np.abs(coefficient).max() + 1e-300
    result = {
        "x": x.numpy(),
        "t": t.numpy(),
        "error": e,
        "solution": np.moveaxis(u, 2, 0),
        "residual": np.moveaxis(r, 2, 0),
        "used": [
            alpha
            for alpha, a in index.items()
            if np.abs(coefficient[..., a]).max() > 1e-12 * biggest
        ],  # fmt: skip
    }
    if again:
        # The corrected field u - e: its derivatives are the network's, less the differences
        # of e that the solve itself used, so a linear equation leaves nothing.
        ef = np.moveaxis(e, 0, 2)  # [k, j, f]
        e_x = np.einsum("ij,kjf->kif", d1, ef)
        e_xx = np.einsum("ij,kjf->kif", d2, ef)
        for f in range(fields):
            if kinds[f] == "periodic":
                behind = ef[:, n - 1, f] + shift[:, f]
                e_x[:, 0, f] = (ef[:, 1, f] - behind) / (2 * h)
                e_xx[:, 0, f] = (behind - 2 * ef[:, 0, f] + ef[:, 1, f]) / h**2
        e_t = (ef[1:] - ef[:-1]) / dt  # one per time step
        grid = on_grid(points.double().numpy())
        second = []
        for side in (0, 1):
            moved = whole[side : side + n].copy()
            moved[..., index[(0, 0)]] -= ef[side : side + n]
            moved[..., index[(1, 0)]] -= e_x[side : side + n]
            moved[..., index[(2, 0)]] -= e_xx[side : side + n]
            moved[..., index[(0, 1)]] -= e_t
            flat = torch.as_tensor(moved.reshape(n * nodes, fields, len(alphas)), dtype=dtype)
            at = torch.as_tensor(grid[side : side + n].reshape(n * nodes, 2), dtype=dtype)
            left, by = evaluate(flat, at)
            second.append(
                (
                    left.reshape(n, nodes, equations),
                    {
                        alpha: by[..., a].reshape(n, nodes, equations, fields)
                        for alpha, a in index.items()
                    },
                )
            )
        nothing = np.zeros_like(misfit)
        result["again"] = system(second, nothing, nothing[:, 0, :], nothing[:, 0, :])
    return result


def error_map(
    pde: Any,
    model: Any,
    n: int = 64,
    check: bool = True,
    tolerance: float = 0.5,
    again: bool = True,
) -> ErrorMap:
    """Measure the error of ``model`` on ``pde`` by a coarse solve, without the exact solution.

    The equation is linearized about the network and solved for the error on ``n x n``
    cells by finite differences, with the network's residual as the source and its misfit
    on the initial line and the sides as the data (see the module's text). With ``check``
    the same solve on ``n / 2`` cells gives ``spread``; the map is ``trusted`` when the two
    differ by less than ``tolerance`` of the error's size. With ``again`` the corrected
    field is measured once more, which says whether the error is small enough for the
    linearization.

    Covers problems in one space dimension and time: first order in time, up to second
    order in space, any number of fields, with an initial condition and, per field,
    dirichlet values on both sides (in the loss or built in) or periodic sides.

    Args:
        pde: The problem.
        model: The trained network.
        n: Cells per direction; even when ``check`` is on.
        check: Solve on ``n / 2`` cells too and compare.
        tolerance: The largest ``spread`` of a trusted map.
        again: Measure the corrected field too (``ErrorMap.again``); about half as long again.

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
    fine = _solve(pde, model, lin, n, again=again)
    spread = None
    if check:
        coarse = _solve(pde, model, lin, n // 2)
        on_coarse = fine["error"][:, ::2, ::2]
        size = float(np.sqrt(np.mean(on_coarse**2))) + 1e-300
        spread = float(np.sqrt(np.mean((on_coarse - coarse["error"]) ** 2))) / size
    error, solution = fine["error"], fine["solution"]
    truth = float(np.sqrt(np.mean((solution - error) ** 2))) + 1e-300
    size = float(np.sqrt(np.mean(error**2)))
    x_lo, x_hi = (float(v) for v in pde.domain[0])
    box = [(x_lo, x_hi), (t_lo, t_hi)]
    return ErrorMap(
        x=fine["x"],
        t=fine["t"],
        error=error,
        solution=solution,
        residual=fine["residual"],
        relative_error=size / truth,
        spread=spread,
        trusted=spread is None or spread < tolerance,
        again=float(np.sqrt(np.mean(fine["again"] ** 2))) / (size + 1e-300) if again else None,
        jumps=derivative_jumps(lin, box, fine["used"]),
    )
