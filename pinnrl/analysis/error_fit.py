"""The error of a trained network, fitted in a basis of random features.

The network plus a correction should satisfy the problem. With the correction a sum of
fixed features ``phi_k`` and the rows of the loss linearized about the network,

    u = u_theta + sum_k c_k phi_k,    rows(c) = r + J c,    c = argmin_c |r + J c|^2

    e = u_theta - u = -sum_k c_k phi_k

- ``r``: the rows of the problem's loss at the network: the equation's residual, and the
  misfit on the boundary, the initial line and the observations.
- ``J``: the derivative of the rows with respect to ``c`` at ``c = 0``. It is the equation
  linearized about the network, applied to each feature, with the same conditions. It
  comes from :class:`~pinnrl.training.least_squares.Linearization`: no code per equation.
- ``phi_k``: ``tanh(w_k . s + b_k)`` with ``s`` the point scaled to ``[-1, 1]`` in each
  direction and ``w_k``, ``b_k`` drawn once, uniform in ``[-scale, scale]``.
- ``e``: the measured error. One linear least-squares solve gives it.

The check is the share of the rows the correction leaves, on rows it was not fitted to:

    left = |r' + J' c| / |r'|

A correction that removes the rows has found the error; one that leaves half of them has
not, and ``left`` is about the share of the error that is missed. The scale of the features
is the one, of those tried, with the smallest ``left``.

A second check is for an equation that lets a large error cost little residual, as the
place of a soliton does. The solve is repeated without its ten times weakest directions
(singular values under ``1e-9`` of the largest in place of ``1e-10``):

    moved = |e - e'| / |e|

A measured error that moves with them hangs on rows that hardly determine it.

The third check measures again. The network with its measured error taken off is measured
the same way, on other points with other features:

    again = |e_2| / |e|

- ``e_2``: the measured error of ``u_theta - e``. Were ``e`` exact it would be zero.
- What the first solve got wrong is still in ``u_theta - e``, whatever the cause: features
  too coarse, or an error too large for the linearized equation. ``again`` is about the
  share of ``e`` that is wrong, point by point.
- It cannot see what no row determines (a pressure fixed up to a constant): the second
  round is as blind to it as the first. ``moved`` is the check for that.

The fourth is of the model, not of the fit. Both measurements start from the residual that
automatic differentiation gives, which is not the function's when the model has kinks:

    jumps = the share of a derivative's change along straight lines
            that the integral of the next derivative does not account for

- Zero for a smooth model; about 1 for a ReLU network in an equation of second order.

The fit is trusted when ``again``, ``moved`` and ``jumps`` are all under the tolerance. That
rule was fixed before its test (experiment D13, case 7): on 205 measurements of models not
seen before, none was trusted while more than 25 % off, and the worst trusted one was off by
5 %. ``left`` is reported and chooses the scale and the features; the rule it was part of
(``left`` and ``moved``) trusted 27 of those measurements wrongly.

When the first fit leaves more than the tolerance (``left``), a second one lets half of the
features take the network's output as well as the point,

    phi_k = tanh(w_k . s + v_k . u_theta(s) + b_k)

- ``v_k``: drawn as ``w_k`` is; ``u_theta`` scaled to ``[-1, 1]`` per field.
- A correction can then be as sharp as the network: the error of a front that is a little
  out of place is ``shift * u_x``, thin in ``s`` and smooth in ``(s, u_theta)``.
- It has half as many features again, is fitted on twice the points, and is kept when its
  ``left`` is the smaller.

It needs no grid, so it covers any number of space dimensions, any order and any boundary
condition the loss has. The first fit finds errors that are smooth on the scale of the
domain; the second one also those that follow a front of the network. Where neither
resolves the error ``left`` says so; :func:`pinnrl.analysis.error_map` solves the same
equation on a grid for problems in one space dimension. For a nonlinear equation both are
first order in the error.

A second network trained on the error equation is the correction step of multi-stage
networks (Wang and Lai, 2024, J. Comput. Phys. 504) and multi-level networks (Aldirany
et al., 2024, Comput. Methods Appl. Mech. Engrg. 419); a linear solve over random features
is the random feature method (Chen et al., 2022, J. Mach. Learn. 1). Here the two are one
solve, used as a measurement, with the rows left as its check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from pinnrl.analysis._jumps import derivative_jumps
from pinnrl.training.least_squares import Linearization


class _Corrected(torch.nn.Module):
    """``u_theta + sum_k c_k phi_k``: the trained network and a linear head on fixed features.

    Only the head is a parameter: the network is held outside the module's registry, so a
    Jacobian with respect to this module's parameters is the Jacobian with respect to ``c``.
    Where data are built into the network's output, ``u = g + d N``, the correction goes
    inside, ``u = g + d (N + sum_k c_k phi_k)``, and the data still hold. Where the network's
    inputs are periodic, the features take the same cosines and sines, so the correction is
    periodic too.
    """

    _base: Any
    periodic: Any
    embed: Any
    low: torch.Tensor
    span: torch.Tensor
    weights: torch.Tensor
    shifts: torch.Tensor
    through: torch.Tensor | None
    output_low: torch.Tensor
    output_span: torch.Tensor

    def __init__(self, base: Any, low: torch.Tensor, span: torch.Tensor, outputs: int, features: int, scale: float, seed: int, output: tuple[torch.Tensor, torch.Tensor] | None = None):  # fmt: skip
        """Draw the features.

        ``output``: the network's lowest value and its range, per field. When given, the
        first half of the features also take the network's output, scaled by the two.
        """
        super().__init__()
        object.__setattr__(self, "_base", base)
        generator = torch.Generator().manual_seed(seed)
        dtype, device = low.dtype, low.device
        #: The network's periodic input columns, and its map to cosines and sines.
        self.periodic = getattr(base, "periodic", None)
        object.__setattr__(self, "embed", getattr(base, "embed", None) if self.periodic else None)
        inputs = low.numel() + len(self.periodic or ())
        weights = scale * (2.0 * torch.rand(features, inputs, generator=generator) - 1.0)
        shifts = scale * (2.0 * torch.rand(features, generator=generator) - 1.0)
        self.register_buffer("low", low)
        self.register_buffer("span", span)
        self.register_buffer("weights", weights.to(device, dtype))
        self.register_buffer("shifts", shifts.to(device, dtype))
        self.register_buffer("through", None)
        if output is not None:
            through = scale * (2.0 * torch.rand(features, outputs, generator=generator) - 1.0)
            through[(features + 1) // 2 :] = 0.0
            self.register_buffer("through", through.to(device, dtype))
            self.register_buffer("output_low", output[0])
            self.register_buffer("output_span", output[1])
        self.head = torch.nn.Linear(features, outputs, bias=False, device=device, dtype=dtype)
        torch.nn.init.zeros_(self.head.weight)
        #: What the problem's loss leaves out because the network holds it exactly.
        self.built_in = getattr(base, "built_in", None)

    def basis(self, z: torch.Tensor) -> torch.Tensor:
        """The features at the points ``z``: ``(N, features)``."""
        scaled = 2.0 * (z - self.low) / self.span - 1.0
        if self.embed is not None:
            scaled = self.embed(z, scaled)  # periodic columns as cosines and sines
        inside = scaled @ self.weights.T + self.shifts
        if self.through is not None:
            own = 2.0 * (self._base(z) - self.output_low) / self.output_span - 1.0
            inside = inside + own @ self.through.T
        return torch.tanh(inside)

    def correction(self, z: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        """``sum_k c_k phi_k`` as it enters the output: times ``d`` where data are built in."""
        raw = self.basis(z) @ coefficients.T
        conditions = getattr(self._base, "conditions", None)
        if conditions is None:
            return raw
        return conditions(z, raw) - conditions(z, torch.zeros_like(raw))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self._base(z) + self.correction(z, self.head.weight)


class _Frozen:
    """``u_theta - e``: the network with a measured error taken off, as a fixed function."""

    def __init__(self, corrected: _Corrected, coefficients: torch.Tensor):
        self.corrected, self.coefficients = corrected, coefficients
        self.conditions = getattr(corrected._base, "conditions", None)
        self.built_in = getattr(corrected._base, "built_in", None)
        self.periodic = corrected.periodic
        self.embed = corrected.embed

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        return self.corrected._base(z) + self.corrected.correction(z, self.coefficients.to(z.dtype))  # fmt: skip


@dataclass
class ErrorFit:
    """A measured error, as a function and on a sample of points.

    Attributes:
        relative_error: ``rms(error) / rms(solution - error)`` on the sample: the measured
            relative L2 error.
        left: The share of the loss's rows the correction leaves, on rows it was not
            fitted to. About the share of the error that is missed.
        moved: The share of the measured error that changes when the solve drops its ten
            times weakest directions.
        again: The error of the network with ``error`` taken off, measured the same way on
            other points with other features, over the first: ``|e_2| / |e|``. About the
            share of ``error`` that is wrong, at every point.
        jumps: The share of a derivative's change along straight lines that the next
            derivative does not account for, for the highest derivatives the loss uses.
            Zero for a smooth model; about 1 for a ReLU network in an equation of second
            order, whose residual by automatic differentiation is not the function's.
        trusted: ``again``, ``moved`` and ``jumps`` are below the tolerance.
        scale: The scale of the features that was kept.
        output_features: The fit that was kept is the second one, whose features also take
            the network's output.
        points: The sample, ``(N, inputs)``: space, then time.
        error: The measured ``u_theta - u`` on the sample, ``(N, fields)``.
        solution: The network on the sample, ``(N, fields)``.
        tried: ``left`` for every scale tried.
        tried_output: The same for the second fit; empty when it was not made.
    """

    relative_error: float
    left: float
    trusted: bool
    scale: float
    points: torch.Tensor
    error: torch.Tensor
    solution: torch.Tensor
    tried: dict[float, float] = field(default_factory=dict)
    moved: float = 0.0
    again: float = 0.0
    jumps: float = 0.0
    output_features: bool = False
    tried_output: dict[float, float] = field(default_factory=dict)
    _corrected: Any = field(default=None, repr=False)
    _coefficients: Any = field(default=None, repr=False)

    def at(self, points: torch.Tensor) -> torch.Tensor:
        """The measured error ``u_theta - u`` at ``points`` (``(N, inputs)``, space then time)."""
        corrected = self._corrected
        z = points.to(corrected.low.device, corrected.low.dtype)
        with torch.no_grad():
            return -corrected.correction(z, self._coefficients.to(z.dtype))

    def corrected(self, points: torch.Tensor) -> torch.Tensor:
        """The network minus its measured error at ``points``."""
        z = points.to(self._corrected.low.device, self._corrected.low.dtype)
        with torch.no_grad():
            return self._corrected._base(z) - self.at(points)


#: The boundary and initial points of the fit and of the check: not those of any training.
_EPOCH = 1_000_003


def _rows(pde: Any, corrected: _Corrected, n_rows: int, draw: int) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """``r`` and ``J`` with respect to the head, on points of draw number ``draw``."""
    pde._points_epoch = _EPOCH + draw
    getattr(pde, "_fixed_points", {}).clear()
    torch.manual_seed(_EPOCH + draw)
    x, t = pde.generate_collocation_points(n_rows)
    state = Linearization(pde, corrected).linearize(x, t)
    width = corrected.head.weight.numel()  # the problem's own parameters stay fixed
    r, J = state.residual.detach(), state.jacobian.detach()[:, :width]
    return r.cpu().to(torch.float64), J.cpu().to(torch.float64)


def _solve(r: torch.Tensor, J: torch.Tensor, rcond: float) -> torch.Tensor:
    """``argmin_c |r + J c|``, the columns scaled to unit length first."""
    norms = J.norm(dim=0).clamp_min(1e-300)
    A, b = J / norms, -r[:, None]
    try:
        c = torch.linalg.lstsq(A, b, rcond=rcond, driver="gelsd").solution
    except torch.linalg.LinAlgError:  # pragma: no cover - the divide-and-conquer SVD gave up
        c = torch.linalg.lstsq(A, b, rcond=rcond, driver="gelsy").solution
    return c[:, 0] / norms


def error_fit(
    pde: Any,
    model: Any,
    features: int = 800,
    scales: tuple[float, ...] = (1.0, 2.0, 4.0),
    n_points: int = 3000,
    tolerance: float = 0.1,
    seed: int = 0,
    output_features: bool = True,
) -> ErrorFit:
    """Measure the error of ``model`` on ``pde`` without the exact solution and without a grid.

    The equation linearized about the network is solved for the error by least squares in
    a basis of random features, with the network's residual as the source and its misfit
    on the conditions as the data (see the module's text). ``left`` is the share of the
    rows the correction leaves on fresh points, ``moved`` the share of the measured error
    that depends on the weakest directions of the solve, ``again`` the size of a second
    measurement of the corrected network over the first, and ``jumps`` the share of the
    model's derivatives that automatic differentiation misses. The fit is ``trusted`` when
    ``again``, ``moved`` and ``jumps`` are below ``tolerance``.
    A fit whose ``left`` is above it is made again with features that also take the
    network's output (half as many again, on twice the points), which resolves an error
    that follows a front. It takes 3 to 6 times as long as the first.

    Covers every problem whose loss the least-squares optimizers accept: any number of
    space dimensions and fields, any order, steady or in time, data in the loss or built
    in. The problem's own trainable parameters are held fixed. The network and the
    problem are left as they were.

    Args:
        pde: The problem.
        model: The trained network.
        features: The number of random features.
        scales: Scales of the features to try; the one with the smallest ``left`` is kept.
            Larger scales resolve finer errors and need more features.
        n_points: Collocation points of the fit, and of the check.
        tolerance: The largest ``again``, ``moved`` and ``jumps`` of a trusted fit, and the
            ``left`` above which the second fit is made.
        seed: Of the features.
        output_features: Make the second fit when the first leaves more than ``tolerance``.
            ``False`` skips it.

    Raises:
        ValueError: For no features, no scales or a scale that is not positive.
    """
    if features < 1 or not scales or min(scales) <= 0:
        raise ValueError("error_fit needs at least one feature and positive scales.")
    first = next(model.parameters())
    dtype, device = first.dtype, first.device
    bounds = [*pde.domain, tuple(float(v) for v in pde.time_domain)]
    low = torch.tensor([float(lo) for lo, _ in bounds], dtype=dtype, device=device)
    high = torch.tensor([float(hi) for _, hi in bounds], dtype=dtype, device=device)
    span = torch.where(high > low, high - low, torch.ones_like(low))  # steady: no extent in time
    kept_points = dict(getattr(pde, "_fixed_points", {}))
    kept_epoch = getattr(pde, "_points_epoch", None)
    kept_random = torch.get_rng_state()
    was_training = model.training
    model.eval()
    try:
        torch.manual_seed(_EPOCH)
        x, t = pde.generate_collocation_points(n_points)
        sample = torch.cat([x, t], dim=1).to(device, dtype)
        with torch.no_grad():
            solution = model(sample)
        # Does the model have the derivatives the loss takes? (on the model itself)
        direct = Linearization(pde, model)
        direct._find_structure(x[:64], t[:64])
        used = {alpha for alphas in direct._structure.values() for alpha in alphas}
        jumps = derivative_jumps(direct, [(float(lo), float(hi)) for lo, hi in bounds], used)
        lowest, highest = solution.min(0).values, solution.max(0).values
        own = (lowest, torch.where(highest > lowest, highest - lowest, torch.ones_like(lowest)))
        best: dict[str, Any] | None = None
        tried: tuple[dict[float, float], dict[float, float]] = ({}, {})
        for second in (False, True):
            if second and (not output_features or (best is not None and best["left"] < tolerance)):  # fmt: skip
                break
            rows, count = (2 * n_points, 3 * features // 2) if second else (n_points, features)
            for index, scale in enumerate(scales):
                corrected = _Corrected(model, low, span, solution.shape[1], count, scale, seed + index, own if second else None)  # fmt: skip
                r, J = _rows(pde, corrected, rows, draw=1)
                c = _solve(r, J, rcond=1e-10)
                r_fresh, J_fresh = _rows(pde, corrected, rows, draw=2)
                left = float((r_fresh + J_fresh @ c).norm() / r_fresh.norm().clamp_min(1e-300))
                tried[second][float(scale)] = left
                if best is None or left < best["left"]:
                    best = dict(left=left, scale=float(scale), corrected=corrected, c=c, second=second, stricter=_solve(r, J, rcond=1e-9), rows=rows, count=count, index=index)  # fmt: skip
        assert best is not None
        corrected, coefficients = best["corrected"], best["c"].reshape(best["corrected"].head.weight.shape)  # fmt: skip
        # The second round: the corrected network measured the same way, on other points
        # with other features. What it finds is what the first measurement got wrong.
        frozen = _Frozen(corrected, coefficients)
        own_again = None
        if best["second"]:
            with torch.no_grad():
                values = frozen(sample)
            lowest, highest = values.min(0).values, values.max(0).values
            own_again = (lowest, torch.where(highest > lowest, highest - lowest, torch.ones_like(lowest)))  # fmt: skip
        round_two = _Corrected(frozen, low, span, solution.shape[1], best["count"], best["scale"], seed + 50 + best["index"], own_again)  # fmt: skip
        r, J = _rows(pde, round_two, best["rows"], draw=3)
        c_again = _solve(r, J, rcond=1e-10).reshape(round_two.head.weight.shape)
        with torch.no_grad():
            second_error = -round_two.correction(sample, c_again.to(dtype))
    finally:
        model.train(was_training)
        torch.set_rng_state(kept_random)
        if hasattr(pde, "_fixed_points"):
            pde._fixed_points.clear()
            pde._fixed_points.update(kept_points)
        if kept_epoch is None:
            if hasattr(pde, "_points_epoch"):
                del pde._points_epoch
        else:
            pde._points_epoch = kept_epoch
    left, scale, second, stricter = (best[k] for k in ("left", "scale", "second", "stricter"))
    with torch.no_grad():
        error = -corrected.correction(sample, coefficients.to(dtype))
        other = -corrected.correction(sample, stricter.reshape(coefficients.shape).to(dtype))
    size = error.double().norm().clamp_min(1e-300)
    moved = float((error - other).double().norm() / size)
    again = float(second_error.double().norm() / size)
    truth = float((solution - error).double().pow(2).mean().sqrt()) + 1e-300
    return ErrorFit(
        relative_error=float(error.double().pow(2).mean().sqrt()) / truth,
        left=left,
        moved=moved,
        again=again,
        jumps=jumps,
        trusted=again < tolerance and moved < tolerance and jumps < tolerance,
        scale=scale,
        points=sample.detach().cpu(),
        error=error.detach().cpu(),
        solution=solution.detach().cpu(),
        tried=tried[0],
        output_features=second,
        tried_output=tried[1],
        _corrected=corrected,
        _coefficients=coefficients,
    )
