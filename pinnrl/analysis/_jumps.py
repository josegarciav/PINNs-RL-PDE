"""Whether a model has the derivatives its equation uses.

The error measurements of this package start from the model's residual, computed by
automatic differentiation. That residual is the residual of the function only where the
function has the derivatives the equation takes: a ReLU network has a second derivative of
zero wherever it exists, and what its kinks carry is in none of the numbers. The check is
the fundamental theorem of calculus along straight lines:

    d^(a - e_i) u (end) - d^(a - e_i) u (start) = integral along x_i of d^a u

- ``a``: a highest derivative the loss uses (``u_xx`` for the heat equation, ``u_t`` too).
- ``e_i``: one step in a direction ``a`` differentiates in.
- The two sides agree for a function whose derivative ``d^(a - e_i) u`` is continuous and
  piecewise smooth. Where it jumps (a kink of a ReLU network in ``u_x``), the left side has
  the jump and the right side does not.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch

#: Gauss-Legendre nodes per panel, and the panels per line tried in turn.
_NODES = 8
_PANELS = (8, 32, 128)


def _highest(alphas: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """The derivatives that no other one of ``alphas`` is a further derivative of."""

    def above(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
        return a != b and all(x >= y for x, y in zip(a, b, strict=True))

    return sorted(a for a in alphas if sum(a) and not any(above(b, a) for b in alphas))


def derivative_jumps(
    lin: Any,
    bounds: list[tuple[float, float]],
    used: Iterable[tuple[int, ...]],
    lines: int = 16,
    enough: float = 0.01,
    seed: int = 0,
) -> float:
    """The share of a derivative's change along a line that its own derivative leaves out.

    Zero for a smooth model, about 1 for a ReLU network in an equation of second order, and
    zero for the same network in an equation of first order, whose residual is right almost
    everywhere. The largest value over the highest derivatives the loss uses, the
    directions of each and the model's outputs.

    Args:
        lin: A :class:`~pinnrl.training.least_squares.Linearization` of the problem and
            the model.
        bounds: The box of the model's inputs, every space direction and then time.
        used: The derivatives of the model that the loss uses, as multi-indices.
        lines: Straight lines per derivative and direction, each across the whole box.
        enough: A value under this is returned at once; above it the lines are integrated
            on more nodes (64, 256 and 1,024 per line), so that a thin smooth front is not
            taken for a kink.
        seed: Of the lines' places.
    """
    low = torch.tensor([float(lo) for lo, _ in bounds], dtype=torch.float64)
    high = torch.tensor([float(hi) for _, hi in bounds], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    reference, weight = np.polynomial.legendre.leggauss(_NODES)
    worst = 0.0
    for alpha in _highest({tuple(alpha) for alpha in used}):
        for axis, count in enumerate(alpha):
            if not count or not float(high[axis]) > float(low[axis]):
                continue
            lower = tuple(c - (i == axis) for i, c in enumerate(alpha))
            start = low + (high - low) * torch.rand(lines, len(bounds), generator=generator, dtype=torch.float64)  # fmt: skip
            start[:, axis] = low[axis]
            end = start.clone()
            end[:, axis] = high[axis]
            length = float(high[axis] - low[axis])
            at_ends = lin._jet(torch.cat([start, end]), [lower])[:, :, 0].double()
            change = at_ends[lines:] - at_ends[:lines]  # (lines, outputs)
            floor = 1e-3 * (at_ends[lines:].abs() + at_ends[:lines].abs())
            share = 1.0
            for panels in _PANELS:
                edges = np.linspace(0.0, 1.0, panels + 1)
                place = (edges[:-1, None] + (reference[None, :] + 1.0) / 2.0 / panels).ravel()
                weights = torch.tensor(np.tile(weight / 2.0 / panels, panels) * length)
                points = start[:, None, :].repeat(1, place.size, 1)
                points[:, :, axis] = low[axis] + length * torch.tensor(place)
                values = lin._jet(points.reshape(-1, len(bounds)), [alpha])[:, :, 0].double()
                values = values.reshape(lines, place.size, -1)
                integral = torch.einsum("j,ljo->lo", weights, values)
                size = torch.einsum("j,ljo->lo", weights, values.abs())
                missing = (change - integral).abs().sum(0)
                share = float((missing / (change.abs() + size + floor).sum(0).clamp_min(1e-300)).max())  # fmt: skip
                if share < enough:
                    break
            worst = max(worst, share)
    return worst
