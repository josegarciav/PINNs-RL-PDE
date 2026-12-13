"""The loss of a physics-informed problem as a sum of squares, and optimizers that use it.

Adam and L-BFGS see a scalar and its gradient. The loss is more than that:

    L(theta) = || r(theta) ||^2,    r = every residual of the problem, one row per point,
    J = dr / dtheta

- ``r``: the equation's residual at each collocation point and the misfit at each boundary,
  initial and data point, each scaled so that the squares sum to the loss the trainer
  minimizes (``pde.compute_loss(...)["total"]``).
- ``J``: the Jacobian, how each row moves with each trainable weight.

:class:`Linearization` gives ``r`` and ``J`` for any problem of the package without a line
of problem-specific code. A row depends on the network only through its value and its
derivatives at the row's own point (its *jet* there), so

    dr_i / dtheta  =  sum_a  (dr_i / du_a)  (du_a / dtheta),    u_a = the a-th derivative of u

- ``dr_i / du_a`` comes from running the problem's own loss on a stand-in network, a
  Taylor polynomial at each point whose coefficients are the jet: one backward pass.
- ``du_a / dtheta`` comes from ``torch.func``: forward mode along the coordinates, reverse
  mode over the weights, one point at a time under ``vmap``.

:class:`LevenbergMarquardt` is the first optimizer built on it (roadmap bet R1; measured in
``experiments/D10_least_squares_optimizer``).
"""

from __future__ import annotations

import contextlib
import itertools
import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch.func import functional_call, grad, jvp, vmap

#: Derivatives of the network up to this total order can enter a row.
MAX_ORDER = 4
#: The derivatives a loss uses are looked for again every this many linearizations.
STRUCTURE_EVERY = 25
#: Above this many of the problem's own parameters, their columns come row by row.
DIRECT_LIMIT = 64


@contextlib.contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """``dtype`` as PyTorch's default floating type inside the block.

    A problem draws its boundary and initial points, and builds its constants, in the
    default type; a float64 network needs them in float64.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def to_double(pde: Any) -> None:
    """Put a problem's own state in float64, next to a float64 network.

    - Its trainable parameters (an identified coefficient, an unknown function's weights):
      a gradient with respect to a float32 parameter is rounded to float32.
    - Its fixed boundary and initial points, which are drawn again in float64.
    """
    if hasattr(pde, "trainable_parameters_iter"):
        for p in pde.trainable_parameters_iter():
            p.data = p.data.double()
    getattr(pde, "_fixed_points", {}).clear()


def _multi_indices(n_inputs: int, order: int) -> list[tuple[int, ...]]:
    """Every tuple of ``n_inputs`` counts with a sum of at most ``order``, lowest first."""
    found = [
        alpha
        for alpha in itertools.product(range(order + 1), repeat=n_inputs)
        if sum(alpha) <= order
    ]
    return sorted(found, key=lambda alpha: (sum(alpha), alpha))


class _TaylorModel(torch.nn.Module):
    """A stand-in for the network: at each point, the polynomial with a given jet.

    Called on points ``z`` it returns ``sum_a C[:, :, a] (z - z0)^a / a!`` with ``z0 = z``
    detached, so its value and derivatives at ``z`` are the coefficients ``C``, and the
    problem's own code differentiates it like the network. ``C`` comes from ``jet_of``
    (the real network's jet, or random numbers when only the structure is wanted); each
    call is recorded as ``(points, multi-indices, C)``.
    """

    native_values = False  # the problem must not batch its value points through a kernel
    built_in: Any = None  # the real network's: which data terms the loss drops

    def __init__(self, jet_of: Callable[[int, torch.Tensor], tuple[list, torch.Tensor]]):
        super().__init__()
        self._jet_of = jet_of
        self.calls: list[tuple[torch.Tensor, list[tuple[int, ...]], torch.Tensor]] = []

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        base = z.detach()
        alphas, coefficients = self._jet_of(len(self.calls), base)
        coefficients = coefficients.detach().requires_grad_(True)
        delta = z.to(coefficients.dtype) - base.to(coefficients.dtype)
        # No multi-index: the loss does not use this evaluation (the free side of a
        # condition on one side), and the zeros it gets go nowhere.
        out = coefficients.new_zeros(coefficients.shape[:2])
        for a, alpha in enumerate(alphas):
            term = coefficients[:, :, a]
            for axis, count in enumerate(alpha):
                for _ in range(count):
                    term = term * delta[:, axis : axis + 1]
            out = out + term / math.prod(math.factorial(count) for count in alpha)
        self.calls.append((base, alphas, coefficients))
        return out


@dataclass
class Linearized:
    """One linearization: ``residual`` (M,), ``jacobian`` (M, P) and the loss terms.

    ``loss`` is ``residual @ residual``, the trainer's total; ``losses`` are the problem's
    own components (``residual``, ``boundary``, ``initial``, ``data``, ``total``), detached.
    """

    residual: torch.Tensor
    jacobian: torch.Tensor
    losses: dict[str, torch.Tensor]
    #: For each row, the number of entries of its loss term (the points it is a mean over).
    term_sizes: torch.Tensor

    @property
    def loss(self) -> float:
        """The sum of squares of the rows."""
        return float(self.residual @ self.residual)

    def per_row(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(r, J)`` with each row weighted by its term's weight alone, not by its count.

        A term of the loss is a mean over its points, so a row of ``residual`` carries
        ``1 / sqrt(count)``. A stream of rows has no count: here that factor is removed.
        """
        scale = self.term_sizes.to(self.residual.dtype).sqrt()
        return scale * self.residual, scale[:, None] * self.jacobian


class Linearization:
    """``r`` and ``J`` of a problem's loss with respect to every trainable weight.

    The columns of ``J`` follow ``self.parameters``: the network's trainable weights, then
    the problem's own trainable parameters (an identified coefficient, the weights of an
    unknown function). ``read()`` and ``write()`` move them as one flat vector.

    Requirements, checked when a row is first built:

    - the loss is a mean of squares (``training.loss_function: mse``) with fixed weights
      (no adaptive weighting);
    - a row uses derivatives of the network of total order at most :data:`MAX_ORDER`;
    - every row of a loss term belongs to one point of each network evaluation it uses
      (true of residual, boundary, initial and data terms; not of a sensor that averages
      over points).
    """

    def __init__(self, pde: Any, model: Any):
        self.pde, self.model = pde, model
        self._names = [n for n, p in model.named_parameters() if p.requires_grad]
        self._model_parameters = [p for _, p in model.named_parameters() if p.requires_grad]
        extra = (
            list(pde.trainable_parameters_iter())
            if hasattr(pde, "trainable_parameters_iter")
            else []
        )
        self._pde_parameters = [p for p in extra if p.requires_grad]
        self.parameters = self._model_parameters + self._pde_parameters
        self._structure: dict[int, list[tuple[int, ...]]] = {}  # call number -> its multi-indices
        self._streams: dict[tuple[int, ...], Callable] = {}
        self._linearizations = 0
        if self._dtype == torch.float64:
            to_double(pde)

    # ------------------------------------------------------------------ the weights
    @property
    def size(self) -> int:
        """The number of trainable weights, ``P``."""
        return sum(p.numel() for p in self.parameters)

    def read(self) -> torch.Tensor:
        """Every trainable weight as one vector."""
        return torch.cat([p.detach().reshape(-1) for p in self.parameters])

    @torch.no_grad()
    def write(self, vector: torch.Tensor) -> None:
        """Set every trainable weight from one vector."""
        start = 0
        for p in self.parameters:
            p.copy_(vector[start : start + p.numel()].reshape(p.shape).to(p.dtype))
            start += p.numel()

    # ------------------------------------------------------------------ the network's jet
    def _stream(self, alpha: tuple[int, ...]) -> Callable:
        """``(weights, point) -> d^alpha u`` at one point, every output of the network."""
        if alpha not in self._streams:
            if sum(alpha) == 0:
                model = self.model

                def value(weights, z):
                    return functional_call(model, weights, (z.unsqueeze(0),))[0]

                self._streams[alpha] = value
            else:
                axis = next(i for i, count in enumerate(alpha) if count)
                lower = self._stream(tuple(c - (i == axis) for i, c in enumerate(alpha)))

                def derivative(weights, z, lower=lower, axis=axis):
                    direction = torch.zeros_like(z)
                    direction[axis] = 1.0
                    return jvp(lambda point: lower(weights, point), (z,), (direction,))[1]

                self._streams[alpha] = derivative
        return self._streams[alpha]

    def _weights(self) -> dict[str, torch.Tensor]:
        return {n: p.detach() for n, p in zip(self._names, self._model_parameters, strict=True)}

    def _jet(self, points: torch.Tensor, alphas: Sequence[tuple[int, ...]]) -> torch.Tensor:
        """The network's derivatives ``alphas`` at ``points``: ``(N, outputs, len(alphas))``."""
        weights = self._weights()
        points = points.to(self._dtype)

        def at(z):
            return torch.stack([self._stream(alpha)(weights, z) for alpha in alphas], dim=-1)

        return vmap(at)(points)

    # ------------------------------------------------------------------ the problem's rows
    def _run(self, x: torch.Tensor, t: torch.Tensor, jet_of):
        """The problem's loss on a stand-in network: the calls it made, its squared terms."""
        pde = self.pde
        if pde._training_option("loss_function", "mse") != "mse":
            raise ValueError("A least-squares optimizer needs training.loss_function 'mse'.")
        adaptive = pde._training_option("adaptive_weights")
        if adaptive is not None and getattr(adaptive, "enabled", False):
            raise ValueError(
                "A least-squares optimizer needs fixed loss weights (no adaptive weighting)."
            )
        stand_in = _TaylorModel(jet_of)
        stand_in.built_in = getattr(self.model, "built_in", None)  # the terms the loss drops
        blocks: list[tuple[torch.Tensor, torch.Tensor]] = []

        def record(error: torch.Tensor) -> torch.Tensor:
            mean = torch.mean(error**2)
            blocks.append((error, mean))
            return mean

        previous = pde.__dict__.get("_apply_loss_fn")
        pde._apply_loss_fn = record
        try:
            with default_dtype(self._dtype):
                losses = pde.compute_loss(stand_in, x, t)
        finally:
            if previous is None:
                del pde._apply_loss_fn
            else:  # pragma: no cover - an instance-level override, kept
                pde._apply_loss_fn = previous
        return stand_in.calls, blocks, losses

    def _find_structure(self, x: torch.Tensor, t: torch.Tensor) -> None:
        """Which derivatives each network evaluation of the loss uses.

        The loss runs on random jets up to one order above the limit; a derivative is used
        when some row changes with it. Two precautions:

        - The problem's own parameters are moved at random for this run (and put back): a
          coefficient that starts at zero would hide the derivative it multiplies.
        - The search is repeated every :data:`STRUCTURE_EVERY` linearizations and a
          derivative once found is kept.

        It also checks that a row changes only with the jet at its own point.
        """
        generator = torch.Generator().manual_seed(len(self._structure))

        def noise(shape):
            return torch.randn(shape, generator=generator, dtype=torch.float64)

        def random_jet(_call, points):
            alphas = _multi_indices(points.shape[1], MAX_ORDER + 1)
            shape = (points.shape[0], self._outputs(points), len(alphas))
            return alphas, noise(shape).to(points.device, self._dtype)

        saved = [p.detach().clone() for p in self._pde_parameters]
        try:
            with torch.no_grad():
                for p in self._pde_parameters:
                    p.add_((0.5 + noise(p.shape).abs()).to(p.device, p.dtype))
            calls, blocks, _ = self._run(x, t, random_jet)
            leaves = [c for _, _, c in calls]
            tolerance = 1e-3 if self._dtype == torch.float32 else 1e-8
            found: dict[int, set[tuple[int, ...]]] = {k: set() for k in range(len(calls))}
            for error, _ in blocks:
                if not error.requires_grad:
                    continue
                rows = error.reshape(error.shape[0], -1)
                signs = torch.where(noise((rows.shape[0],)) > 0, 1.0, -1.0).to(
                    rows.device, rows.dtype
                )
                for c in range(rows.shape[1]):
                    plain = torch.autograd.grad(
                        rows[:, c].sum(), leaves, retain_graph=True, allow_unused=True
                    )
                    signed = torch.autograd.grad(
                        (signs * rows[:, c]).sum(), leaves, retain_graph=True, allow_unused=True
                    )
                    for k, ((_, alphas, _), g, h) in enumerate(
                        zip(calls, plain, signed, strict=True)
                    ):
                        if g is None or h is None:
                            continue
                        used = [
                            a
                            for a in range(len(alphas))
                            if bool((g[:, :, a] != 0).any() or (h[:, :, a] != 0).any())
                        ]
                        if not used:
                            continue
                        found[k].update(alphas[a] for a in used)
                        if not bool(torch.isfinite(g).all() and torch.isfinite(h).all()):
                            continue  # the moved parameters left the formula's domain
                        # A row at its own point: flipping the sign of row i flips the sign
                        # of what point i contributes, and nothing else.
                        local = g.shape[0] == rows.shape[0]
                        if local:
                            gap = (h - signs[:, None, None].to(g.dtype) * g).abs().max()
                            local = float(gap) <= tolerance * float(g.abs().max())
                        if not local:
                            raise NotImplementedError(
                                "A term of the loss mixes the network's values at several "
                                "points in one row (a mean or a sum over points); "
                                "least-squares optimizers need each row to belong to one point."
                            )
        finally:
            with torch.no_grad():
                for p, value in zip(self._pde_parameters, saved, strict=True):
                    p.copy_(value)
        for k, alphas_found in found.items():
            too_high = [alpha for alpha in alphas_found if sum(alpha) > MAX_ORDER]
            if too_high:
                raise NotImplementedError(
                    f"The loss uses a derivative of order {sum(too_high[0])}; "
                    f"least-squares optimizers support orders up to {MAX_ORDER}."
                )
            merged = alphas_found | set(self._structure.get(k, ()))
            self._structure[k] = sorted(merged, key=lambda alpha: (sum(alpha), alpha))

    @property
    def _dtype(self) -> torch.dtype:
        return self._model_parameters[0].dtype

    def loss(self, x: torch.Tensor, t: torch.Tensor) -> float:
        """The problem's total loss at the current weights (the sum of the rows' squares)."""
        x, t = x.detach().to(self._dtype), t.detach().to(self._dtype)
        with default_dtype(self._dtype):
            return float(self.pde.compute_loss(self.model, x, t)["total"].detach())

    def _outputs(self, points: torch.Tensor) -> int:
        if not hasattr(self, "_n_outputs"):
            with torch.no_grad():
                probe = points[:1].to(self._model_parameters[0].dtype)
                self._n_outputs = int(self.model(probe).shape[1])
        return self._n_outputs

    def linearize(
        self, x: torch.Tensor, t: torch.Tensor, only: Sequence[str] | None = None
    ) -> Linearized:
        """``r`` and ``J`` at the current weights, for collocation points ``x, t``.

        The boundary, initial and data points are the problem's own, as in
        ``pde.compute_loss(model, x, t)``. ``only`` names parameters of the network
        (as in ``model.named_parameters()``): ``J`` then has their columns alone, in
        that order, at about the cost of one evaluation of the loss.
        """
        x, t = x.detach().to(self._dtype), t.detach().to(self._dtype)
        if self._linearizations % STRUCTURE_EVERY == 0:
            self._find_structure(x, t)
        self._linearizations += 1

        def real_jet(call, points):
            alphas = self._structure.get(call)
            if alphas is None:
                raise RuntimeError(
                    "The loss evaluated the network a different number of times than before."
                )
            if not alphas:  # the loss does not depend on this evaluation
                dtype = self._model_parameters[0].dtype
                return [], torch.zeros(points.shape[0], self._outputs(points), 0, dtype=dtype)
            return alphas, self._jet(points, alphas)

        calls, blocks, losses = self._run(x, t, real_jet)
        total = losses["total"]
        dtype = self._model_parameters[0].dtype
        weights = self._weights()
        width = self.size if only is None else sum(weights[name].numel() for name in only)
        model_width = self._model_size if only is None else width
        residual_parts, jacobian_parts, size_parts = [], [], []
        for error, mean in blocks:
            share = None
            if total.requires_grad and mean.requires_grad:
                (share,) = torch.autograd.grad(total, mean, retain_graph=True, allow_unused=True)
            if share is None or float(share) == 0.0:
                continue  # a term the objective leaves out (data_only, a zero weight)
            scale = math.sqrt(float(share) / error.numel())
            n_rows = error.shape[0]
            columns = error.reshape(n_rows, -1)
            block_r = scale * columns.detach().to(dtype)
            block_J = torch.zeros(n_rows, columns.shape[1], width, dtype=dtype)
            for c in range(columns.shape[1]):
                targets = [coefficients for _, _, coefficients in calls]
                sensitivities = torch.autograd.grad(
                    columns[:, c].sum(), targets, retain_graph=True, allow_unused=True
                )
                for (points, alphas, _), sensitivity in zip(calls, sensitivities, strict=True):
                    if sensitivity is None or not alphas:
                        continue
                    if points.shape[0] != n_rows:  # pragma: no cover - found by the search
                        raise NotImplementedError(
                            "A loss term mixes points of one network evaluation in a row; "
                            "least-squares optimizers need one point per row."
                        )
                    block_J[:, c, :model_width] += self._pull_back(
                        weights, points.to(dtype), alphas, sensitivity.detach().to(dtype), only
                    )
                if self._pde_parameters and only is None:
                    block_J[:, c, self._model_size :] = self._direct_columns(columns[:, c]).to(
                        dtype
                    )
            residual_parts.append(block_r.reshape(-1))
            jacobian_parts.append(scale * block_J.reshape(-1, width))
            size_parts.append(torch.full((error.numel(),), float(error.numel())))
        detached = {
            k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in losses.items()
        }
        return Linearized(
            torch.cat(residual_parts), torch.cat(jacobian_parts), detached, torch.cat(size_parts)
        )

    @property
    def _model_size(self) -> int:
        return sum(p.numel() for p in self._model_parameters)

    def _pull_back(self, weights, points, alphas, sensitivity, only=None) -> torch.Tensor:
        """Rows ``sum_a sensitivity[i, :, a] d(d^a u(points[i])) / dweights``: ``(N, P_model)``.

        With ``only``, the columns of those parameters alone; the others are held fixed, so
        the backward pass stops where they enter.
        """
        names = self._names if only is None else list(only)
        free = {name: weights[name] for name in names}
        fixed = {name: w for name, w in weights.items() if name not in free}

        def combined(w, z, s):
            every = {**fixed, **w}
            return sum(
                (s[:, a] * self._stream(alpha)(every, z)).sum() for a, alpha in enumerate(alphas)
            )

        per_point = vmap(grad(combined), in_dims=(None, 0, 0))(free, points, sensitivity)
        return torch.cat([per_point[name].reshape(points.shape[0], -1) for name in names], dim=1)

    def _direct_columns(self, column: torch.Tensor) -> torch.Tensor:
        """``d column / d (the problem's own parameters)``, ``(N, P_pde)``, the jet held fixed.

        One backward pass per parameter entry through the stand-in's graph (twice
        differentiated: the pass ``v -> J^T v`` is linear in ``v``, and its derivative is ``J``).
        """
        n = column.shape[0]
        size = sum(p.numel() for p in self._pde_parameters)
        out = torch.zeros(n, size, dtype=column.dtype)
        if not column.requires_grad:
            return out
        if size > DIRECT_LIMIT:  # many parameters (an unknown function): row by row, in chunks
            for start in range(0, n, 256):
                stop = min(start + 256, n)
                eye = torch.zeros(stop - start, n, dtype=column.dtype)
                eye[torch.arange(stop - start), torch.arange(start, stop)] = 1.0
                grads = torch.autograd.grad(
                    column,
                    self._pde_parameters,
                    grad_outputs=eye,
                    is_grads_batched=True,
                    retain_graph=True,
                    allow_unused=True,
                )
                flat = [
                    torch.zeros(stop - start, p.numel(), dtype=column.dtype)
                    if g is None
                    else g.reshape(stop - start, -1)
                    for g, p in zip(grads, self._pde_parameters, strict=True)
                ]
                out[start:stop] = torch.cat(flat, dim=1)
            return out
        v = torch.ones(n, dtype=column.dtype, requires_grad=True)
        pulled = torch.autograd.grad(
            column, self._pde_parameters, grad_outputs=v, create_graph=True, allow_unused=True
        )
        start = 0
        for p, g in zip(self._pde_parameters, pulled, strict=True):
            if g is not None and g.requires_grad:
                entries = g.reshape(-1)
                for j in range(entries.numel()):
                    (col,) = torch.autograd.grad(
                        entries[j], v, retain_graph=True, allow_unused=True
                    )
                    if col is not None:
                        out[:, start + j] = col
            start += p.numel()
        return out

    # ------------------------------------------------------------------ the slow reference
    def by_autograd(self, x: torch.Tensor, t: torch.Tensor) -> Linearized:
        """The same ``r`` and ``J`` by one backward pass per row, on the network itself.

        Slow (it costs the square of the number of rows); the reference
        :meth:`linearize` is tested against.
        """
        pde, model = self.pde, self.model
        x, t = x.detach().to(self._dtype), t.detach().to(self._dtype)
        blocks: list[tuple[torch.Tensor, torch.Tensor]] = []

        def record(error):
            mean = torch.mean(error**2)
            blocks.append((error, mean))
            return mean

        engine, values = getattr(pde, "derivatives", "auto"), getattr(model, "native_values", False)
        pde.derivatives, pde._apply_loss_fn = "autograd", record
        if values:
            model.native_values = False
        try:
            with default_dtype(self._dtype):
                losses = pde.compute_loss(model, x, t)
        finally:
            pde.derivatives = engine
            del pde._apply_loss_fn
            if values:
                model.native_values = True
        total = losses["total"]
        residual_parts, jacobian_parts, size_parts = [], [], []
        for error, mean in blocks:
            (share,) = torch.autograd.grad(total, mean, retain_graph=True, allow_unused=True)
            if share is None or float(share) == 0.0:
                continue
            scale = math.sqrt(float(share) / error.numel())
            rows = error.reshape(-1)
            grads = torch.autograd.grad(
                rows,
                self.parameters,
                grad_outputs=torch.eye(rows.numel(), dtype=rows.dtype),
                is_grads_batched=True,
                retain_graph=True,
                allow_unused=True,
            )
            flat = [
                (
                    g if g is not None else torch.zeros(rows.numel(), *p.shape, dtype=rows.dtype)
                ).reshape(rows.numel(), -1)
                for g, p in zip(grads, self.parameters, strict=True)
            ]
            residual_parts.append(scale * rows.detach())
            jacobian_parts.append(scale * torch.cat(flat, dim=1))
            size_parts.append(torch.full((rows.numel(),), float(rows.numel())))
        detached = {
            k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in losses.items()
        }
        return Linearized(
            torch.cat(residual_parts), torch.cat(jacobian_parts), detached, torch.cat(size_parts)
        )


class LevenbergMarquardt(torch.optim.Optimizer):
    """Levenberg-Marquardt on the rows of a problem's loss.

        (J^T J + lambda I) delta = -J^T r,    theta <- theta + delta

    - ``lambda``: the damping. Large, the step is a short gradient step; small, it is the
      Gauss-Newton step, which solves the linearized problem exactly.
    - Gain ratio: the decrease of the loss over the decrease the linear model promised. A
      step that raises the loss is undone and tried again with a larger ``lambda`` on the
      same ``J``; after an accepted step ``lambda`` shrinks, the more the better the model
      predicted (Nielsen's rule).
    - The system is solved through the smaller of ``J^T J`` (weights) and ``J J^T`` (rows),
      in float64 whatever the network's precision.

    ``last_layer="solved"`` takes the network's last layer out of the step (variable
    projection). With ``u = c . phi(x; w)`` the rows are linear in ``c`` for a linear
    equation, so ``c`` is not trained but solved:

        c(w) = argmin_c |r(w, c)|^2,    (Jp^T Jp + lambda I) delta_w = -Jp^T rp,
        Jp = (I - Q Q^T) J_w,    rp = (I - Q Q^T) r

    - ``c``: the last layer's weights and bias. ``w``: every other weight.
    - ``Q``: an orthonormal basis of the range of ``J_c``, the last layer's columns. ``Jp``
      and ``rp`` are what a change of ``w`` does once ``c`` has answered it (Kaufman's
      approximation).
    - ``c(w)`` is one least-squares solve where the rows are linear in ``c``, and a second
      Gauss-Newton sweep on ``c`` alone where they are not.
    - The first ``warm_steps`` steps train every weight: a last layer solved on random
      features can settle on a wrong solution of a nonlinear equation.

    ``step(x, t)`` takes the collocation points; it returns the loss terms before the step.
    """

    #: Above this many weights the Jacobian of 2,000 rows takes over 0.3 GB.
    LARGE = 20_000

    def __init__(
        self,
        pde: Any,
        model: Any,
        damping: float = 1e-3,
        tries: int = 8,
        last_layer: str = "trained",
        warm_steps: int = 60,
    ):
        if damping <= 0:
            raise ValueError("The damping must be positive.")
        if last_layer not in ("trained", "solved"):
            raise ValueError(f"last_layer must be 'trained' or 'solved', not {last_layer!r}")
        self.linearization = Linearization(pde, model)
        size = self.linearization.size
        if size > self.LARGE:
            warnings.warn(
                f"Levenberg-Marquardt keeps a Jacobian of rows x {size} weights "
                f"({8e-6 * size:.1f} GB per 1,000 rows). It is meant for networks of a few "
                "thousand weights, such as hidden_dims=[32, 32, 32].",
                stacklevel=2,
            )
        super().__init__(self.linearization.parameters, {"lr": 1.0, "damping": float(damping)})
        self.tries = int(tries)
        self.rejected = 0  # steps undone since the start
        self.steps = 0
        self.warm_steps = int(warm_steps)
        self._growth = 2.0
        self._last: tuple[list[str], torch.Tensor, torch.Tensor] | None = None
        if last_layer == "solved":
            self._last = self._find_last_layer(model)

    @property
    def damping(self) -> float:
        """The current ``lambda``."""
        return float(self.param_groups[0]["damping"])

    @property
    def last_layer(self) -> str:
        """``"solved"`` or ``"trained"``."""
        return "trained" if self._last is None else "solved"

    def _find_last_layer(self, model: Any) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        """Find the last linear layer; the output must be linear in it.

        Returns its parameters' names, its entries of the weight vector and the others.
        """
        lin = self.linearization
        layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        mine = {id(p) for p in layers[-1].parameters()} if layers else set()
        names = [n for n, p in zip(lin._names, lin._model_parameters, strict=True) if id(p) in mine]
        if not names:
            raise ValueError("last_layer='solved' needs a network that ends in a linear layer.")
        inside, start = [], 0
        for p in lin.parameters:
            if id(p) in mine:
                inside += list(range(start, start + p.numel()))
            start += p.numel()
        solved = torch.tensor(inside)
        rest = torch.ones(lin.size, dtype=torch.bool)
        rest[solved] = False
        # u(c + 2 d) - 2 u(c + d) + u(c) = 0 for every d where u is linear in c
        theta = lin.read()
        drawn = torch.get_rng_state()  # the check must not move the run's random numbers
        points = torch.cat(lin.pde.generate_collocation_points(8), dim=1).detach().to(lin._dtype)
        shift = torch.zeros_like(theta)
        shift[solved] = torch.randn(len(inside), dtype=theta.dtype)
        torch.set_rng_state(drawn)
        values = []
        with torch.no_grad():
            for k in range(3):
                lin.write(theta + k * shift)
                values.append(model(points).double())
        lin.write(theta)
        bend = (values[2] - 2.0 * values[1] + values[0]).abs().max()
        if float(bend) > 1e-6 * float((values[1] - values[0]).abs().max() + 1e-300):
            raise ValueError(
                "last_layer='solved' needs an output that is linear in the last layer's weights."
            )
        return names, solved, rest.nonzero()[:, 0]

    def _solve_last(self, theta: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``theta`` with the last layer at its least-squares solution for the other weights."""
        lin = self.linearization
        assert self._last is not None
        names, solved, _ = self._last
        for _ in range(2):
            lin.write(theta)
            state = lin.linearize(x, t, only=names)
            r = state.residual.cpu().to(torch.float64)
            J = state.jacobian.cpu().to(torch.float64)
            if not bool(torch.isfinite(J).all() and torch.isfinite(r).all()):
                raise FloatingPointError("The residual or its Jacobian is not finite.")
            change = torch.linalg.lstsq(J, -r[:, None], driver="gelsd").solution[:, 0]
            cost = float(r @ r)
            left = r + J @ change
            promised = cost - float(left @ left)
            length, new = 1.0, float("inf")
            for _ in range(6):  # a nonlinear equation may need a shorter step
                candidate = theta.clone()
                candidate[solved] += length * change
                lin.write(candidate)
                new = lin.loss(x, t)
                if math.isfinite(new) and new < cost:
                    break
                length *= 0.25
            else:
                lin.write(theta)
                return theta
            theta = candidate
            if length == 1.0 and abs((cost - new) - promised) <= 1e-6 * max(promised, 1e-300):
                break  # the rows are linear in the last layer: it is solved
        return theta

    def step(self, x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """One accepted step, or none if ``tries`` dampings in a row raise the loss."""
        lin, group = self.linearization, self.param_groups[0]
        self.steps += 1
        project = self._last is not None and self.steps > self.warm_steps
        theta = lin.read().cpu().to(torch.float64)
        if project:
            theta = self._solve_last(theta, x, t)
            lin.write(theta)
        state = lin.linearize(x, t)
        r = state.residual.cpu().to(torch.float64)
        J = state.jacobian.cpu().to(torch.float64)
        if not bool(torch.isfinite(J).all() and torch.isfinite(r).all()):
            raise FloatingPointError("The residual or its Jacobian is not finite.")
        cost = 0.5 * float(r @ r)
        moved = None
        if project:
            assert self._last is not None
            _, solved, moved = self._last
            basis = torch.linalg.qr(J[:, solved]).Q
            J = J[:, moved]
            J = J - basis @ (basis.T @ J)
            r = r - basis @ (basis.T @ r)
        gradient = J.T @ r
        by_rows = J.shape[0] <= J.shape[1]
        gram = J @ J.T if by_rows else J.T @ J
        eye = torch.eye(gram.shape[0], dtype=gram.dtype)
        floor = 1e-14 * float(gram.diagonal().mean())
        for _ in range(self.tries):
            damping = shift = float(group["damping"])
            factor, info = torch.linalg.cholesky_ex(gram + shift * eye)
            while int(info) != 0:  # a Gram matrix of low rank can defeat a very small damping
                shift = max(10.0 * shift, floor, 1e-300)
                factor, info = torch.linalg.cholesky_ex(gram + shift * eye)
            if by_rows:
                delta = -J.T @ torch.cholesky_solve(r[:, None], factor)[:, 0]
            else:
                delta = -torch.cholesky_solve(gradient[:, None], factor)[:, 0]
            if moved is None:
                lin.write(theta + delta)
            else:
                candidate = theta.clone()
                candidate[moved] += delta
                lin.write(self._solve_last(candidate, x, t))
            new_cost = 0.5 * lin.loss(x, t)
            predicted = 0.5 * float(delta @ (damping * delta - gradient))
            ratio = (cost - new_cost) / max(predicted, 1e-300)
            if ratio > 0 and math.isfinite(new_cost):
                shrink = max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                group["damping"], self._growth = max(damping * shrink, 1e-12), 2.0
                break
            group["damping"], self._growth = damping * self._growth, 2.0 * self._growth
            self.rejected += 1
        else:
            lin.write(theta)
        return state.losses


class KalmanFilter(torch.optim.Optimizer):
    """Training as filtering: an extended Kalman filter over a stream of fresh rows.

        K = P J^T (J P J^T + I)^{-1},    theta <- theta - K r,    P <- (P - K J P) / f

    - A step sees a small batch of rows (tens), drawn fresh and never seen again.
    - ``P``: the covariance of the weights, ``size x size``. It is the memory: what every
      earlier batch said about each direction of the weights, so 64 rows move the weights
      as thousands would.
    - ``K``: the gain. Rows whose direction ``P`` holds uncertain move the weights most.
    - ``f``: the forgetting factor, ``1 - 1 / max(shortest, k / memory)`` at step ``k``:
      the filter remembers one batch in ``memory`` of those seen, at least ``shortest``.
      Short early, while the network is far off; long late.
    - Every variance is held under ``cap`` times ``prior``. Forgetting inflates the
      directions no row measures, without bound otherwise.
    - A step that raises the loss of its own batch more than fourfold is tried again with
      the rows' noise taken as 4, 16, ... 1024 times larger (``I`` becomes ``n I``: a shorter
      step, as a larger damping gives Levenberg-Marquardt). If every try fails the batch is
      skipped and ``P`` starts again from the prior.

    The filter carries a square root ``S`` of the covariance, ``P = S S^T`` (:attr:`root`),
    and takes the same step through it:

        J S = U diag(sigma) V^T,    theta <- theta - S V diag(sigma / (sigma^2 + 1)) U^T r
        S <- S (I + V diag(d) V^T) / sqrt(f),    d = (1 + sigma^2)^(-1/2) - 1

    - ``(I + V diag(d) V^T)^2 = (I + S^T J^T J S)^{-1}``, so ``S S^T`` is the ``P`` above.
    - ``S`` spans the square root of ``P``'s range, so variances may differ by ``1e32``
      before double precision loses the small ones (``1e16`` for ``P`` itself), and
      ``S S^T`` cannot lose positivity. This is what allows a ``cap`` above ``1e12``.
    - The cap is the filter's late floor. A direction the rows measure with information
      ``lambda`` per batch is corrected at the rate ``min(1 - f, cap * lambda)``: under a
      low cap the weakly measured directions stay as they are. With ``cap = 1e20`` in
      place of ``1e12`` heat with the data built in ends at 1e-12 in place of 6e-10.

    Rows are weighted by their term's loss weight alone (:meth:`Linearized.per_row`). The
    boundary and initial points are drawn again at every step. ``step(x, t)`` takes the
    collocation points and returns the loss terms before the step.

    The cost of a step grows with the square of the number of weights: for networks of a
    few thousand. Measured as a prototype in ``experiments/D10_least_squares_optimizer``.
    """

    #: Above this many weights the covariance alone takes over 0.5 GB.
    MAX_SIZE = 8000
    #: The rows' noise, tried in this order until a step is accepted.
    NOISES = (1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)

    def __init__(
        self,
        pde: Any,
        model: Any,
        prior: float = 1.0,
        memory: float = 25.0,
        shortest: float = 20.0,
        cap: float = 1e20,
    ):
        if prior <= 0 or memory <= 0 or shortest <= 1 or cap <= 0:
            raise ValueError("prior, memory and cap must be positive, and shortest above 1.")
        self.linearization = Linearization(pde, model)
        size = self.linearization.size
        if size > self.MAX_SIZE:
            raise ValueError(
                f"The filter keeps a covariance of {size} x {size} weights; use a network "
                f"of at most {self.MAX_SIZE}, such as hidden_dims=[32, 32, 32], or optimizer 'lm'."
            )
        super().__init__(self.linearization.parameters, {"lr": 1.0})
        self.prior, self.memory, self.shortest, self.cap = prior, memory, shortest, cap
        #: ``S`` with ``P = S S^T``.
        self.root = math.sqrt(prior) * torch.eye(size, dtype=torch.float64)
        self.steps = 0
        self.rejected = 0  # batches skipped since the start
        self.retried = 0  # steps accepted only with a larger noise

    @property
    def covariance(self) -> torch.Tensor:
        """The covariance of the weights, ``P = S S^T``."""
        return self.root @ self.root.T

    def step(self, x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """One update on the rows of ``x, t`` and of fresh boundary and initial points."""
        lin, S = self.linearization, self.root
        pde = lin.pde
        pde._points_epoch = self.steps + 1  # fresh boundary and initial points for this step
        getattr(pde, "_fixed_points", {}).clear()
        state = lin.linearize(x, t)
        r, J = (v.cpu().to(torch.float64) for v in state.per_row())
        if not bool(torch.isfinite(J).all() and torch.isfinite(r).all()):
            raise FloatingPointError("The residual or its Jacobian is not finite.")
        theta = lin.read().cpu().to(torch.float64)
        accepted, noise = False, 1.0
        try:
            U, sigma, Vh = torch.linalg.svd(J @ S, full_matrices=False)
        except torch.linalg.LinAlgError:  # the batch is skipped below
            sigma = None
        if sigma is not None and bool(torch.isfinite(sigma).all()):
            SV, Ur = S @ Vh.T, U.T @ r
            for noise in self.NOISES:
                lin.write(theta - SV @ ((sigma / (sigma * sigma + noise)) * Ur))
                after = lin.loss(x, t)
                accepted = math.isfinite(after) and after <= 4.0 * state.loss
                if accepted:
                    self.retried += int(noise > 1.0)
                    break
        if accepted:
            forget = 1.0 - 1.0 / max(self.shortest, self.steps / self.memory)
            shrinkage = (1.0 + sigma * sigma / noise).rsqrt() - 1.0
            S = (S + SV @ (shrinkage[:, None] * Vh)) / math.sqrt(forget)
            variance = (S * S).sum(1)
            shrink = torch.clamp(self.cap * self.prior / variance.clamp_min(1e-300), max=1.0)
            if bool((shrink < 1.0).any()):
                S = shrink.sqrt()[:, None] * S
            self.root = S
        else:
            lin.write(theta)
            self.root = math.sqrt(self.prior) * torch.eye(S.shape[0], dtype=torch.float64)
            self.rejected += 1
        self.steps += 1
        return state.losses
