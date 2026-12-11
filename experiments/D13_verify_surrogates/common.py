"""D13: the shared pieces. Models the package did not build, their training, the measurement.

Nothing here uses the package's trainer or networks: the models are plain ``torch.nn.Module``
objects trained by loops written in this file, so that ``error_fit`` and ``error_map`` see
what an outside user would hand them.
"""

from __future__ import annotations

import copy
import json
import math
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)
warnings.simplefilter("ignore")

from pinnrl.analysis import error_fit, error_map  # noqa: E402

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)

#: Snapshots are taken the first time the true error falls under each of these.
TARGETS = (3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)

ACTIVATIONS: dict[str, Callable] = {
    "tanh": torch.tanh,
    "sin": torch.sin,
    "gelu": torch.nn.functional.gelu,
    "softplus": torch.nn.functional.softplus,
    "silu": torch.nn.functional.silu,
    "relu": torch.relu,
}


def bounds_of(pde: Any) -> list[tuple[float, float]]:
    """The box of the model's inputs: every space direction, then time."""
    return [
        *[(float(a), float(b)) for a, b in pde.domain],
        tuple(float(v) for v in pde.time_domain),
    ]


class MLP(torch.nn.Module):
    """A plain network: inputs mapped to [-1, 1], optional Fourier features, dense layers.

    ``fourier > 0``: the first layer is ``[sin(s B), cos(s B)]`` with ``B`` fixed,
    ``N(0, fourier_scale^2)``. ``activation="sin"`` with ``omega`` gives a SIREN-like network.
    """

    def __init__(self, bounds, outputs=1, width=64, depth=3, activation="tanh", fourier=0, fourier_scale=2.0, omega=1.0, seed=0, dtype=torch.float32):  # fmt: skip
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        low = torch.tensor([b[0] for b in bounds], dtype=dtype)
        high = torch.tensor([b[1] for b in bounds], dtype=dtype)
        self.register_buffer("low", low)
        self.register_buffer("span", torch.where(high > low, high - low, torch.ones_like(low)))
        self.activation, self.omega = activation, float(omega)
        inputs = len(bounds)
        if fourier:
            B = fourier_scale * torch.randn(inputs, fourier, generator=generator)
            self.register_buffer("B", B.to(dtype))
            inputs = 2 * fourier
        else:
            self.B = None
        sizes = [inputs] + [width] * depth + [outputs]
        self.layers = torch.nn.ModuleList()
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            layer = torch.nn.Linear(fan_in, fan_out, dtype=dtype)
            bound = math.sqrt(6.0 / (fan_in + fan_out))  # Glorot, from the seeded generator
            with torch.no_grad():
                layer.weight.copy_(
                    (2 * torch.rand(fan_out, fan_in, generator=generator) - 1) * bound
                )
                layer.bias.zero_()
            self.layers.append(layer)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = 2.0 * (z - self.low) / self.span - 1.0
        if self.B is not None:
            projected = h @ self.B
            h = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        act = ACTIVATIONS[self.activation]
        for index, layer in enumerate(self.layers[:-1]):
            h = layer(h)
            h = act(self.omega * h) if (self.activation == "sin" and index == 0) else act(h)
        return self.layers[-1](h)


def rms(values: torch.Tensor) -> float:
    return float(values.double().pow(2).mean().sqrt())


def sample_box(bounds, n: int, generator: torch.Generator) -> torch.Tensor:
    """``n`` uniform points of the box, float64, ``(n, inputs)``."""
    low = torch.tensor([b[0] for b in bounds], dtype=torch.float64)
    high = torch.tensor([b[1] for b in bounds], dtype=torch.float64)
    return low + (high - low) * torch.rand(n, len(bounds), generator=generator, dtype=torch.float64)


def exact_of(pde: Any, exact: Callable | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """``points (N, inputs) float64 -> exact (N, fields) float64``."""
    d = int(pde.dimension)

    def values(points: torch.Tensor) -> torch.Tensor:
        points = points.double()
        if exact is not None:
            return exact(points[:, :d], points[:, d:]).double().reshape(points.shape[0], -1)
        return (
            pde.exact_solution(points[:, :d], points[:, d:]).double().reshape(points.shape[0], -1)
        )

    return values


def true_error(model: torch.nn.Module, truth: Callable, points: torch.Tensor) -> float:
    """``rms(u_model - u_exact) / rms(u_exact)`` on ``points``."""
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        u = model(points.to(dtype)).double()
    reference = truth(points)
    return rms(u - reference) / rms(reference)


class Snapshots:
    """Keeps the model's state the first time the true error is under each target."""

    def __init__(self, model, truth, bounds, targets=TARGETS, seed=123, n=4096):
        self.model, self.truth, self.targets = model, truth, list(targets)
        self.points = sample_box(bounds, n, torch.Generator().manual_seed(seed))
        self.reference = truth(self.points)  # once: a reference by quadrature is not cheap
        self.kept: list[dict] = []
        self.curve: list[tuple[int, float]] = []

    def _error(self) -> float:
        dtype = next(self.model.parameters()).dtype
        with torch.no_grad():
            u = self.model(self.points.to(dtype)).double()
        return rms(u - self.reference) / rms(self.reference)

    def look(self, step: int) -> float:
        error = self._error()
        self.curve.append((step, error))
        while self.targets and error < self.targets[0]:
            target = self.targets.pop(0)
            if self.targets and error < self.targets[0]:
                continue  # fell through two targets at once: keep it under the lower one
            self.kept.append(dict(step=step, target=target, error=error, state=copy.deepcopy(self.model.state_dict())))  # fmt: skip
        return error

    def last(self, step: int) -> None:
        """The final state, when it is not already the last one kept."""
        if not self.kept or self.kept[-1]["step"] != step:
            error = self._error()
            self.kept.append(dict(step=step, target=None, error=error, state=copy.deepcopy(self.model.state_dict())))  # fmt: skip


def train_data(model, truth, bounds, steps, snapshots: Snapshots, lr=3e-3, final_lr=3e-5, n_data=10_000, batch=1000, seed=0, every=50, log=print):  # fmt: skip
    """Adam on a fixed set of samples of the exact solution: no physics in the loss."""
    generator = torch.Generator().manual_seed(1000 + seed)
    dtype = next(model.parameters()).dtype
    points = sample_box(bounds, n_data, generator)
    inputs, values = points.to(dtype), truth(points).to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    decay = (final_lr / lr) ** (1.0 / max(steps, 1))
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, decay)
    snapshots.look(0)
    for step in range(1, steps + 1):
        index = torch.randint(0, n_data, (batch,), generator=generator)
        loss = (model(inputs[index]) - values[index]).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % every == 0:
            error = snapshots.look(step)
            if step % (every * 20) == 0:
                log(f"  data step {step:6d} loss {float(loss):.2e} true error {error:.2e}")
        if not snapshots.targets:
            break
    snapshots.last(step)


def train_pinn(model, pde, steps, snapshots: Snapshots, lr=2e-3, final_lr=2e-5, n_points=2000, resample=10, every=50, log=print):  # fmt: skip
    """Adam on the loss of ``pde`` (residual, boundary, initial): a PINN, by a loop of this file.

    ``pde`` may be a problem with a wrong coefficient; the snapshots are judged against the
    right one through ``snapshots.truth``.
    """
    dtype = next(model.parameters()).dtype
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    decay = (final_lr / lr) ** (1.0 / max(steps, 1))
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, decay)
    snapshots.look(0)
    x = t = None
    for step in range(1, steps + 1):
        if (step - 1) % resample == 0:
            pde._points_epoch = step
            getattr(pde, "_fixed_points", {}).clear()
            x, t = pde.generate_collocation_points(n_points)
            x, t = x.to(dtype), t.to(dtype)
        loss = pde.compute_loss(model, x, t)["total"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % every == 0:
            error = snapshots.look(step)
            if step % (every * 20) == 0:
                log(f"  pinn step {step:6d} loss {float(loss):.2e} true error {error:.2e}")
        if not snapshots.targets:
            break
    snapshots.last(step)


def verdict(trusted: bool, ratio: float) -> str:
    """How a measurement counts under the kill rule."""
    off = abs(ratio - 1.0)
    if trusted:
        return "ok" if off <= 0.10 else ("trusted, 10-25 % off" if off <= 0.25 else "FALSE TRUST")
    return "false refusal" if off <= 0.10 else "refused"


def measure(pde: Any, model: torch.nn.Module, truth: Callable, with_map: bool = False, **options: Any) -> dict:  # fmt: skip
    """``error_fit`` on ``model`` against the truth on the fit's own sample; ``error_map`` too."""
    start = time.perf_counter()
    fit = error_fit(pde, model, **options)
    exact = truth(fit.points).reshape(fit.solution.shape)
    true = fit.solution.double() - exact
    true_relative = rms(true) / rms(exact)
    ratio = fit.relative_error / true_relative
    record = dict(
        true=true_relative,
        measured=fit.relative_error,
        ratio=ratio,
        field=rms(fit.error.double() - true) / rms(true),
        left=fit.left,
        moved=fit.moved,
        again=getattr(fit, "again", None),  # not in the package when cases 1-6 ran
        jumps=getattr(fit, "jumps", None),  # nor this one, before case 7
        trusted=bool(fit.trusted),
        fit="second" if fit.output_features else "first",
        scale=fit.scale,
        tried=fit.tried,
        tried_output=fit.tried_output,
        verdict=verdict(bool(fit.trusted), ratio),
        seconds=time.perf_counter() - start,
        options={k: (list(v) if isinstance(v, tuple) else v) for k, v in options.items()},
        dtype=str(next(model.parameters()).dtype),
    )
    if with_map:
        try:
            grid = error_map(pde, model)
            x, t = np.meshgrid(grid.x, grid.t)  # time first, as the map
            nodes = torch.tensor(np.stack([x.ravel(), t.ravel()], axis=1), dtype=torch.float64)
            exact = truth(nodes).numpy().T.reshape(grid.solution.shape)
            true = grid.solution - exact
            size = float(np.sqrt(np.mean(true**2)))
            true_relative = size / float(np.sqrt(np.mean(exact**2)))
            ratio = grid.relative_error / true_relative
            record["map"] = dict(
                true=true_relative,
                measured=grid.relative_error,
                ratio=ratio,
                field=float(np.sqrt(np.mean((grid.error - true) ** 2))) / size,
                spread=grid.spread,
                again=getattr(grid, "again", None),
                jumps=getattr(grid, "jumps", None),
                trusted=bool(grid.trusted),
                verdict=verdict(bool(grid.trusted), ratio),
            )
        except Exception as problem:  # the map does not cover it: say why
            record["map"] = dict(failed=f"{type(problem).__name__}: {problem}"[:300])
    return record


def line(record: dict) -> str:
    text = (
        f"true {record['true']:.2e} measured {record['measured']:.2e} ratio {record['ratio']:.3f} "
        f"field {record['field']:.3f} left {record['left']:.1e} moved {record['moved']:.1e} "
        f"{'trusted' if record['trusted'] else 'NOT trusted'} fit {record['fit']}@{record['scale']:g} "
        f"-> {record['verdict']} ({record['seconds']:.0f}s)"
    )
    grid = record.get("map")
    if grid and "failed" not in grid:
        text += (
            f" | map: measured {grid['measured']:.2e} ratio {grid['ratio']:.3f} field {grid['field']:.3f} "
            f"spread {grid['spread']:.2f} {'trusted' if grid['trusted'] else 'NOT trusted'}"
        )
    elif grid:
        text += f" | map failed: {grid['failed'][:80]}"
    return text


def save(name: str, payload: dict) -> Path:
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1))
    return path
