"""A solution marched in windows of time, each window a network of its own.

    u_k(x, t) = u_{k-1}(x, t_k) + (t - t_k) / (t_{k+1} - t_k) N_k(x, t),    t in [t_k, t_{k+1}]

- ``t_0 < ... < t_K``: the edges of the windows.
- ``N_k``: the network of window ``k``, trained by Levenberg-Marquardt on the rows of that
  window alone: the equation's residual and the boundary conditions. The start of the
  window is not a term of the loss, it holds exactly (``conditions="built_in"``,
  :meth:`~pinnrl.pdes.pde_base.PDEBase.build_in`, which also builds in dirichlet sides).
- ``u_{k-1}(x, t_k)``: the window before at its last time. In one space dimension it is
  handed over as a cubic spline through its values on a grid (:class:`Spline`), so the
  cost of a window does not grow with ``k``. Window 0 starts from the problem's initial
  condition.

A window sees the solution over a short time: a front that is thin in the whole domain is
wide in the window, and each network has its inputs scaled to its own window. One network
over the whole domain goes to a fixed point of the reaction on a travelling pulse, or lets
the pulse die; marching follows it (experiment D11: the Hodgkin-Huxley cable equation to
0.1 to 0.3 %, where one network of the same size has an error of 0.97).

A window must be trained to the end. Its error is the start of every window after it, and
nothing later corrects it: on the FitzHugh-Nagumo pulse 40 steps a window lose the pulse
and 150 keep it. On a problem one network already solves marching is not needed, and was
less accurate (the Nagumo front).

In two or more space dimensions there is no spline: window ``k`` takes the network of
window ``k - 1`` itself as its start, and so evaluates every network before it. A window
then costs more the later it is: on the heat equation in two dimensions the fourth took
2.7 times as long as the first.

The parts are known: windows in time (Wight and Zhao, 2020; Krishnapriyan et al., 2021;
Penwarden et al., 2023) and the start of a window built in (Roy and Castonguay, 2024).
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any

import torch
from scipy.interpolate import CubicSpline

from pinnrl.pdes.custom import CustomPDE

#: The network of a window unless ``model`` says otherwise: 3 x 32 ``tanh``.
NETWORK: dict[str, Any] = {"hidden_dims": [32, 32, 32], "layer_norm": False}
#: New residual points every this many steps.
RESAMPLE_EVERY = 5


class Spline:
    """Fields over ``x`` as a cubic spline through their values on a uniform grid.

    - What a window leaves to the next: ``u_k(x, t_{k+1})`` read once on ``nodes`` points,
      so window ``k + 1`` does not evaluate the networks before it.
    - Its second derivative in ``x`` is continuous, as a residual with ``u_xx`` needs. The
      third one jumps at the nodes and the fourth is zero between them.

    Called on ``x`` of shape ``(N, 1)`` it returns ``(N, fields)`` in the type of ``x``, and
    autograd differentiates it in ``x``. Outside the grid the end cells are continued.
    """

    def __init__(self, function: Callable, lo: float, hi: float, nodes: int = 4001):
        """Read ``function(x) -> (nodes, fields)`` on ``nodes`` points from ``lo`` to ``hi``."""
        x = torch.linspace(lo, hi, nodes, dtype=torch.float64)
        with torch.no_grad():
            values = function(x[:, None]).double().cpu().numpy()
        spline = CubicSpline(x.numpy(), values, axis=0)
        self.lo, self.h, self.last = float(lo), (hi - lo) / (nodes - 1), nodes - 2
        self.c = torch.as_tensor(spline.c, dtype=torch.float64)  # (4, nodes - 1, fields)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The fields at ``x`` (``(N, 1)``): ``(N, fields)``."""
        c = self.c.to(x.device, x.dtype)
        cell = ((x[:, 0].detach() - self.lo) / self.h).floor().clamp(0, self.last).long()
        # The cell's left node in the type of x. A number times an integer tensor is in
        # PyTorch's default type, float32: for float64 points that lost half the digits.
        s = x[:, :1] - (self.lo + self.h * cell[:, None].to(x.dtype))
        return ((c[0, cell] * s + c[1, cell]) * s + c[2, cell]) * s + c[3, cell]


def at_time(model: torch.nn.Module, time: float) -> Callable[[torch.Tensor], torch.Tensor]:
    """``x -> model(x, time)``: a network at one time, as a function of space."""

    def u0(x: torch.Tensor) -> torch.Tensor:
        return model(torch.cat([x, torch.full_like(x[:, :1], time)], dim=1))

    return u0


class Marched(torch.nn.Module):
    """The windows as one function: called on points, it sends each to its window.

    ``marched(points)`` takes ``(N, inputs)``, space then time, and returns ``(N, fields)``
    in the networks' precision, as a network does: ``pde.validate(marched)`` is the error
    over the whole time domain.

    - A point on an inner edge ``t_k`` belongs to window ``k``, the one that starts there.
    - A time before ``t_0`` goes to the first window and one after ``t_K`` to the last:
      their networks extrapolate.

    Attributes:
        edges: ``t_0 < ... < t_K``.
        models: The network of each window, the start of its window built in.
        problems: The problem of each window: the one marched, on ``[t_k, t_{k+1}]``, with
            what window ``k - 1`` handed over as its initial condition.
        history: Per window a dict: ``window`` (``k``), ``t`` (its two edges), ``steps``,
            ``loss`` (the loss at its last step), ``seconds`` (its training time) and
            ``error`` (the relative L2 error in the window against the exact solution,
            ``pde.validate``; ``None`` for a problem without one).
    """

    def __init__(self, edges: Sequence[float], models: Sequence[torch.nn.Module], problems: Sequence[CustomPDE], history: Sequence[dict[str, Any]]):  # fmt: skip
        super().__init__()
        self.edges = [float(edge) for edge in edges]
        self.models = torch.nn.ModuleList(models)
        self.problems = list(problems)
        self.history = list(history)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """The fields at ``points`` (``(N, inputs)``, space then time): ``(N, fields)``."""
        time = points[:, -1].detach().contiguous()
        inner = torch.tensor(self.edges[1:-1], dtype=time.dtype, device=time.device)
        window = torch.bucketize(time, inner, right=True)
        like = next(self.parameters())
        out = torch.zeros(len(points), len(self.problems[0].fields), dtype=like.dtype, device=like.device)  # fmt: skip
        for k, model in enumerate(self.models):
            here = window == k
            if bool(here.any()):
                out[here] = model(points[here])
        return out


def _edges(pde: CustomPDE, windows: int | Sequence[float]) -> list[float]:
    """The edges ``t_0 < ... < t_K`` from a number of equal windows or from the edges."""
    t_lo, t_hi = (float(v) for v in pde.time_domain)
    if isinstance(windows, (int, numbers.Integral)):  # numbers.Integral: numpy's integers
        if windows < 1:
            raise ValueError(f"march needs at least one window, not {windows}")
        return torch.linspace(t_lo, t_hi, int(windows) + 1, dtype=torch.float64).tolist()
    edges = [float(edge) for edge in windows]
    if len(edges) < 2 or any(b <= a for a, b in pairwise(edges)):
        raise ValueError(f"the edges of the windows must be two or more increasing times: {edges}")
    slack = 1e-9 * (t_hi - t_lo)
    if abs(edges[0] - t_lo) > slack or edges[-1] > t_hi + slack:
        raise ValueError(
            f"the edges must start at {t_lo:g}, where the initial condition is given, and end "
            f"inside the time domain, by {t_hi:g}; got {edges[0]:g} to {edges[-1]:g}"
        )
    return edges


def _check(pde: Any) -> None:
    """Raise for a problem :func:`march` does not cover, with the reason."""
    if not isinstance(pde, CustomPDE):
        raise TypeError(
            "march builds the problem again on each window (CustomPDE.window): it takes a "
            f"CustomPDE, not {type(pde).__name__}"
        )
    name = pde.config.name
    if pde.initial_condition is None:
        raise ValueError(
            f"{name}: march needs an initial condition, the first window is built on it "
            "(a steady problem has none)"
        )
    if pde.time_order >= 2:
        raise ValueError(
            f"{name}: second order in time. A window hands the next one u(x, t_k) alone, "
            "and this equation also needs u_t there"
        )
    if pde.config.trainable_parameters or len(pde.unknown_functions) > 0:
        raise ValueError(
            f"{name}: march solves a forward problem. A trainable parameter or an unknown "
            "function would be identified again in every window, each with its own value"
        )
    if pde.sensors or pde.observation_data is not None:
        raise ValueError(
            f"{name}: march solves a forward problem. Records (observation data, sensors) "
            "would enter the loss of every window, those outside its times too"
        )
    if pde.parametric:
        raise ValueError(
            f"{name}: parametric axes {pde.parametric} are not covered: a hand-over across "
            "them was not tried"
        )
    axis = pde.spatial_coordinates[0]
    order = max((c.count(axis) for e in pde._equations for _, c in e.derivatives), default=0)
    if pde.dimension == 1 and order > 3:
        raise ValueError(
            f"{name}: a derivative of order {order} in {axis}. The hand-over between windows "
            "is a cubic spline, whose fourth derivative is zero: the equation would lose the "
            "term of the window before"
        )


def march(
    pde: CustomPDE,
    windows: int | Sequence[float],
    steps: int,
    *,
    model: Mapping[str, Any] | None = None,
    points: int = 2000,
    nodes: int = 4001,
    seed: int = 0,
    say: Callable[[str], Any] | None = None,
) -> Marched:
    """Solve ``pde`` window by window in time, each window a new network.

    Each window is the problem on ``[t_k, t_{k+1}]`` (:meth:`CustomPDE.window
    <pinnrl.pdes.custom.CustomPDE.window>`) with its start built into the network, trained
    for ``steps`` steps of Levenberg-Marquardt (``optimizer="lm"``, float64) with the
    inputs and outputs scaled (``normalize=True``). See the module's text for the method.

    Args:
        pde: The problem: first order in time, with an initial condition and nothing to
            identify. An ordinary differential equation is marched too. It is not changed.
        windows: The number of equal windows over the time domain, or their edges
            ``t_0 < ... < t_K`` with ``t_0`` the start of the time domain.
        steps: Steps of Levenberg-Marquardt per window. A window must be trained to the
            end: its error is the start of every window after it.
        model: The network of a window, keys of the ``feedforward`` architecture as in
            ``build_trainer(model=...)``. Default ``hidden_dims=[32, 32, 32]`` without
            layer normalization; Levenberg-Marquardt is for a few thousand weights.
        points: Residual points per step, drawn again every five steps; a quarter as
            many on the boundary.
        nodes: Nodes of the spline that hands a window's last time to the next, in one
            space dimension. Not used in two or more, where the network itself is handed
            over and a window costs more the later it is.
        seed: PyTorch's seed, set once at the start.
        say: Called with a line of text after each window (``print`` to follow the run).

    Returns:
        :class:`Marched`: the solution as one function, with ``edges``, ``models``,
        ``problems`` and ``history``.

    Raises:
        TypeError: For a problem that is not a :class:`~pinnrl.pdes.custom.CustomPDE`.
        ValueError: For a problem without an initial condition, of second order in time,
            with something to identify, with records or with parametric axes; in one
            space dimension, for a derivative of order four or more in space; for edges
            that do not increase or leave the time domain; for ``steps < 1``.
    """
    _check(pde)
    edges = _edges(pde, windows)
    if steps < 1:
        raise ValueError(f"march needs at least one step per window, not {steps}")
    torch.manual_seed(seed)
    models: list[torch.nn.Module] = []
    problems: list[CustomPDE] = []
    history: list[dict[str, Any]] = []
    for k, (t0, t1) in enumerate(pairwise(edges)):
        initial: Callable | None = None
        if k > 0:  # what the window before leaves: its network at its last time
            initial = at_time(models[-1], t0)
            if pde.dimension == 1:
                initial = Spline(initial, *pde.domain[0], nodes=nodes)
        problem = pde.window(t0, t1, initial)
        trainer = problem.build_trainer(
            "feedforward",
            model={**NETWORK, **(model or {})},
            normalize=True,
            conditions="built_in",
            optimizer="lm",
            batch_size=points,
            num_boundary_points=max(points // 4, 1),
        )
        out = trainer.train_steps(num_steps=steps, resample_every=RESAMPLE_EVERY)
        loss, seconds, error = out["loss"][-1], out["train_time_s"], None
        text = f"window {k + 1}/{len(edges) - 1}  t {t0:g} to {t1:g}  loss {loss:.2e}"
        if problem.has_exact_solution:
            drawn = torch.get_rng_state()  # grading must not move the run's random numbers
            error = problem.validate(trainer.model)["l2_error"]
            torch.set_rng_state(drawn)
            text += f"  error {error:.2e}"
        if say is not None:
            say(f"{text}  {seconds:.1f} s")
        models.append(trainer.model)
        problems.append(problem)
        history.append(dict(window=k, t=(t0, t1), steps=out["steps"], loss=loss, seconds=seconds, error=error))  # fmt: skip
    return Marched(edges, models, problems, history)
