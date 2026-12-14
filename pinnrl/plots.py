"""Plots of PINN solutions and training runs.

One module for every figure pinnrl draws:

* :func:`plot_solution` — exact and predicted solution surfaces (the dashboard).
* :func:`save_training_plots` — the figures :class:`~pinnrl.training.trainer.PDETrainer`
  writes into a run's ``visualizations/`` folder: training history, solution
  comparison and collocation-point evolution.

Model, exact solution and residual are evaluated on a slice of the domain by
:func:`field_slice`, shared by the solution plots and the run's live snapshot: it
chooses the axes to draw from the problem (an ODE, a steady problem, a system,
any number of space dimensions). Plotly figures are always saved as HTML; a PNG
copy is written only when ``kaleido`` is installed.
"""

import importlib.util
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

_HAS_KALEIDO = importlib.util.find_spec("kaleido") is not None
_LOGGER = logging.getLogger(__name__)


def _write_plotly(fig, save_path):
    """Write ``fig`` as HTML, plus the static image at ``save_path`` if possible."""
    html_path = os.path.splitext(save_path)[0] + ".html"
    fig.write_html(html_path)
    if _HAS_KALEIDO:
        fig.write_image(save_path)
    _LOGGER.info(f"Saved {html_path}")


def solution_grid(
    model, pde, n: int, t: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Evaluate ``model`` and ``pde.exact_solution`` on a regular grid.

    1-D PDEs use an ``(x, t)`` grid over the whole time domain, or the single
    time ``t`` when given. PDEs with two space axes or more use an ``(x1, x2)``
    grid at time ``t`` (default: the start of the time domain), the further axes
    at the middle of their intervals. Only the first field of a system is
    returned; :func:`field_slice` gives every field and picks the axes from the
    problem.

    Args:
        model: Trained network; its parameters' device is used.
        pde: PDE providing the domain and ``exact_solution``.
        n: Points per axis.
        t: Optional time of the slice.

    Returns:
        ``(A, B, u_pred, u_exact)``, each of shape ``(n, n)`` (or ``(n, 1)``
        for a single-time 1-D slice), with ``A, B`` the grid coordinates and
        ``u_pred`` the model's output channel 0. ``u_exact`` is ``None`` when
        the PDE has no exact solution.
    """
    device = next(model.parameters()).device
    t_lo, t_hi = float(pde.time_domain[0]), float(pde.time_domain[1])
    if pde.dimension == 1:
        a = torch.linspace(pde.domain[0][0], pde.domain[0][1], n, device=device)
        b = (
            torch.tensor([float(t)], device=device)
            if t is not None
            else torch.linspace(t_lo, t_hi, n, device=device)
        )
        A, B = torch.meshgrid(a, b, indexing="ij")
        x = A.reshape(-1, 1)
        tt = B.reshape(-1, 1)
    else:
        a = torch.linspace(pde.domain[0][0], pde.domain[0][1], n, device=device)
        b = torch.linspace(pde.domain[1][0], pde.domain[1][1], n, device=device)
        A, B = torch.meshgrid(a, b, indexing="ij")
        others = [  # further space axes are held at the middle of their intervals
            torch.full_like(A.reshape(-1), 0.5 * (float(lo) + float(hi)))
            for lo, hi in list(pde.domain)[2:]
        ]
        x = torch.stack([A.reshape(-1), B.reshape(-1), *others], dim=1)
        tt = torch.full((x.shape[0], 1), t_lo if t is None else float(t), device=device)
    with torch.no_grad():
        u_pred = model(torch.cat([x, tt], dim=1))[:, 0:1]
        u_exact = pde.exact_solution(x, tt)
    if u_exact is not None:
        u_exact = u_exact.reshape(x.shape[0], -1)[:, 0:1]  # a system: its first field
    shape = A.shape
    return (
        A.cpu().numpy(),
        B.cpu().numpy(),
        u_pred.reshape(shape).cpu().numpy(),
        None if u_exact is None else u_exact.reshape(shape).cpu().numpy(),
    )


def _log_min_error(pred: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """log10 of the smaller of the absolute and relative error."""
    abs_error = np.abs(pred - exact)
    rel_error = np.abs((pred - exact) / (exact + 1e-10))
    return np.log10(np.minimum(abs_error, rel_error) + 1e-10)


@dataclass
class FieldSlice:
    """The fields of a problem on a grid over one or two of its axes.

    Attributes:
        axes: Names of the axes drawn: ``("x", "t")``, ``("x", "y")``, or one name for a line.
        coordinates: The grid's values along each drawn axis (1-D arrays).
        fixed: The value of every axis that is not drawn.
        fields: Names of the fields.
        predicted: The network, of shape ``(fields, *shape)`` with ``shape`` the lengths of
            ``coordinates`` (rows along the first axis).
        exact: The exact solution in the same shape, or ``None`` without one.
        residual: The equations' residuals, ``(equations, *shape)``; ``None`` unless asked for.
    """

    axes: tuple[str, ...]
    coordinates: tuple[np.ndarray, ...]
    fixed: dict[str, float]
    fields: tuple[str, ...]
    predicted: np.ndarray
    exact: np.ndarray | None = None
    residual: np.ndarray | None = None

    @property
    def caption(self) -> str:
        """The axes that are not drawn and their values: ``"t = 2.5, z = 0.5"``."""
        return ", ".join(f"{name} = {value:.3g}" for name, value in self.fixed.items())


def field_slice(model, pde, n: int, t: float | None = None, residual: bool = False) -> FieldSlice:
    """Evaluate ``model``, the exact solution and the residual on a slice of the domain.

    What is drawn follows from the problem:

    * an ODE: a line over time;
    * one space axis: the surface over that axis and the whole time domain, or a
      line for a steady problem;
    * two space axes or more: the surface over the first two, at time ``t`` and
      with the further axes at the middle of their intervals.

    Args:
        model: Trained network; the points take its device and precision.
        pde: The problem: its domain, its exact solution and its residual.
        n: Points per drawn axis.
        t: Time of the slice when time is not drawn (default: the start of the time domain).
        residual: Also evaluate ``pde.compute_residual`` on the slice.

    Returns:
        The :class:`FieldSlice`. Every field of a system is in it.
    """
    weights = next(model.parameters())
    options = {"device": weights.device, "dtype": weights.dtype}
    names = tuple(getattr(pde, "spatial_coordinates", ()) or ())
    if len(names) != len(pde.domain):  # a shipped equation class names no axes
        names = ("x", "y", "z")[: len(pde.domain)] if len(pde.domain) <= 3 else ()
        names = names or tuple(f"x{i + 1}" for i in range(len(pde.domain)))
    intervals = {
        name: (float(lo), float(hi)) for name, (lo, hi) in zip(names, pde.domain, strict=False)
    }
    t_lo, t_hi = float(pde.time_domain[0]), float(pde.time_domain[1])
    timed = bool(getattr(pde, "time_dependent", True))
    space = [] if getattr(pde, "is_ode", False) else list(names)  # an ODE's space column is unused
    drawn = space[:2] if len(space) >= 2 else space + (["t"] if timed else [])
    intervals["t"] = (t_lo, t_hi)
    lines = [torch.linspace(*intervals[name], n, **options) for name in drawn]
    grids = dict(zip(drawn, torch.meshgrid(*lines, indexing="ij"), strict=False))
    shape = (n,) * len(drawn)
    count = n ** len(drawn)

    fixed: dict[str, float] = {}
    columns = []
    for name in names:
        if name in grids:
            columns.append(grids[name].reshape(-1))
            continue
        middle = 0.5 * sum(intervals[name])
        if name in space:
            fixed[name] = middle
        columns.append(torch.full((count,), middle, **options))
    x = torch.stack(columns, dim=1)
    if "t" in grids:
        tt = grids["t"].reshape(-1, 1)
    else:
        at = float(t) if timed and t is not None else t_lo  # a steady problem has no time
        if timed:
            fixed["t"] = at
        tt = torch.full((count, 1), at, **options)

    def panels(values) -> np.ndarray:  # (count, k) -> (k, *shape)
        values = values.detach().reshape(count, -1)
        return values.T.reshape(-1, *shape).cpu().numpy()

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            predicted = panels(model(torch.cat([x, tt], dim=1)))
            exact = pde.exact_solution(x, tt)
        residuals = None
        if residual:
            x_g, t_g = x.clone().requires_grad_(True), tt.clone().requires_grad_(True)
            residuals = panels(pde.compute_residual(model, x_g, t_g))
    finally:
        model.train(was_training)

    fields = tuple(getattr(pde, "fields", ()) or ())
    if len(fields) != len(predicted):
        fields = (
            ("u",) if len(predicted) == 1 else tuple(f"u{i + 1}" for i in range(len(predicted)))
        )
    return FieldSlice(
        axes=tuple(drawn),
        coordinates=tuple(line.cpu().numpy() for line in lines),
        fixed=fixed,
        fields=fields,
        predicted=predicted,
        exact=None if exact is None else panels(exact),
        residual=residuals,
    )


_SCENE_AXIS = dict(
    showgrid=True,
    zeroline=True,
    showline=True,
    showticklabels=True,
    showspikes=False,
    showbackground=True,
    backgroundcolor="rgba(240, 240, 240, 0.5)",
)


def _surface_grids(coordinates):
    return np.meshgrid(*coordinates, indexing="ij")


def fields_figure(
    axes, coordinates, panels, names, title: str, colorscale: str = "viridis", value: str = "u"
) -> go.Figure:
    """One panel per field: a surface over two axes, a line over one.

    Args:
        axes: Names of the one or two axes drawn.
        coordinates: The grid's values along each of them (1-D arrays).
        panels: ``(fields, *shape)`` values, rows along the first axis (as in :class:`FieldSlice`).
        names: A name per panel.
        title: The figure's title.
        colorscale: Plotly colour scale of the surfaces.
        value: Label of the value axis.
    """
    if len(axes) == 1:
        fig = go.Figure(
            [
                go.Scatter(x=coordinates[0], y=panel, mode="lines", name=name)
                for panel, name in zip(panels, names, strict=False)
            ]
        )
        fig.update_layout(
            title=title,
            xaxis_title=axes[0],
            yaxis_title=value,
            showlegend=len(panels) > 1,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        return fig
    A, B = _surface_grids(coordinates)
    scene = dict(
        xaxis=dict(title=axes[0], **_SCENE_AXIS),
        yaxis=dict(title=axes[1], **_SCENE_AXIS),
        zaxis=dict(title=value, **_SCENE_AXIS),
        camera=dict(
            up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0), eye=dict(x=1.5, y=1.5, z=1.5)
        ),
        dragmode="turntable",
        aspectmode="cube",
    )
    if len(panels) == 1:
        fig = go.Figure(
            data=[go.Surface(x=A, y=B, z=panels[0], colorscale=colorscale, showscale=False)]
        )
        fig.update_layout(scene=scene)
    else:
        fig = make_subplots(
            rows=1,
            cols=len(panels),
            specs=[[{"type": "surface"}] * len(panels)],
            subplot_titles=list(names),
        )
        for column, (panel, name) in enumerate(zip(panels, names, strict=False), start=1):
            fig.add_trace(
                go.Surface(x=A, y=B, z=panel, colorscale=colorscale, showscale=False, name=name),
                row=1,
                col=column,
            )
        fig.update_scenes(**scene)
    fig.update_layout(title=title, margin=dict(l=0, r=0, b=0, t=40))
    return fig


def snapshot_figures(data) -> tuple[go.Figure, go.Figure, str]:
    """The predicted and residual figures of a run's ``live_snapshot.npz``, and their caption.

    Args:
        data: The loaded snapshot, as :meth:`~pinnrl.training.trainer.PDETrainer.train`
            writes it. A snapshot of an earlier version (one field, always a surface) is read too.
    """
    files = set(data.files)
    predicted, residual = np.asarray(data["u_pred"]), np.asarray(data["residual"])
    x_label = str(data["x_label"]) if "x_label" in files else "x"
    y_label = str(data["y_label"]) if "y_label" in files else "t"
    epoch = int(data["epoch"]) if "epoch" in files else 0
    caption = f"Snapshot @ epoch {epoch}"
    if "fields" in files:
        fields = tuple(str(name) for name in data["fields"])
        fixed = str(data["fixed"])
        if fixed:
            caption += f"  (slice at {fixed})"
    else:  # before v0.9: one field, rows along the second axis
        predicted, residual = predicted.T[None], residual.T[None]
        fields = ("u",)
        dimension = int(data["dimension"]) if "dimension" in files else 1
        fixed_t = float(data["fixed_t"]) if "fixed_t" in files else float("nan")
        if dimension == 2 and not np.isnan(fixed_t):
            caption += f"  (slice at t = {fixed_t:.3f})"
    lines = np.asarray(data["axis_y"]).size == 0
    axes = (x_label,) if lines else (x_label, y_label)
    coordinates = (data["axis_x"],) if lines else (data["axis_x"], data["axis_y"])
    predicted_fig = fields_figure(
        axes, coordinates, predicted, fields, "Predicted solution", "viridis", "u"
    )
    if residual.size == 0:
        why = str(data["residual_error"]) if "residual_error" in files else ""
        residual_fig = go.Figure()
        residual_fig.update_layout(
            title="PDE residual",
            annotations=[
                dict(
                    text=f"Residual not available: {why}",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                )
            ],
        )
    else:
        equations = (
            ("residual",)
            if len(residual) == 1
            else tuple(f"equation {i + 1}" for i in range(len(residual)))
        )
        residual_fig = fields_figure(
            axes, coordinates, residual, equations, "PDE residual", "RdBu", "residual"
        )
    return predicted_fig, residual_fig, caption


# ---------------------------------------------------------------------------
# Dashboard: exact vs predicted surfaces
# ---------------------------------------------------------------------------


def plot_solution(
    model,
    pde,
    num_points: int = 1000,
    save_path: str | None = None,
    return_figs: bool = False,
    time_point: float | None = None,
):
    """Exact and predicted solution as two interactive figures, a panel per field.

    The axes come from the problem (:func:`field_slice`): surfaces over ``(x, t)`` or over
    the first two space axes, lines for an ODE or a steady problem on one axis.

    Args:
        model: The trained PINN model.
        pde: The PDE instance.
        num_points: Total grid points (``sqrt(num_points)`` per axis, and as many
            time frames for an animated plot).
        save_path: Optional ``.html`` path; writes ``*_exact.html`` and ``*_predicted.html``.
        return_figs: Return ``(exact_fig, predicted_fig)`` instead of saving/showing.
        time_point: Time of the slice for a problem drawn over space alone (animated
            over time when omitted). A problem on one space axis always shows the
            whole ``(x, t)`` surface: a single-time slice of it is a line, which a
            surface cannot draw.
    """
    n = int(np.sqrt(num_points))
    first = field_slice(model, pde, n, time_point)
    slices, labels = [first], []
    if "t" in first.fixed and time_point is None:  # drawn over space alone: animate over time
        times = np.linspace(float(pde.time_domain[0]), float(pde.time_domain[1]), n)
        slices += [field_slice(model, pde, n, float(t)) for t in times[1:]]
        labels = [f"t={t:.2f}" for t in times]

    where = f" ({first.caption})" if first.fixed and not labels else ""
    value = "u" if len(first.fields) > 1 else first.fields[0]
    predicted_fig = fields_figure(
        first.axes, first.coordinates, first.predicted, first.fields,
        f"PINN Prediction{where}", "plasma", value,
    )  # fmt: skip
    if first.exact is None:
        exact_fig = go.Figure()
        exact_fig.update_layout(title="No exact solution configured")
    else:
        exact_fig = fields_figure(
            first.axes, first.coordinates, first.exact, first.fields[: len(first.exact)],
            f"Exact Solution{where}", "viridis", value,
        )  # fmt: skip
    if labels:
        A, B = _surface_grids(first.coordinates)

        def frames(pick):
            return [
                go.Frame(
                    data=[go.Surface(x=A, y=B, z=z) for z in pick(piece)],
                    traces=list(range(len(pick(piece)))),
                    name=label,
                )
                for piece, label in zip(slices, labels, strict=False)
            ]

        sliders = [
            dict(
                steps=[dict(method="animate", args=[[label]], label=label) for label in labels],
                currentvalue=dict(visible=True, prefix="Time: "),
                len=0.9,
            )
        ]
        predicted_fig.frames = frames(lambda piece: piece.predicted)
        predicted_fig.update_layout(sliders=sliders)
        if first.exact is not None:
            exact_fig.frames = frames(lambda piece: piece.exact)
            exact_fig.update_layout(sliders=sliders)

    if return_figs:
        return exact_fig, predicted_fig
    if save_path:
        exact_fig.write_html(save_path.replace(".html", "_exact.html"))
        predicted_fig.write_html(save_path.replace(".html", "_predicted.html"))
    else:  # pragma: no cover - opens a browser
        exact_fig.show()
        predicted_fig.show()


# ---------------------------------------------------------------------------
# Post-training figures for a PDETrainer run
# ---------------------------------------------------------------------------


def loss_curve_epochs(history, validation_frequency):
    """1-based x positions for the per-epoch losses and for ``val_loss``.

    Every ``*_loss`` series except ``val_loss`` has one value per epoch. The
    trainer validates at 0-based epochs ``0, f, 2f, ...``, i.e. 1-based epochs
    ``1, f + 1, 2f + 1, ...``.
    """
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    val = [1 + k * validation_frequency for k in range(len(history.get("val_loss", [])))]
    return epochs, val


def plot_training_history(trainer, save_path=None):  # pragma: no cover
    """Loss curves on a log axis, plus loss-weight curves when adaptive weights are on.

    Only the ``*_loss`` series are drawn: ``val_loss`` at the epochs it was
    measured, the others once per epoch. The learning rate and parameter
    trajectories are not losses and are left out.
    """
    history = trainer.history
    epochs, val_epochs = loss_curve_epochs(history, trainer.validation_frequency)
    loss_keys = [key for key, values in history.items() if key.endswith("_loss") and values]
    weights = np.array(history.get("loss_weights", []))
    with_weights = trainer.use_adaptive_weights and len(weights) > 0
    if with_weights:
        fig = make_subplots(rows=2, cols=1, subplot_titles=("Losses", "Loss Weights"))
    else:
        fig = go.Figure()
    loss_cell = {"row": 1, "col": 1} if with_weights else {}
    for key in loss_keys:
        x = val_epochs if key == "val_loss" else epochs[: len(history[key])]
        fig.add_trace(go.Scatter(x=x, y=history[key], name=key, mode="lines"), **loss_cell)
    if with_weights:
        for i, component in enumerate(["residual", "boundary", "initial"]):
            if i < weights.shape[1]:
                fig.add_trace(
                    go.Scatter(
                        x=epochs[: len(weights)],
                        y=weights[:, i],
                        name=f"{component}_weight",
                        mode="lines",
                    ),
                    row=2,
                    col=1,
                )
        fig.update_layout(title="Training History", height=800)
        fig.update_yaxes(type="log", title="Loss", row=1, col=1)
        fig.update_yaxes(title="Weight Value", row=2, col=1)
        fig.update_xaxes(title="Epoch", row=2, col=1)
    else:
        fig.update_layout(
            title="Training History", xaxis_title="Epoch", yaxis_title="Loss", yaxis_type="log"
        )
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        _write_plotly(fig, save_path)


def plot_solution_comparison(trainer, num_points=50, save_path=None):
    """Exact, predicted and log-error panels side by side, a row per field.

    ``num_points`` is the grid size per axis. A problem drawn over space alone gets ten
    time frames with a slider and a Play button; an ODE or a steady problem on one axis
    is drawn as lines. Skipped when the PDE has no exact solution.

    Returns:
        The figure, or ``None`` when there is no exact solution.
    """
    pde, model = trainer.pde, trainer.model
    if not pde.has_exact_solution:
        _LOGGER.info("No exact solution configured; skipping the solution comparison plot")
        return None
    first = field_slice(model, pde, num_points)
    assert first.exact is not None  # has_exact_solution was checked above
    compared = min(len(first.exact), len(first.fields))
    fields = first.fields[:compared]

    if len(first.axes) == 1:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("Exact (dashed) and PINN Predicted", "Log Min Error"),
        )
        x = first.coordinates[0]
        for i, name in enumerate(fields):
            exact, pred = first.exact[i], first.predicted[i]
            fig.add_trace(
                go.Scatter(x=x, y=exact, name=f"{name}, exact", line=dict(dash="dash")),
                row=1,
                col=1,
            )
            fig.add_trace(go.Scatter(x=x, y=pred, name=f"{name}, predicted"), row=1, col=1)
            fig.add_trace(
                go.Scatter(x=x, y=_log_min_error(pred, exact), name=f"{name}, error"),
                row=2,
                col=1,
            )
        fig.update_xaxes(title_text=first.axes[0], row=2, col=1)
        fig.update_layout(title="Solution Comparison", width=1200, height=700)
        if save_path:
            _write_plotly(fig, save_path)
        return fig

    animated = "t" in first.fixed
    times = np.linspace(float(pde.time_domain[0]), float(pde.time_domain[1]), 10)
    slices = [first]
    if animated:
        slices += [field_slice(model, pde, num_points, float(t)) for t in times[1:]]
    A, B = _surface_grids(first.coordinates)

    def surfaces(piece):
        out = []
        for i in range(compared):
            exact, pred = piece.exact[i], piece.predicted[i]
            out += [
                go.Surface(x=A, y=B, z=exact, colorscale="viridis", showscale=False),
                go.Surface(x=A, y=B, z=pred, colorscale="viridis", showscale=False),
                go.Surface(
                    x=A,
                    y=B,
                    z=_log_min_error(pred, exact),
                    colorscale="viridis",
                    showscale=i == 0,
                    colorbar=dict(title="Log Error", x=0.98, y=0.5),
                ),
            ]
        return out

    kinds = ("Exact", "PINN Predicted", "Log Min Error")
    titles = [kind if compared == 1 else f"{name}: {kind}" for name in fields for kind in kinds]
    fig = make_subplots(
        rows=compared, cols=3, subplot_titles=titles, specs=[[{"type": "surface"}] * 3] * compared
    )
    for index, trace in enumerate(surfaces(first)):
        fig.add_trace(trace, row=index // 3 + 1, col=index % 3 + 1)
    value = "u" if compared > 1 else fields[0]
    fig.update_scenes(xaxis_title=first.axes[0], yaxis_title=first.axes[1], zaxis_title=value)
    where = f" ({first.caption})" if first.fixed and not animated else ""
    fig.update_layout(title=f"Solution Comparison{where}", width=1800, height=600 * compared)
    if animated:
        fig.frames = [
            go.Frame(data=surfaces(piece), traces=list(range(3 * compared)), name=f"t={t:.2f}")
            for piece, t in zip(slices, times, strict=False)
        ]
        fig.update_layout(
            title="Solution Comparison (over time)",
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": False,
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {"frame": {"duration": 500, "redraw": True}, "fromcurrent": True},
                            ],
                        }
                    ],
                }
            ],
            sliders=[
                {
                    "currentvalue": {"prefix": "t="},
                    "steps": [
                        {
                            "args": [
                                [f.name],
                                {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                            ],
                            "label": f.name,
                            "method": "animate",
                        }
                        for f in fig.frames
                    ],
                }
            ],
        )
    if save_path:
        _write_plotly(fig, save_path)
    return fig


def _plot_density_heatmap(ax, points, cmap, title, x_range, y_range, xlabel, ylabel, bins=50):
    """2-D histogram of the first two point coordinates."""
    counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=bins, range=[x_range, y_range])
    im = ax.imshow(
        counts.T,
        origin="lower",
        aspect="auto",
        extent=[x_range[0], x_range[1], y_range[0], y_range[1]],
        cmap=cmap,
    )
    plt.colorbar(im, ax=ax).set_label("Number of Points", fontsize=12)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)


def _snapshot_indices(n: int) -> Sequence[int]:
    """Up to five evenly spaced indices into ``n`` snapshots, always ending at the last."""
    if n < 5:
        return list(range(n))
    step = n // 5
    indices = [i * step for i in range(5)]
    indices[-1] = n - 1
    return indices


def plot_collocation_evolution(trainer, save_path=None):  # pragma: no cover
    """2×2 grid: point snapshots over training, and initial/mid/final densities.

    1-D PDEs are drawn in the ``(x, t)`` plane, 2-D PDEs in the ``(x, y)`` plane.
    """
    history = getattr(trainer, "points_history", None)
    if not history:
        _LOGGER.warning("No collocation points history available")
        return
    pde = trainer.pde
    if pde.dimension == 1:
        x_range, y_range, ylabel = pde.domain[0], pde.time_domain, "t"
        progression_title = "Progression of Points"
    else:
        x_range, y_range, ylabel = pde.domain[0], pde.domain[1], "y"
        progression_title = "Progression of Points (x-y projection)"

    fig, axs = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("Evolution of Collocation Points", fontsize=20)

    ax = axs[0, 0]
    for idx in _snapshot_indices(len(history)):
        points = history[idx]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=3,
            alpha=0.5,
            label=f"Snapshot {idx}",
            marker=".",
            edgecolors="none",
        )
    ax.set_title(progression_title, fontsize=16)
    ax.legend(fontsize=10)
    ax.set_xlabel("x", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.grid(alpha=0.3)

    mid = len(history) // 2
    for ax, points, cmap, title in [
        (axs[0, 1], history[0], plt.cm.Blues, "Initial Distribution"),
        (axs[1, 0], history[mid], plt.cm.Greens, f"Intermediate Distribution (Snapshot {mid})"),
        (axs[1, 1], history[-1], plt.cm.Reds, "Final Distribution"),
    ]:
        _plot_density_heatmap(ax, points, cmap, title, x_range, y_range, "x", ylabel)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        _LOGGER.info(f"Collocation evolution saved to {save_path}")
    plt.close(fig)


def save_training_plots(trainer, save_dir):  # pragma: no cover
    """Write every post-training figure into ``save_dir``.

    Each figure is attempted independently, so one failing plot never loses
    the others or crashes the run.
    """
    os.makedirs(save_dir, exist_ok=True)
    jobs = [
        ("final_training_history.png", plot_training_history, {}),
        ("final_solution_comparison.png", plot_solution_comparison, {"num_points": 100}),
        ("collocation_evolution.png", plot_collocation_evolution, {}),
    ]
    for filename, plot, kwargs in jobs:
        try:
            plot(trainer, save_path=os.path.join(save_dir, filename), **kwargs)
        except Exception as e:
            _LOGGER.warning(f"Could not write {filename}: {e}")
