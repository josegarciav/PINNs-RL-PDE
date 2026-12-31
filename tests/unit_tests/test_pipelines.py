"""Roadmap T3: each documented workflow, from its first command to the last thing read.

A workflow is run as the docs give it, with a smaller budget: the ``pinnrl-train``
command (or the Python calls) that trains, the run folder it writes, the reload, and
the dashboard's view of the run. The dashboard's callbacks answer an error with an
empty figure and a message, so every figure is checked for its data and not only for
being returned.

The commands run in this process (``train.main`` with the command's arguments) and
once per module; the specifications they read are the docs' own text or the
catalogue's.
"""

import contextlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import pinnrl.dashboard as dashboard
from pinnrl import CustomPDE
from pinnrl.pdes.catalog import from_catalog
from pinnrl.plots import field_slice, plot_solution_comparison, solution_grid
from pinnrl.process import FallingFilmEvaporator, Historian, write_demo_export
from pinnrl.training import train
from pinnrl.training.train import load_run

DOCS = Path(__file__).resolve().parents[2] / "docs"

#: The budget of every command: a few points, on the CPU.
SMALL = (
    "--collocation-points", "64", "--boundary-points", "16", "--initial-points", "16",
    "--batch-size", "64", "--device", "cpu",
)  # fmt: skip

#: Catalogue problems written as the YAML files ``--pde-file`` reads.
FROM_CATALOG = ("logistic", "reaction_diffusion_pair", "poisson", "poisson_4d")


@dataclass(frozen=True)
class Flow:
    """A command of the docs and what its run must show.

    ``axes`` are the axes its figures are drawn over and ``held`` the ones they hold at one
    value; ``identified`` are the coefficients an inverse run finds and ``unknown`` the
    functions it finds.
    """

    arguments: tuple[str, ...]
    epochs: int
    axes: tuple[str, ...] = ("x", "t")
    fields: tuple[str, ...] = ("u",)
    exact: bool = True
    held: tuple[str, ...] = ()
    identified: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()


FLOWS = {
    # README and Getting started: the first command.
    "forward": Flow(("--pde", "burgers", "--optimizer", "lm"), 2),
    # README and Inverse problems: a coefficient from synthetic measurements.
    "inverse": Flow(
        (
            "--pde",
            "heat",
            "--arch",
            "fourier",
            "--mode",
            "inverse",
            "--identify",
            "alpha",
            "--initial-guess",
            "alpha=0.5",
        ),
        3,
        identified=("alpha",),
    ),  # fmt: skip
    # Custom equations, "From the command line": the page's own YAML.
    "equation from a file": Flow(
        ("--pde-file", "fisher_kpp.yaml", "--arch", "fourier"), 2, exact=False
    ),  # fmt: skip
    # Dashboard: "2-D PDEs are shown as a time slice".
    "two space axes": Flow(
        ("--pde", "heat_2d", "--arch", "feedforward"), 2, ("x", "y"), held=("t",)
    ),  # fmt: skip
    # Custom equations, "Examples of every kind".
    "ode": Flow(("--pde-file", "logistic.yaml", "--arch", "feedforward"), 2, ("t",), ("N",)),
    "system": Flow(
        ("--pde-file", "reaction_diffusion_pair.yaml", "--arch", "feedforward"),
        2,
        fields=("u", "v"),
    ),
    "steady": Flow(("--pde-file", "poisson.yaml", "--arch", "feedforward"), 2, ("x", "y")),
    "four space axes": Flow(
        ("--pde-file", "poisson_4d.yaml", "--arch", "feedforward"),
        2,
        ("x1", "x2"),
        held=("x3", "x4"),
    ),
    # Process twins: plant data, a tag map, the evaporator with its fouling unknown.
    "process twin": Flow(
        ("--pde-file", "twin.yaml", "--arch", "feedforward", "--normalize"),
        2,
        ("z", "t"),
        ("W", "X"),
        exact=False,
        unknown=("R_f",),
    ),
}


def _documented_yaml(page: str, first_line: str) -> str:
    """The YAML block of a docs page that starts with ``first_line``."""
    text = (DOCS / page).read_text()
    return first_line + text.split("```yaml\n" + first_line, 1)[1].split("```", 1)[0]


def _documented_run_files() -> list[str]:
    """The files of the table "Each run writes a folder" in Getting started."""
    text = (DOCS / "getting_started.md").read_text()
    table = text.split("Each run writes a folder", 1)[1].split("\n\n", 2)[1]
    files = []
    for row in table.splitlines()[2:]:
        folder = ""
        for name in row.split("|")[1].split("`")[1::2]:
            if "/" in name:
                folder = name.rsplit("/", 1)[0] + "/"
                name = name.rsplit("/", 1)[1]
            files.append(folder + name)
    return files


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """The folder the commands run in, with the specifications they read."""
    folder = tmp_path_factory.mktemp("pipelines")
    (folder / "fisher_kpp.yaml").write_text(
        _documented_yaml("custom_equations.md", "# fisher_kpp.yaml")
    )
    for key in FROM_CATALOG:
        (folder / f"{key}.yaml").write_text(yaml.safe_dump(from_catalog(key).to_dict()))
    # Process twins, "Plant data": an export, its tag map, the twin they give.
    export, tags = write_demo_export(folder / "plant")
    data = Historian.from_file(export).apply(tags)
    twin = FallingFilmEvaporator(T_s=data.inputs["T_s"].numpy, R_f=0.0).custom_pde(
        t_max=data.t_max,
        sensors=data.sensors,
        unknown_fouling={"bounds": [0.0, 5e-4], "positive": False},
    )
    (folder / "twin.yaml").write_text(yaml.safe_dump(twin.to_dict()))
    return folder


def _command(folder: Path, *arguments: str) -> tuple[Path, str]:
    """``pinnrl-train`` with these arguments in ``folder``: the new run's folder, what it printed."""
    runs = folder / "runs"
    before = set(runs.iterdir()) if runs.exists() else set()
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.chdir(folder)
        patch.setattr(sys, "argv", ["pinnrl-train", *arguments, *SMALL])
        train.main()
    (run,) = set(runs.iterdir()) - before
    return run, printed.getvalue()


@pytest.fixture(scope="module")
def run_of(workspace):
    """The run of a flow, trained at its first use."""
    made: dict[str, tuple[Path, str]] = {}

    def get(name: str) -> tuple[Path, str]:
        if name not in made:
            flow = FLOWS[name]
            made[name] = _command(workspace, *flow.arguments, "--epochs", str(flow.epochs))
        return made[name]

    return get


@pytest.fixture
def board(workspace, monkeypatch):
    """The dashboard, started in the folder of the commands."""
    monkeypatch.setattr(dashboard, "RESULTS_DIR", str(workspace / "runs"))
    return dashboard


def _values(trace) -> np.ndarray:
    return np.asarray(trace.z if type(trace).__name__ == "Surface" else trace.y, dtype=float)


def _assert_panels(figure, flow: Flow, n: int, count: int | None = None) -> None:
    """A panel per field over the flow's axes, with numbers in it."""
    kind = "Surface" if len(flow.axes) == 2 else "Scatter"
    assert [type(trace).__name__ for trace in figure.data] == [kind] * (count or len(flow.fields))
    for trace in figure.data:
        values = _values(trace)
        assert values.shape == (n,) * len(flow.axes) and np.isfinite(values).all()
    if kind == "Surface":
        scene = figure.layout.scene
        assert (scene.xaxis.title.text, scene.yaxis.title.text) == flow.axes
    else:
        assert figure.layout.xaxis.title.text == flow.axes[0]


# ── the command line: train, the run folder, the reload ──────────────────────


@pytest.mark.parametrize("name", FLOWS)
def test_a_run_writes_the_files_the_docs_list(run_of, name):
    run, printed = run_of(name)
    expected = set(_documented_run_files())
    assert {"config.yaml", "final_model.pt", "live_snapshot.npz"} <= expected  # the table was read
    if not FLOWS[name].exact:  # nothing to compare the solution with
        expected.discard("visualizations/final_solution_comparison.html")
    assert sorted(file for file in expected if not (run / file).exists()) == []
    assert not (run / ".running").exists()
    assert (run / "history.json").read_text() == (run / "metrics.json").read_text()
    assert "Training completed successfully." in printed


@pytest.mark.parametrize("name", FLOWS)
def test_the_record_of_a_run_is_complete(run_of, name):
    run, printed = run_of(name)
    flow = FLOWS[name]
    metadata = json.loads((run / "metadata.json").read_text())
    history = json.loads((run / "history.json").read_text())
    assert metadata["status"] == "completed" and metadata["current_epoch"] == flow.epochs
    assert np.isfinite(metadata["final_loss"]) and np.isfinite(metadata["best_val_loss"])
    assert len(history["train_loss"]) == len(history["learning_rate"]) == flow.epochs
    assert ("exact solution:" in printed) == flow.exact
    assert sorted(metadata["identified_parameters"]) == sorted(flow.identified)
    for parameter in flow.identified:
        found = history[f"param_{parameter}"]
        assert len(found) == flow.epochs
        assert metadata["identified_parameters"][parameter] == pytest.approx(found[-1])
        assert parameter in metadata["true_parameters"]
        assert f"Identified: {parameter} = {found[-1]:.6g}" in printed


@pytest.mark.parametrize("name", FLOWS)
def test_a_run_reloads_into_the_model_it_trained(run_of, name):
    """``load_run`` gives the trained network on the trained problem: it redraws the run's
    last snapshot, which the trainer drew from its own network."""
    run, _ = run_of(name)
    flow = FLOWS[name]
    pde, model, config = load_run(run)
    state = torch.load(run / "final_model.pt")
    assert all(torch.equal(state[key].to(value.dtype), value) for key, value in model.state_dict().items())  # fmt: skip
    assert pde.has_exact_solution == flow.exact

    with np.load(run / "live_snapshot.npz") as snapshot:
        drawn = snapshot["u_pred"]
        middle = 0.5 * (float(pde.time_domain[0]) + float(pde.time_domain[1]))
        piece = field_slice(model, pde, len(snapshot["axis_x"]), t=middle)
        assert piece.fields == tuple(str(field) for field in snapshot["fields"]) == flow.fields
        np.testing.assert_allclose(piece.coordinates[0], snapshot["axis_x"], atol=1e-6)
    assert piece.axes == flow.axes and tuple(piece.fixed) == flow.held
    np.testing.assert_allclose(piece.predicted, drawn, rtol=1e-4, atol=1e-5)

    if flow.exact:  # the analysis of a reloaded run, as "Reloading a run" gives it
        measured = pde.validate(model)
        assert set(measured) >= {"l2_error", "mse", "max_error", "mean_error"}
        assert all(np.isfinite(value) for value in measured.values())
    for name_ in flow.unknown:  # the identified function, from the run's unknown_functions.pt
        assert (run / "unknown_functions.pt").exists()
        t = torch.linspace(float(pde.time_domain[0]), float(pde.time_domain[1]), 7).reshape(-1, 1)
        found = pde.evaluate_unknown(name_, torch.zeros_like(t), t)
        assert found.shape[0] == 7 and torch.isfinite(found).all()


# ── the dashboard on those runs ──────────────────────────────────────────────


@pytest.mark.parametrize("name", FLOWS)
def test_the_dashboard_reads_the_run(run_of, board, name):
    run, _ = run_of(name)
    flow = FLOWS[name]
    path = str(run)
    history = json.loads((run / "history.json").read_text())

    listed = {entry["value"]: entry for entry in board.get_experiments()}
    assert listed[path]["label"] == board.describe_run(run.name) != run.name
    assert not listed[path]["is_running"]
    assert board.update_epoch_progress(path, 0)[0] == f"Epoch {flow.epochs}/{flow.epochs} (Completed)"  # fmt: skip

    # Monitor: the losses, the snapshot of every field and equation, the identified values.
    losses, details = board.update_graphs(path, 0, "total")
    assert losses.data[0].name == "Training Loss"
    np.testing.assert_allclose(losses.data[0].y, history["train_loss"])
    assert '"status": "completed"' in details
    parts = [trace.name for trace in board.update_graphs(path, 0, "breakdown")[0].data]
    assert "Residual Loss" in parts
    assert ("Data Loss" in parts) == bool(flow.identified or flow.unknown)

    predicted, residual, caption = board.update_live_snapshot(path, 0)
    _assert_panels(predicted, flow, 60)
    _assert_panels(residual, flow, 60)  # these problems have an equation per field
    assert all(np.abs(_values(trace)).max() > 0 for trace in residual.data)
    assert caption.startswith(f"Snapshot @ epoch {flow.epochs}")
    assert ("slice at" in caption) == bool(flow.held)
    assert all(f"{axis} = " in caption for axis in flow.held)

    found = board.update_param_trajectories(path, 0)
    assert [trace.name for trace in found.data] == list(flow.identified)
    assert all(len(trace.y) == flow.epochs for trace in found.data)
    assert len(found.layout.shapes) == len(flow.identified)  # the line of each true value

    # Collocation & Solution: where the points went, the solution against the exact one.
    assert type(board.update_collocation_plot(path).data[0]).__name__ == "Image"
    exact, solution = board.update_solution_visualizations(path, 0.5)
    _assert_panels(solution, flow, 31)
    if flow.exact:
        _assert_panels(exact, flow, 31)
    else:
        assert not exact.data and exact.layout.title.text == "No exact solution configured"

    report = board.download_report(1, path)
    assert run.name in report["filename"] and report["content"].count("Plotly.newPlot") >= 4


def test_the_comparison_tabs_name_every_run_by_its_equation(run_of, board):
    runs = [run_of(name)[0] for name in FLOWS]
    by_equation = [trace.name for trace in board.update_pde_comparison(0).data]
    by_network = [trace.name for trace in board.update_architecture_comparison(0).data]
    for run in runs:
        named = train.parse_run_name(run.name)
        assert any(label.startswith(f"{named['subject']} - {run.name}") for label in by_equation)
        assert f"{named['architecture']} - {run.name}" in by_network


def test_an_inverse_run_with_nothing_to_measure_says_what_to_give(workspace, board):
    """The docs' Fisher-KPP file has no sensors and no exact solution to draw records from."""
    arguments = ("--pde-file", "fisher_kpp.yaml", "--arch", "feedforward", "--epochs", "2")
    with pytest.raises(ValueError, match="needs measurements.*sensors.*--obs-path.*exact_solution"):
        _command(workspace, *arguments, "--mode", "inverse", "--identify", "r")
    failed = [
        run
        for run in (workspace / "runs").iterdir()
        if json.loads((run / "metadata.json").read_text()).get("status") == "failed"
    ]
    assert len(failed) == 1 and not (failed[0] / ".running").exists()
    text, bar = board.update_epoch_progress(str(failed[0]), 0)
    assert "Failed: Fisher-KPP: an inverse run needs measurements" in text
    assert bar["backgroundColor"] == "#d62728"


def test_a_snapshot_of_an_earlier_version_is_still_drawn(tmp_path):
    """Before v0.9 a snapshot held one field as a surface, its rows along the second axis."""
    xs, ts = np.linspace(0.0, 1.0, 5), np.linspace(0.0, 2.0, 7)
    np.savez(
        tmp_path / "live_snapshot.npz",
        axis_x=xs, axis_y=ts, u_pred=np.outer(ts, xs), residual=-np.outer(ts, xs), epoch=4,
        dimension=1, x_label="x", y_label="t", fixed_t=float("nan"),
    )  # fmt: skip
    predicted, residual, caption = dashboard.update_live_snapshot(str(tmp_path), 0)
    assert predicted.data[0].z.shape == (5, 7) and residual.data[0].z.shape == (5, 7)
    assert predicted.data[0].z[2, 3] == pytest.approx(xs[2] * ts[3])
    assert np.asarray(predicted.data[0].x)[2, 3] == xs[2]
    assert np.asarray(predicted.data[0].y)[2, 3] == ts[3]
    assert caption == "Snapshot @ epoch 4"


# ── the Python route: train(), the run folder, the reload ────────────────────


def _first_example(**options):
    """The problem of "A first result in Python"."""
    return CustomPDE(
        "u_t - alpha*u_xx",
        domain={"x": (0, 1), "t": (0, 1)},
        parameters={"alpha": 0.1},
        initial_condition="sin(2*pi*x)",
        boundary_conditions={"periodic": {}},
        **{"exact_solution": "exp(-4*alpha*pi^2*t)*sin(2*pi*x)", **options},
    )


@pytest.mark.parametrize("optimizer", ["adam", "lm"])
def test_a_run_through_python_reloads_and_shows_in_the_dashboard(tmp_path, monkeypatch, optimizer):
    pde = _first_example()
    trainer = pde.build_trainer(
        optimizer=optimizer, num_epochs=2, num_collocation_points=64, batch_size=64
    )
    run = tmp_path / "runs" / "heat by hand"
    trainer.train(experiment_dir=str(run))

    again, model, config = load_run(run)
    assert config["pde"]["name"] == pde.config.name and again.fields == pde.fields
    points = torch.rand(40, 2)
    wanted = trainer.model(points.to(next(trainer.model.parameters()).dtype))
    assert torch.allclose(model(points), wanted.to(torch.float32), atol=1e-5)

    monkeypatch.setattr(dashboard, "RESULTS_DIR", str(tmp_path / "runs"))
    assert [entry["label"] for entry in dashboard.get_experiments()] == ["heat by hand"]
    flow = Flow((), 2)
    exact, solution = dashboard.update_solution_visualizations(str(run), 0.5)
    _assert_panels(solution, flow, 31)
    _assert_panels(exact, flow, 31)
    _assert_panels(dashboard.update_live_snapshot(str(run), 0)[0], flow, 60)


def test_a_problem_given_as_a_function_writes_no_snapshot_to_reload_from(tmp_path):
    """A function has no text form: the run trains, and its folder says what is missing."""
    pde = _first_example(exact_solution=lambda x, t: torch.exp(-0.4 * torch.pi**2 * t) * torch.sin(2 * torch.pi * x))  # fmt: skip
    trainer = pde.build_trainer(num_epochs=1, num_collocation_points=64, batch_size=64)
    assert trainer.run_config is None
    trainer.train(experiment_dir=str(tmp_path / "run"))
    assert (tmp_path / "run" / "final_model.pt").exists()
    assert not (tmp_path / "run" / "config.yaml").exists()
    _, solution = dashboard.update_solution_visualizations(str(tmp_path / "run"), 0.5)
    assert solution.layout.scene.annotations[0].text == "Missing: config.yaml"


# ── the slice every figure is drawn from ─────────────────────────────────────


class _Exact(torch.nn.Module):
    """A 'network' that returns the exact solution."""

    def __init__(self, pde):
        super().__init__()
        self.pde = pde
        self.anchor = torch.nn.Parameter(torch.zeros(1))  # a device and a precision to read

    def forward(self, inputs):
        d = self.pde.dimension
        return self.pde.exact_solution(inputs[:, :d], inputs[:, d:]) + 0 * self.anchor


#: A catalogue problem of each kind: the axes drawn, the axes held, the fields.
KINDS = {
    "logistic": (("t",), (), 1),  # an ODE
    "steady_convection_diffusion": (("x",), (), 1),  # steady, one space axis
    "kdv_soliton": (("x", "t"), (), 1),
    "reaction_diffusion_pair": (("x", "t"), (), 2),  # a system
    "poisson": (("x", "y"), (), 1),  # steady, two space axes
    "heat_2d": (("x", "y"), ("t",), 1),
    "heat_3d": (("x", "y"), ("z", "t"), 1),
    "poisson_4d": (("x1", "x2"), ("x3", "x4"), 1),
}


@pytest.mark.parametrize("key", KINDS)
def test_a_slice_of_the_exact_solution_is_the_exact_solution(key):
    axes, held, fields = KINDS[key]
    pde = from_catalog(key)
    piece = field_slice(_Exact(pde), pde, 6, t=0.3, residual=True)
    assert piece.axes == axes and tuple(piece.fixed) == held
    assert piece.fields == pde.fields and len(piece.fields) == fields
    shape = (fields, *(6,) * len(axes))
    assert piece.predicted.shape == piece.exact.shape == piece.residual.shape == shape
    np.testing.assert_allclose(piece.predicted, piece.exact, atol=1e-6)
    assert np.abs(piece.residual).max() < 1e-3 * max(1.0, np.abs(piece.exact).max())
    if "t" in held:
        assert piece.fixed["t"] == pytest.approx(0.3)
    for name in held:
        assert f"{name} = " in piece.caption

    # A value of the slice is the solution at that point: rows along the first axis.
    index = (2, 4)[: len(axes)]
    point = {name: float(pde.domain[i][0] + pde.domain[i][1]) / 2 for i, name in enumerate(pde.spatial_coordinates)}  # fmt: skip
    point.update(piece.fixed)
    point.update({name: float(piece.coordinates[k][index[k]]) for k, name in enumerate(axes)})
    x = torch.tensor([[point[name] for name in pde.spatial_coordinates]], dtype=torch.float32)
    t = torch.tensor([[point.get("t", 0.0)]], dtype=torch.float32)
    wanted = pde.exact_solution(x, t).reshape(-1).numpy()
    np.testing.assert_allclose(piece.predicted[(slice(None), *index)], wanted, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("key, t, shape", [("kdv_soliton", None, (5, 5)), ("kdv_soliton", 0.3, (5, 1)), ("reaction_diffusion_pair", None, (5, 5)), ("heat_2d", 0.3, (5, 5)), ("poisson_4d", None, (5, 5))])  # fmt: skip
def test_the_older_grid_gives_the_first_field_of_the_exact_solution(key, t, shape):
    """``solution_grid``, kept beside ``field_slice``: an (x, t) grid in one space axis, else (x1, x2)."""
    pde = from_catalog(key)
    A, B, predicted, exact = solution_grid(_Exact(pde), pde, 5, t=t)
    assert A.shape == B.shape == predicted.shape == exact.shape == shape
    np.testing.assert_allclose(predicted, exact, atol=1e-6)
    piece = field_slice(_Exact(pde), pde, 5, t=t if t is not None else float(pde.time_domain[0]))
    if pde.dimension > 1 or t is None:  # the same slice (a 1-D time is a line here, (x, t) there)
        np.testing.assert_allclose(predicted.reshape(-1), piece.predicted[0].reshape(-1), atol=1e-6)


def test_a_shipped_ode_is_a_line_over_time():
    from tests.unit_tests.test_physics_consistency import ExactModel, build

    pde = build("pendulum")
    piece = field_slice(ExactModel(pde), pde, 9)
    assert piece.axes == ("t",) and piece.fields == ("u",) and piece.fixed == {}
    np.testing.assert_allclose(piece.predicted, piece.exact, atol=1e-6)


@pytest.mark.parametrize("key", ["logistic", "reaction_diffusion_pair", "heat_2d", "poisson_4d"])
def test_the_comparison_plot_of_a_run_has_a_row_per_field(key):
    """The figure a run writes as ``final_solution_comparison``: exact, predicted, error."""

    class Trained:
        pde = from_catalog(key)
        model = _Exact(pde)

    axes, held, fields = KINDS[key]
    figure = plot_solution_comparison(Trained, num_points=5)
    assert len(figure.data) == 3 * fields
    if len(axes) == 1:
        assert {type(trace).__name__ for trace in figure.data} == {"Scatter"}
        assert all(len(trace.y) == 5 for trace in figure.data)
    else:
        assert all(np.asarray(trace.z).shape == (5, 5) for trace in figure.data)
        assert len(figure.frames) == (10 if "t" in held else 0)  # over time when time is held
