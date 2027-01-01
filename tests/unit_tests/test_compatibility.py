"""Roadmap T4: run folders written by earlier releases still load, and give what they gave.

Each folder under ``tests/fixtures/runs/<tag>/`` was trained by that release's own
``pinnrl-train`` from a clean wheel (``scripts/make_release_fixture.sh <tag>``): a forward
and an inverse heat run, the Fisher-KPP specification of the docs (from v0.5.0) and the
evaporator's network form with an unknown fouling (from v0.6.0). Its ``expected.json``
holds what that release's ``load_run`` computed from the folder: the network at sixteen
fixed points and, for the twin, the identified function there. Today's ``load_run`` has
to give the same numbers, and the dashboard has to show the run.
"""

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

import pinnrl.dashboard as dashboard
from pinnrl.training.train import load_run

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "runs"
RUNS = sorted(path for path in FIXTURES.glob("*/*") if (path / "expected.json").exists())

#: From this release on, a run folder holds what load_run needs (config.yaml, final_model.pt).
FIRST = (0, 4, 0)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.lstrip("v").split("."))


def _ids(path: Path) -> str:
    return f"{path.parent.name}-{path.name}"


def test_every_release_has_a_fixture():
    """Every release in the changelog older than the version being built, from v0.4.0.

    The fixture of a release is made from its tag, after it is published, so the version
    in ``pyproject.toml`` may still lack one.
    """
    # by pattern: tomllib is in the standard library from Python 3.11, the package supports 3.10
    project = (ROOT / "pyproject.toml").read_text()
    current = _version(re.search(r'^version = "([^"]+)"', project, re.M).group(1))
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", (ROOT / "CHANGELOG.md").read_text(), re.M)
    wanted = {f"v{v}" for v in released if FIRST <= _version(v) < current}
    have = {path.name for path in FIXTURES.iterdir() if path.is_dir()}
    assert wanted and sorted(wanted - have) == []
    for tag in have:
        kinds = {run.name for run in (FIXTURES / tag).iterdir()}
        assert {"forward", "inverse"} <= kinds


@pytest.fixture(params=RUNS, ids=_ids)
def run(request, tmp_path):
    """A copy of the fixture: reading a run must not need to write into it, nor may it."""
    copy = tmp_path / request.param.parent.name / request.param.name
    shutil.copytree(request.param, copy)
    return copy


def test_the_folder_was_written_by_its_release(run):
    expected = json.loads((run / "expected.json").read_text())
    assert f"v{expected['version']}" == expected["tag"] == run.parent.name


def test_an_old_run_reloads_into_the_same_network(run):
    expected = json.loads((run / "expected.json").read_text())
    pde, model, config = load_run(run)
    points = torch.tensor(expected["points"])
    with torch.no_grad():
        values = model(points.to(next(model.parameters()).dtype)).double()
    np.testing.assert_allclose(values.numpy(), np.array(expected["values"]), rtol=1e-4, atol=1e-6)
    for name, wanted in expected.get("unknown", {}).items():
        with torch.no_grad():
            found = pde.evaluate_unknown(name, points[:, :-1], points[:, -1:]).double()
        np.testing.assert_allclose(found.numpy(), np.array(wanted), rtol=1e-4, atol=1e-9)
    if pde.has_exact_solution:
        assert all(np.isfinite(value) for value in pde.validate(model).values())


def test_the_dashboard_shows_an_old_run(run, monkeypatch):
    monkeypatch.setattr(dashboard, "RESULTS_DIR", str(run.parent))
    path = str(run)
    history = json.loads((run / "history.json").read_text())
    assert [entry["value"] for entry in dashboard.get_experiments()] == [path]
    assert dashboard.update_epoch_progress(path, 0)[0].endswith("(Completed)")
    losses, _ = dashboard.update_graphs(path, 0, "total")
    np.testing.assert_allclose(losses.data[0].y, history["train_loss"])

    predicted, residual, caption = dashboard.update_live_snapshot(path, 0)
    assert caption.startswith("Snapshot @ epoch")
    for figure in (predicted, residual):
        assert figure.data and all(
            np.isfinite(np.asarray(trace.z if trace.z is not None else trace.y, dtype=float)).all()
            for trace in figure.data
        )

    exact, solution = dashboard.update_solution_visualizations(path, 0.5)
    assert solution.data and type(solution.data[0]).__name__ == "Surface", (
        solution.layout.scene.annotations
    )

    identified = [name[len("param_") :] for name in history if name.startswith("param_")]
    trajectories = dashboard.update_param_trajectories(path, 0)
    assert [trace.name for trace in trajectories.data] == identified
    assert (run.name == "inverse") == bool(identified)


@pytest.mark.parametrize("normalize", [False, True])
def test_weights_without_output_scaling_load_only_into_an_unscaled_network(normalize):
    """Before v0.6.0 a network had no ``_out_scale`` and ``_out_offset``: the identity."""
    from pinnrl.pdes.catalog import from_catalog

    pde = from_catalog("heat")
    model = pde.build_trainer("feedforward", normalize=normalize, model={"hidden_dims": [8]}).model
    old = {k: v for k, v in model.state_dict().items() if k not in ("_out_scale", "_out_offset")}
    if normalize:  # a scaling the weights do not carry cannot be guessed
        with pytest.raises(RuntimeError, match="_out_scale"):
            model.load_state_dict(old)
    else:
        model.load_state_dict(old)
        assert torch.equal(model._out_scale, torch.ones_like(model._out_scale))
        assert torch.equal(model._out_offset, torch.zeros_like(model._out_offset))
