"""A solution marched in windows of time (pinnrl.training.march, CustomPDE.window)."""

import math
from types import SimpleNamespace

import pytest
import torch

from pinnrl import CustomPDE
from pinnrl.pdes import PointSensor
from pinnrl.pdes.catalog import from_catalog
from pinnrl.training import Marched, march
from pinnrl.training.march import Spline, at_time

SMALL = dict(model={"hidden_dims": [12, 12]}, points=128, nodes=201)


def _draw(*shape, dtype=torch.float64):
    return torch.rand(*shape, dtype=dtype, generator=torch.Generator().manual_seed(0))


def _waves(x):
    return torch.cat([torch.sin(x), torch.cos(x)], dim=1)


@pytest.fixture(scope="module")
def heat():
    """The heat equation in two windows: the problem, the solution and the lines said."""
    pde = from_catalog("heat")
    said = []
    solution = pde.march(2, 12, say=said.append, **SMALL)
    return pde, solution, said


# ------------------------------------------------------------------------- the march
def test_the_march_is_accurate_where_the_solution_is_known(heat):
    pde, solution, said = heat
    assert isinstance(solution, Marched) and solution.edges == [0.0, 0.5, 1.0]
    assert pde.validate(solution)["l2_error"] < 2e-3
    for k, row in enumerate(solution.history):
        assert row["window"] == k and row["t"] == (0.5 * k, 0.5 * (k + 1)) and row["steps"] == 12
        assert 0.0 < row["loss"] < 1e-4 and row["error"] < 2e-3 and row["seconds"] > 0.0
    assert [line.split("  ")[0] for line in said] == ["window 1/2", "window 2/2"]
    assert all("  loss " in line and "  error " in line for line in said)


def test_each_window_is_the_problem_on_its_own_times(heat):
    pde, solution, _ = heat
    first, second = solution.problems
    assert first.time_domain == (0.0, 0.5) and second.time_domain == (0.5, 1.0)
    assert first._ic_fn is None and isinstance(second._ic_fn, Spline)
    assert pde.time_domain == (0.0, 1.0)  # the problem marched is left as it was
    assert all(p.dtype == torch.float64 for p in solution.parameters())
    assert [model.built_in["initial"] for model in solution.models] == [True, True]


def test_a_window_starts_where_the_one_before_ends(heat):
    _, solution, _ = heat
    before, after = (at_time(model, 0.5) for model in solution.models)
    nodes = torch.linspace(0.0, 1.0, 201, dtype=torch.float64)[:, None]
    between = _draw(300, 1)
    with torch.no_grad():
        at_nodes = float((after(nodes) - before(nodes)).abs().max())
        off_nodes = float((after(between) - before(between)).abs().max())
        edge = torch.cat([between, torch.full_like(between, 0.5)], dim=1)
        assert torch.equal(solution(edge), after(between))  # the edge is the later window's
    assert at_nodes < 1e-12  # the spline passes through the nodes
    assert off_nodes < 1e-8  # and between them it is good to h^4


def test_float32_points_give_the_float64_answer(heat):
    _, solution, _ = heat
    points = _draw(64, 2, dtype=torch.float32)
    points[:4, 1] = 0.5
    with torch.no_grad():
        single, double = solution(points), solution(points.double())
        late = points[:, 1] >= 0.5
        assert torch.allclose(single[late], solution.models[1](points[late]), atol=1e-14, rtol=0)
        assert torch.allclose(single[~late], solution.models[0](points[~late]), atol=1e-14, rtol=0)
    assert single.dtype == torch.float64 and single.shape == (64, 1)
    assert torch.allclose(single, double, atol=1e-14, rtol=0)


def test_the_marched_solution_is_differentiated_like_a_network(heat):
    pde, solution, _ = heat
    points = _draw(200, 2)
    residual = pde.compute_residual(solution, points[:, :1], points[:, 1:])
    assert residual.shape == (200, 1) and float(residual.detach().abs().max()) < 2e-2


class _Constant(torch.nn.Module):
    """A stand-in for a window's network: its own number at every point."""

    def __init__(self, value):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(float(value), dtype=torch.float64))

    def forward(self, points):
        return self.value * torch.ones(len(points), 1, dtype=torch.float64)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_each_point_goes_to_its_window(dtype):
    problems = [SimpleNamespace(fields=("u",))] * 3
    marched = Marched([0.0, 1.0, 2.0, 3.0], [_Constant(k) for k in range(3)], problems, [])
    times = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]  # before, on every edge, after
    points = torch.tensor([[0.3, t] for t in times], dtype=dtype)
    assert marched(points)[:, 0].tolist() == [0, 0, 0, 1, 1, 2, 2, 2, 2]
    assert marched(points[:3])[:, 0].tolist() == [0, 0, 0]  # two windows without a point
    assert marched(points[:0]).shape == (0, 1)


def test_an_ode_system_over_given_edges():
    ode = CustomPDE(
        ["u_t - v", "v_t + u"],
        fields=["u", "v"],
        domain={"t": (0.0, 6.0)},
        initial_condition={"u": "0", "v": "1"},
        exact_solution={"u": "sin(t)", "v": "cos(t)"},
    )
    solution = march(ode, [0.0, 2.0, 4.0], 15, **SMALL)  # it may stop before the end
    assert solution.edges == [0.0, 2.0, 4.0] and len(solution.models) == 2
    assert max(row["error"] for row in solution.history) < 2e-3
    t = torch.linspace(0.0, 4.0, 81, dtype=torch.float64)[:, None]
    with torch.no_grad():
        u = solution(torch.cat([torch.full_like(t, 0.5), t], dim=1))
    assert float((u - torch.cat([torch.sin(t), torch.cos(t)], dim=1)).abs().max()) < 5e-3


def test_two_space_dimensions_hand_over_the_network_itself():
    pde = from_catalog("heat_2d")
    solution = march(pde, 2, 12, model={"hidden_dims": [16, 16]}, points=96)
    assert not isinstance(solution.problems[1]._ic_fn, Spline)
    assert pde.validate(solution)["l2_error"] < 0.1
    x = _draw(50, 2)
    before, after = (at_time(model, 0.5) for model in solution.models)
    with torch.no_grad():
        assert float((after(x) - before(x)).abs().max()) < 1e-12


def test_grading_does_not_move_the_run():
    graded = march(from_catalog("heat"), 2, 2, **SMALL)
    plain = march(from_catalog("heat", exact_solution=None), 2, 2, **SMALL)
    assert [row["error"] for row in plain.history] == [None, None]
    assert all(row["error"] is not None for row in graded.history)
    for a, b in zip(graded.parameters(), plain.parameters(), strict=True):
        assert torch.equal(a, b)
    other = march(from_catalog("heat"), 1, 2, seed=1, **SMALL)
    assert not torch.equal(next(other.parameters()), next(graded.parameters()))


# ---------------------------------------------------------------- what is not covered
def _heat(**more):
    spec = dict(
        equations="u_t - 0.1*u_xx",
        domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )
    return CustomPDE.from_dict({**spec, **more})


_RECORDS = {"x": [[0.5]], "t": [[0.5]], "u": [[0.6]]}
_UNKNOWN = {"k": {"inputs": ["x"], "positive": True, "initial": 0.1}}


@pytest.mark.parametrize(
    "build, error, reason",
    [
        (object, TypeError, "takes a CustomPDE, not object"),
        (lambda: from_catalog("poisson"), ValueError, "needs an initial condition"),
        (lambda: _heat(initial_condition=None), ValueError, "needs an initial condition"),
        (lambda: from_catalog("wave"), ValueError, "second order in time"),
        (lambda: _heat(trainable_parameters=["a"], parameters={"a": 1.0}), ValueError, "forward"),
        (
            lambda: _heat(equations="u_t - k*u_xx", unknown_functions=_UNKNOWN),
            ValueError,
            "forward",
        ),  # fmt: skip
        (lambda: _heat(sensors=[PointSensor(0.3, [0.2, 0.4])]), ValueError, "Records"),
        (lambda: _heat(observation_data=_RECORDS), ValueError, "Records"),
        (
            lambda: _heat(equations="u_t - a*u_xx", parametric={"a": (0.1, 0.5)}),
            ValueError,
            "parametric axes",
        ),  # fmt: skip
        (lambda: _heat(equations="u_t + u_xxxx"), ValueError, "derivative of order 4 in x"),
    ],
)
def test_a_problem_that_is_not_covered_says_why(build, error, reason):
    with pytest.raises(error, match=reason):
        march(build(), 2, 5)


@pytest.mark.parametrize(
    "windows, steps, reason",
    [
        (0, 5, "at least one window"),
        ([0.0], 5, "two or more increasing times"),
        ([0.0, 0.5, 0.5], 5, "two or more increasing times"),
        ([0.1, 1.0], 5, "must start at 0, where the initial condition is given"),
        ([0.0, 0.5, 1.5], 5, "inside the time domain, by 1; got 0 to 1.5"),
        (2, 0, "at least one step"),
    ],
)
def test_windows_and_steps_are_checked(windows, steps, reason):
    with pytest.raises(ValueError, match=reason):
        march(from_catalog("heat"), windows, steps)


# -------------------------------------------------------------------------- the spline
def test_the_spline_is_exact_at_its_nodes_in_float64():
    # PyTorch's default type is float32 here: the nodes must not be placed in it.
    spline = Spline(_waves, 0.0, 150.0, nodes=4001)
    nodes = torch.linspace(0.0, 150.0, 4001, dtype=torch.float64)[:, None]
    assert float((spline(nodes) - _waves(nodes)).abs().max()) < 1e-12
    x = 150.0 * _draw(500, 1)
    assert float((spline(x) - _waves(x)).abs().max()) < 1e-6


def test_the_spline_in_float32_points():
    spline = Spline(_waves, 0.0, 1.0, nodes=201)
    x = _draw(200, 1, dtype=torch.float32)
    assert spline(x).dtype == torch.float32
    assert float((spline(x).double() - spline(x.double())).abs().max()) < 1e-5


def test_the_spline_is_differentiated_and_continued_past_its_ends():
    spline = Spline(_waves, 0.0, 1.0, nodes=201)
    x = torch.linspace(-0.01, 1.01, 103, dtype=torch.float64)[:, None].requires_grad_(True)
    value = spline(x)
    (slope,) = torch.autograd.grad(value[:, 0].sum(), x, create_graph=True)
    (bend,) = torch.autograd.grad(slope.sum(), x)
    x = x.detach()
    assert float((value.detach() - _waves(x)).abs().max()) < 1e-8
    assert float((slope.detach() - torch.cos(x)).abs().max()) < 1e-5
    assert float((bend + torch.sin(x)).abs().max()) < 1e-3


# ------------------------------------------------------------------- CustomPDE.window
def test_a_window_of_a_problem():
    pde = from_catalog("heat")
    window = pde.window(0.25, 0.5)
    x, t = _draw(6, 1), torch.full((6, 1), 0.4, dtype=torch.float64)
    assert window.time_domain == (0.25, 0.5) and pde.time_domain == (0.0, 1.0)
    assert window.to_dict()["domain"] == {"x": [0.0, 1.0], "t": [0.25, 0.5]}
    assert torch.equal(window.initial_condition(x, t), pde.initial_condition(x, t))
    assert torch.equal(window.exact_solution(x, t), pde.exact_solution(x, t))  # the same times
    assert torch.equal(pde.window(0.0, 1.0, lambda x: 2.0 * x).initial_condition(x, t), 2.0 * x)
    assert torch.equal(pde.window(0.0, 1.0, "x^2").initial_condition(x, t), x**2)
    with pytest.raises(ValueError, match="t0 < t1"):
        pde.window(0.5, 0.5)
    with pytest.raises(ValueError, match="steady problem has no time interval"):
        from_catalog("poisson").window(0.0, 1.0)


def test_a_window_keeps_what_the_description_leaves_out():
    def residual(f, p):
        return f.u_t - p["alpha"] * f.u_xx

    def start(x):
        return torch.sin(math.pi * x)

    def exact(x, t):
        return torch.exp(-0.1 * math.pi**2 * t) * torch.sin(math.pi * x)

    pde = CustomPDE(
        residual,
        domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        parameters={"alpha": 0.1},
        initial_condition=start,
        exact_solution=exact,
        boundary_conditions={"dirichlet": {"type": "exact"}},
        trainable_parameters=["alpha"],
        parameter_initial_guesses={"alpha": 0.3},
        observation_data=_RECORDS,
    )
    window = pde.window(0.5, 1.0)
    assert window._residual_fn is residual and window._ic_fn is start and window._exact_fn is exact
    assert window.has_exact_solution and window.boundary_conditions == pde.boundary_conditions
    assert window.config.trainable_parameters == ["alpha"]
    assert float(window.get_parameter("alpha").detach()) == pytest.approx(0.3)
    assert torch.equal(window.observation_data["u"], pde.observation_data["u"])
