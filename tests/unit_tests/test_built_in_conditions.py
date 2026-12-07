"""Initial and boundary data built into the network's output (PDEBase.build_in, roadmap R3)."""

import copy
import warnings

import pytest
import torch
import yaml

from pinnrl import CustomPDE
from pinnrl.config import DEFAULT_CONFIG_PATH, ModelConfig
from pinnrl.pdes.catalog import from_catalog
from pinnrl.training.least_squares import Linearization
from pinnrl.training.train import build_config_dict, load_run, run_training

DOMAIN = {"x": (0.0, 1.0), "t": (0.0, 1.0)}
ZERO = {"dirichlet": {"value": 0.0}}
SMALL = dict(num_boundary_points=5, num_initial_points=5, early_stopping={"enabled": False})

BOTH, LEFT = (True, True), (True, False)
# name -> (problem, the sides built in per field, whether the initial line is)
PROBLEMS = {
    "heat": (lambda: from_catalog("heat"), [BOTH], True),
    "burgers": (lambda: from_catalog("burgers"), [BOTH], True),
    "a system": (
        lambda: CustomPDE(
            ["u_t - 0.1*u_xx + u*v^2 - a*sin(x)", "v_t - 0.05*v_xx - u*v^2 + b*v"],
            fields=["u", "v"],
            domain=DOMAIN,
            parameters={"a": 0.3, "b": 0.7},
            initial_condition={"u": "sin(pi*x)", "v": "x*(1-x)"},
            boundary_conditions=ZERO,
        ),
        [BOTH, BOTH],
        True,
    ),
    "conditions per field": (
        lambda: CustomPDE(
            ["u_t - 0.1*u_xx", "v_t + v_x"],
            fields=["u", "v"],
            domain=DOMAIN,
            initial_condition={"u": "sin(pi*x)", "v": "sin(2*pi*x)"},
            boundary_conditions={"u": ZERO, "v": {"periodic": {}}},
        ),
        [BOTH, None],
        True,
    ),
    "an inlet": (
        lambda: CustomPDE(
            "u_t + u_x",
            domain=DOMAIN,
            initial_condition="0",
            boundary_conditions={"dirichlet": {"left": "sin(2*pi*t)"}},
        ),
        [LEFT],
        True,
    ),
    "two space dimensions": (
        lambda: CustomPDE(
            "u_t - 0.1*(u_xx + u_yy) + u^3",
            domain={"x": (0.0, 1.0), "y": (0.0, 2.0), "t": (0.0, 1.0)},
            initial_condition="sin(pi*x)*y",
            boundary_conditions=ZERO,
        ),
        [None],
        True,
    ),
    "an ordinary equation": (
        lambda: CustomPDE("u_t + 2*u - cos(t)", domain={"t": (0.0, 2.0)}, initial_condition="1"),
        [None],
        True,
    ),
    "periodic sides": (
        lambda: CustomPDE(
            "u_t + u_x - 0.05*u_xx",
            domain=DOMAIN,
            initial_condition="sin(2*pi*x)",
            boundary_conditions={"periodic": {}},
        ),
        [None],
        True,
    ),
    "second order in time": (
        lambda: CustomPDE(
            "u_tt - u_xx",
            domain=DOMAIN,
            initial_condition="sin(pi*x)",
            initial_velocity="x*(1-x)",
            boundary_conditions=ZERO,
        ),
        [BOTH],
        True,
    ),
    "a steady problem": (
        lambda: CustomPDE(
            "u_xx + sin(pi*x)",
            domain={"x": (0.0, 1.0)},
            boundary_conditions={"dirichlet": {"left": 1.0, "right": 2.0}},
        ),
        [BOTH],
        False,
    ),
    "an unknown function": (
        lambda: CustomPDE(
            "u_t - k*u_xx",
            domain=DOMAIN,
            unknown_functions={"k": {"inputs": ["x", "t"], "positive": True, "initial": 0.1}},
            initial_condition="sin(pi*x)",
            boundary_conditions=ZERO,
        ),
        [BOTH],
        True,
    ),
}


def _build(name, n=9, optimizer="adam", conditions="built_in", **more):
    torch.manual_seed(0)
    pde = PROBLEMS[name][0]()
    options = {"precision": "float64", **SMALL, **more}
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [6, 5], "layer_norm": False},
        optimizer=optimizer,
        conditions=conditions,
        num_collocation_points=n,
        batch_size=n,
        **options,
    )
    return pde, trainer


def _points(pde, n=40):
    """Random points of the domain, and the same points on the initial line and on the
    two faces of the first axis."""
    gen = torch.Generator().manual_seed(3)
    lo = torch.tensor([b[0] for b in pde.domain], dtype=torch.float64)
    hi = torch.tensor([b[1] for b in pde.domain], dtype=torch.float64)
    x = lo + (hi - lo) * torch.rand(n, pde.dimension, generator=gen, dtype=torch.float64)
    t0, t1 = pde.time_domain
    t = t0 + (t1 - t0) * torch.rand(n, 1, generator=gen, dtype=torch.float64)
    x_lo, x_hi = x.clone(), x.clone()
    if pde.dimension:
        x_lo[:, 0], x_hi[:, 0] = lo[0], hi[0]
    return x, t, torch.full_like(t, t0), x_lo, x_hi


@pytest.mark.parametrize("name", PROBLEMS)
def test_the_data_hold_exactly_and_their_terms_leave_the_loss(name):
    _, sides, initial = PROBLEMS[name]
    pde, trainer = _build(name)
    model = trainer.model
    assert model.built_in == {"initial": initial, "sides": sides}
    x, t, start, x_lo, x_hi = _points(pde)
    with torch.no_grad():
        if initial:
            got = model(torch.cat([x, start], dim=1))
            torch.testing.assert_close(got, pde.initial_condition(x, start), atol=1e-12, rtol=0)
        for j, side in enumerate(sides):
            if side is None:
                continue
            options = pde._side_conditions()[j]
            b_lo, b_hi = pde._dirichlet_values(options, x_lo, x_hi, t)
            for held, face, value in zip(side, (x_lo, x_hi), (b_lo, b_hi), strict=True):
                if held:
                    u = model(torch.cat([face, t], dim=1))[:, j : j + 1]
                    want = value[:, j : j + 1] if value.shape[1] > 1 else value
                    torch.testing.assert_close(u, want, atol=1e-12, rtol=0)
    xc, tc = (v.double() for v in pde.generate_collocation_points(9))
    losses = {k: float(v.detach()) for k, v in pde.compute_loss(model, xc, tc).items()}
    if initial:
        assert losses["initial"] == 0.0
    in_loss = any(
        kind != "dirichlet" or sides[j] is None
        for j, conds in enumerate(_conditions(pde))
        for kind in conds
    )
    assert (losses["boundary"] > 0.0) == in_loss
    assert losses["residual"] > 0.0


def _conditions(pde):
    per_field = pde._conditions_per_field() if hasattr(pde, "_conditions_per_field") else None
    if per_field is None:
        return [pde.boundary_conditions or {}]
    return [per_field.get(f) or {} for f in pde.fields]


def test_the_velocity_of_a_second_order_problem_holds_too():
    pde, trainer = _build("second order in time")
    x, _, start, _, _ = _points(pde)
    start = start.clone().requires_grad_(True)
    u = trainer.model(torch.cat([x, start], dim=1))
    (u_t,) = torch.autograd.grad(u.sum(), start)
    torch.testing.assert_close(u_t, x * (1 - x), atol=1e-12, rtol=0)


@pytest.mark.parametrize("name", ["heat", "a system", "an inlet", "second order in time"])
def test_the_rows_and_their_jacobian_follow_the_built_in_form(name):
    """Fewer rows (the data's are gone), and J is still the exact derivative."""
    pde, trainer = _build(name)
    x, t = pde.generate_collocation_points(9)
    lin = Linearization(pde, trainer.model)
    got, reference = lin.linearize(x, t), lin.by_autograd(x, t)
    assert got.jacobian.shape[0] == 9 * len(PROBLEMS[name][1])  # the equations' rows only
    torch.testing.assert_close(got.residual, reference.residual, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(got.jacobian, reference.jacobian, atol=1e-10, rtol=1e-8)
    assert got.loss == pytest.approx(float(pde.compute_loss(trainer.model, x, t)["total"]))


@pytest.mark.parametrize("optimizer, steps, factor", [("lm", 12, 1e-2), ("filter", 60, 1e-2)])
def test_the_least_squares_optimizers_train_it(optimizer, steps, factor):
    pde, trainer = _build("heat", n=24, optimizer=optimizer)
    out = trainer.train_steps(num_steps=steps)
    assert min(out["loss"][-5:]) < factor * out["loss"][0]
    x, t, start, _, _ = _points(pde)
    with torch.no_grad():  # still exact after training
        got = trainer.model(torch.cat([x, start], dim=1))
    torch.testing.assert_close(got, pde.initial_condition(x, start), atol=1e-12, rtol=0)


def test_it_is_more_accurate_than_the_loss_terms_on_heat():
    errors = {}
    for conditions in ("loss", "built_in"):
        pde, trainer = _build("heat", n=64, optimizer="lm", conditions=conditions)
        trainer.train_steps(num_steps=15)
        x, t, _, _, _ = _points(pde, 200)
        with torch.no_grad():
            u = trainer.model(torch.cat([x, t], dim=1))
        exact = pde.exact_solution(x, t)
        errors[conditions] = float((u - exact).norm() / exact.norm())
    assert errors["built_in"] < 0.5 * errors["loss"]


def test_the_compiled_kernel_stands_aside():
    """With the kernel on by default, values and residuals still come from u = g + d N."""
    torch.manual_seed(0)
    pde = from_catalog("heat")
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [6, 5], "layer_norm": False},
        conditions="built_in",
        num_collocation_points=16,
        batch_size=16,
        **SMALL,
    )
    model = trainer.model
    assert model.native_values and not pde.native_active(model)
    z = torch.rand(7, 2)
    assert model.jets(z) is None
    plain = model(z)  # no gradient asked: the path the kernel would take
    torch.testing.assert_close(plain, model(z.clone().requires_grad_(True)).detach())
    start = torch.cat([z[:, :1], torch.zeros(7, 1)], dim=1)
    torch.testing.assert_close(
        model(start), pde.initial_condition(z[:, :1], torch.zeros(7, 1)), atol=1e-6, rtol=0
    )
    out = trainer.train_steps(num_steps=40)  # past the evaluation where a step would compile
    assert all(torch.isfinite(torch.tensor(out["loss"])))
    assert not pde.native_active(model)


def test_a_copy_of_the_network_shares_the_problem():
    pde, trainer = _build("heat")
    twin = copy.deepcopy(trainer.model)
    assert twin.conditions is trainer.model.conditions
    z = torch.rand(5, 2, dtype=torch.float64)
    torch.testing.assert_close(twin(z), trainer.model(z))


def test_nothing_to_build_in_is_an_error():
    pde = CustomPDE(
        "u_xx + u_yy + 1",
        domain={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        boundary_conditions=ZERO,
    )
    with pytest.raises(ValueError, match="nothing to build in"):
        pde.build_trainer("feedforward", model={"hidden_dims": [6, 5]}, conditions="built_in")


def test_data_that_disagree_at_the_corners_are_reported():
    pde = CustomPDE(
        "u_t - 0.1*u_xx",
        domain=DOMAIN,
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": {"value": 1.0}},
    )
    with pytest.warns(UserWarning, match="disagree at the corners"):
        trainer = pde.build_trainer(
            "feedforward", model={"hidden_dims": [6, 5]}, conditions="built_in"
        )
    z = torch.tensor([[0.0, 0.5], [1.0, 0.5]])
    torch.testing.assert_close(trainer.model(z), torch.ones(2, 1))  # the sides are exact


def test_a_third_order_equation_without_its_third_condition_is_reported():
    with pytest.warns(UserWarning, match="order 3"):
        from_catalog("kdv_soliton").build_trainer(
            "feedforward", model={"hidden_dims": [6, 5]}, conditions="built_in"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # second order: nothing to report
        from_catalog("heat").build_trainer(
            "feedforward", model={"hidden_dims": [6, 5]}, conditions="built_in"
        )


def test_the_option_is_checked_and_defaults_to_the_loss():
    assert ModelConfig.from_architecture("feedforward", {}, 2, 1).conditions == "loss"
    with pytest.raises(ValueError, match="conditions"):
        ModelConfig.from_architecture("feedforward", {"conditions": "hard"}, 2, 1)
    _, trainer = _build("heat", conditions="loss")
    assert trainer.model.conditions is None and trainer.model.built_in is None


def test_a_run_from_the_command_line_path_reloads_with_its_conditions(tmp_path):
    with open(DEFAULT_CONFIG_PATH) as f:
        base = yaml.safe_load(f)
    config = build_config_dict(base, "heat", "feedforward", epochs=2, conditions="built_in")
    assert config["model"]["conditions"] == "built_in"
    config["training"].update({"num_collocation_points": 32, "batch_size": 32, "device": "cpu"})
    config["model"]["hidden_dims"] = [6, 5]
    config["paths"]["results_dir"] = str(tmp_path)
    run_training(config, torch.device("cpu"))
    run_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    pde, model, _ = load_run(run_dir)
    assert model.built_in["initial"] and model.conditions is not None
    x = torch.rand(9, 1)
    start = torch.full_like(x, float(pde.time_domain[0]))
    torch.testing.assert_close(
        model(torch.cat([x, start], dim=1)), pde.initial_condition(x, start), atol=1e-6, rtol=0
    )
