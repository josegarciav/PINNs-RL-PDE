"""The loss as rows and a Jacobian (pinnrl.training.least_squares), and Levenberg-Marquardt."""

import math
import warnings

import pytest
import torch

from pinnrl import CustomPDE
from pinnrl.config import TrainingConfig
from pinnrl.neural_networks.base_network import ExactLayerNorm
from pinnrl.pdes.catalog import from_catalog
from pinnrl.training import least_squares
from pinnrl.training.least_squares import KalmanFilter, LevenbergMarquardt, Linearization

DOMAIN = {"x": (0.0, 1.0), "t": (0.0, 1.0)}
ZERO = {"dirichlet": {"value": 0.0}}
SMALL = dict(num_boundary_points=5, num_initial_points=5, early_stopping={"enabled": False})


def _observed():
    pde = from_catalog(
        "heat", trainable_parameters=["alpha"], parameter_initial_guesses={"alpha": 0.1}
    )
    pde.generate_synthetic_observations(n_points=7, noise_std=0.01, seed=0)
    return pde


PROBLEMS = {
    "heat": (lambda: from_catalog("heat"), {}),
    "burgers": (lambda: from_catalog("burgers"), {}),
    "third order": (lambda: from_catalog("kdv_soliton"), {}),
    "a mixed derivative": (
        lambda: CustomPDE(
            "u_t + u_x + u*u_x - u_xxt",
            domain=DOMAIN,
            initial_condition="sin(pi*x)",
            boundary_conditions=ZERO,
        ),
        {},
    ),
    "a system": (
        lambda: CustomPDE(
            ["u_t - 0.1*u_xx + u*v^2 - a*sin(x)", "v_t - 0.05*v_xx - u*v^2 + b*v"],
            fields=["u", "v"],
            domain=DOMAIN,
            parameters={"a": 0.3, "b": 0.7},
            initial_condition={"u": "sin(pi*x)", "v": "x"},
            boundary_conditions=ZERO,
            field_weights={"u": 1.0, "v": 4.0},
        ),
        {},
    ),
    "two space dimensions": (
        lambda: CustomPDE(
            "u_t - 0.1*(u_xx + u_yy) + u^3",
            domain={"x": (0.0, 1.0), "y": (0.0, 2.0), "t": (0.0, 1.0)},
            initial_condition="sin(pi*x)*y",
            boundary_conditions=ZERO,
        ),
        {},
    ),
    "an ordinary equation": (
        lambda: CustomPDE("u_t + 2*u - cos(t)", domain={"t": (0.0, 2.0)}, initial_condition="1"),
        {},
    ),
    "periodic sides": (
        lambda: CustomPDE(
            "u_t + u_x - 0.05*u_xx",
            domain=DOMAIN,
            initial_condition="sin(2*pi*x)",
            boundary_conditions={"periodic": {}},
        ),
        {},
    ),
    "a condition on one side only": (
        lambda: CustomPDE(
            "u_t + u_x",
            domain=DOMAIN,
            initial_condition="sin(pi*x)",
            boundary_conditions={"dirichlet": {"left": "-sin(pi*t)"}},
        ),
        {},
    ),
    "trainable parameters": (
        lambda: CustomPDE(
            "u_t - alpha*u_xx + beta*u^2",
            domain=DOMAIN,
            parameters={"alpha": 0.1, "beta": 0.5},
            trainable_parameters=["alpha", "beta"],
            initial_condition="sin(pi*x)",
            boundary_conditions=ZERO,
        ),
        {},
    ),
    "a parameter that starts at zero": (
        lambda: CustomPDE(
            "u_t - alpha*u_xx",
            domain=DOMAIN,
            parameters={"alpha": 0.0},
            trainable_parameters=["alpha"],
            initial_condition="sin(pi*x)",
            boundary_conditions=ZERO,
        ),
        {},
    ),
    "an unknown function": (
        lambda: CustomPDE(
            "u_t - k*u_xx",
            domain=DOMAIN,
            unknown_functions={"k": {"inputs": ["x", "t"], "positive": True, "initial": 0.1}},
            initial_condition="sin(pi*x)",
            boundary_conditions=ZERO,
        ),
        {},
    ),
    "observations": (_observed, dict(mode="data_augmented")),
    "scaled inputs and outputs": (lambda: from_catalog("heat"), dict(normalize=True)),
    "layer normalization": (lambda: from_catalog("burgers"), dict(layer_norm=True)),
}


def _build(name, n=9, optimizer="adam", **more):
    torch.manual_seed(0)
    make, options = PROBLEMS[name]
    options = {"precision": "float64", **options, **more}
    pde = make()
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [6, 5], "layer_norm": options.pop("layer_norm", False)},
        derivatives="autograd",
        optimizer=optimizer,
        num_collocation_points=n,
        batch_size=n,
        **SMALL,
        **options,
    )
    x, t = pde.generate_collocation_points(n)
    return pde, trainer, x, t


@pytest.mark.parametrize("name", PROBLEMS)
def test_rows_and_jacobian_match_the_loss(name):
    """The rows' squares sum to the trainer's loss, and J is its exact derivative."""
    pde, trainer, x, t = _build(name)
    lin = Linearization(pde, trainer.model)
    got, reference = lin.linearize(x, t), lin.by_autograd(x, t)
    assert got.loss == pytest.approx(lin.loss(x, t), rel=1e-12)
    assert got.loss == pytest.approx(float(got.losses["total"]), rel=1e-12)
    assert got.jacobian.shape == (got.residual.numel(), lin.size)
    torch.testing.assert_close(got.residual, reference.residual, rtol=1e-10, atol=1e-13)
    scale = float(reference.jacobian.abs().max())
    assert float((got.jacobian - reference.jacobian).abs().max()) < 1e-9 * scale
    # the gradient of the loss, as every other optimizer sees it
    total = pde.compute_loss(trainer.model, x.double(), t.double())["total"]
    grads = torch.autograd.grad(total, lin.parameters, allow_unused=True)
    flat = torch.cat(
        [
            (torch.zeros_like(p) if g is None else g).reshape(-1)
            for g, p in zip(grads, lin.parameters, strict=True)
        ]
    )
    torch.testing.assert_close(2.0 * got.jacobian.T @ got.residual, flat, rtol=1e-8, atol=1e-11)


def test_it_finds_the_derivatives_an_equation_uses():
    pde, trainer, x, t = _build("heat")
    lin = Linearization(pde, trainer.model)
    lin.linearize(x, t)
    assert lin._structure[0] == [(0, 1), (2, 0)]  # u_t and u_xx at the collocation points
    assert all(used == [(0, 0)] for call, used in lin._structure.items() if call > 0)
    pde, trainer, x, t = _build("a mixed derivative")
    lin = Linearization(pde, trainer.model)
    lin.linearize(x, t)
    assert (2, 1) in lin._structure[0]


def test_read_and_write_move_every_weight():
    pde, trainer, x, t = _build("trainable parameters")
    lin = Linearization(pde, trainer.model)
    vector = lin.read()
    assert vector.numel() == lin.size == sum(p.numel() for p in lin.parameters)
    lin.write(vector + 1.0)
    torch.testing.assert_close(lin.read(), vector + 1.0)
    assert pde.get_trainable_parameter_values()["alpha"] == pytest.approx(1.1)


def test_many_problem_parameters_take_the_row_by_row_path(monkeypatch):
    pde, trainer, x, t = _build("trainable parameters")
    lin = Linearization(pde, trainer.model)
    few = lin.linearize(x, t).jacobian
    monkeypatch.setattr(least_squares, "DIRECT_LIMIT", 0)
    torch.testing.assert_close(lin.linearize(x, t).jacobian, few, rtol=1e-10, atol=1e-13)


def test_a_row_over_several_points_is_refused(monkeypatch):
    pde, trainer, x, t = _build("heat")

    def mean_free(model):
        x0, t0 = pde._seeded_points("initial", 5)
        u = model(torch.cat([x0, t0], dim=1))
        return pde._apply_loss_fn(u - u.mean())

    monkeypatch.setattr(pde, "_initial_loss", mean_free)
    with pytest.raises(NotImplementedError, match="one point"):
        Linearization(pde, trainer.model).linearize(x, t)

    def one_number(model):
        x0, t0 = pde._seeded_points("initial", 5)
        return pde._apply_loss_fn(model(torch.cat([x0, t0], dim=1)).mean().reshape(1, 1))

    monkeypatch.setattr(pde, "_initial_loss", one_number)
    with pytest.raises(NotImplementedError, match="one point"):
        Linearization(pde, trainer.model).linearize(x, t)


def test_a_derivative_above_the_limit_is_refused(monkeypatch):
    pde, trainer, x, t = _build("heat")
    monkeypatch.setattr(least_squares, "MAX_ORDER", 1)
    with pytest.raises(NotImplementedError, match="order 2"):
        Linearization(pde, trainer.model).linearize(x, t)


@pytest.mark.parametrize(
    "option, message",
    [
        (dict(loss_function="mae"), "mse"),
        (dict(adaptive_weights={"enabled": True}), "fixed loss weights"),
    ],
)
def test_it_needs_a_fixed_sum_of_squares(option, message):
    pde, trainer, x, t = _build("heat", **option)
    with pytest.raises(ValueError, match=message):
        Linearization(pde, trainer.model).linearize(x, t)


def test_a_changed_loss_is_noticed():
    pde, trainer, x, t = _build("heat")
    lin = Linearization(pde, trainer.model)
    lin.linearize(x, t)
    lin._structure.pop(3)
    with pytest.raises(RuntimeError, match="different number"):
        lin.linearize(x, t)


def test_a_term_left_out_of_the_objective_gives_no_rows():
    pde, trainer, x, t = _build("observations", mode="data_only")
    lin = Linearization(pde, trainer.model)
    got = lin.linearize(x, t)
    assert got.residual.numel() == 7  # the observations only
    torch.testing.assert_close(got.jacobian, lin.by_autograd(x, t).jacobian, rtol=1e-10, atol=1e-13)


def test_levenberg_marquardt_trains_through_the_trainer():
    pde, trainer, _, _ = _build("heat", n=64, optimizer="lm")
    assert isinstance(trainer.optimizer, LevenbergMarquardt)
    assert trainer.scheduler is None
    assert next(trainer.model.parameters()).dtype == torch.float64
    out = trainer.train_steps(num_steps=12, resample_every=4)
    assert out["loss"][-1] < 1e-2 * out["loss"][0]
    assert torch.get_default_dtype() == torch.float32  # put back after the loop
    assert trainer.optimizer.damping > 0


def test_levenberg_marquardt_identifies_a_coefficient():
    pde, trainer, _, _ = _build("observations", n=32, optimizer="lm")
    before = pde.get_trainable_parameter_values()["alpha"]
    out = trainer.train_steps(num_steps=6, resample_every=3)
    assert out["loss"][-1] < out["loss"][0]
    assert pde.get_trainable_parameter_values()["alpha"] != before


def test_precision_auto_is_float64_for_the_least_squares_optimizers_only():
    for optimizer in ("lm", "filter"):
        _, trainer, _, _ = _build("heat", optimizer=optimizer, precision="auto")
        assert next(trainer.model.parameters()).dtype == torch.float64
    _, trainer, _, _ = _build("heat", precision="auto")
    assert next(trainer.model.parameters()).dtype == torch.float32
    _, trainer, _, _ = _build("heat", optimizer="lm", precision="float32", n=16)
    assert next(trainer.model.parameters()).dtype == torch.float32
    out = trainer.train_steps(num_steps=4)
    assert out["loss"][-1] < out["loss"][0]


def test_a_float64_trainer_validates_and_trains_with_adam():
    pde, trainer, _, _ = _build("heat", n=16)
    out = trainer.train_steps(num_steps=3)
    assert math.isfinite(out["loss"][-1])
    assert math.isfinite(trainer._compute_validation_loss(8)["total_loss"])
    grid = torch.rand(4, 2)  # float32 points into a float64 network
    assert trainer.model(grid).dtype == torch.float64


def test_a_float64_network_is_graded_in_float64():
    pde = from_catalog("heat")

    class Exact(torch.nn.Module):  # the exact solution, as a network in float64
        def __init__(self):
            super().__init__()
            self.one = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

        def forward(self, z):
            decay = torch.exp(-0.1 * math.pi**2 * z[:, 1:])
            return self.one * decay * torch.sin(math.pi * z[:, :1])

    assert torch.get_default_dtype() == torch.float32  # the points are drawn in float32
    assert pde.validate(Exact())["l2_error"] < 1e-13  # in float32 it would stop near 1e-7
    assert pde.validate(Exact().float())["l2_error"] < 1e-5


def test_more_rows_than_weights_solves_through_the_weights():
    torch.manual_seed(0)
    pde = from_catalog("heat")
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [2], "layer_norm": False},
        optimizer="lm",
        num_collocation_points=32,
        batch_size=32,
        **SMALL,
    )
    assert trainer.optimizer.linearization.size < 32
    out = trainer.train_steps(num_steps=5)
    assert out["loss"][-1] < out["loss"][0]


def test_a_step_that_raises_the_loss_is_undone(monkeypatch):
    pde, trainer, x, t = _build("heat", optimizer="lm")
    optimizer = trainer.optimizer
    before, damping = optimizer.linearization.read(), optimizer.damping
    monkeypatch.setattr(optimizer.linearization, "loss", lambda x, t: float("inf"))
    optimizer.step(x, t)
    torch.testing.assert_close(optimizer.linearization.read(), before)
    assert optimizer.rejected == optimizer.tries == 8
    assert optimizer.damping > 1e6 * damping  # grown by 2, 4, 8, ... at each refusal


def test_a_rank_deficient_system_is_still_solved():
    pde, trainer, x, t = _build("heat", optimizer="lm")
    optimizer = trainer.optimizer
    optimizer.param_groups[0]["damping"] = 1e-300
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.zero_()  # every hidden unit the same: J has rank far below its size
    losses = optimizer.step(x, t)
    assert math.isfinite(float(losses["total"]))
    assert bool(torch.isfinite(optimizer.linearization.read()).all())


def test_levenberg_marquardt_refuses_what_it_cannot_use():
    pde, trainer, x, t = _build("heat")
    with pytest.raises(ValueError, match="positive"):
        LevenbergMarquardt(pde, trainer.model, damping=0.0)
    optimizer = LevenbergMarquardt(pde, trainer.model)
    with torch.no_grad():
        next(trainer.model.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        optimizer.step(x, t)


def test_levenberg_marquardt_warns_about_a_large_network(monkeypatch):
    pde, trainer, x, t = _build("heat")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LevenbergMarquardt(pde, trainer.model)
    monkeypatch.setattr(LevenbergMarquardt, "LARGE", 10)
    with pytest.warns(UserWarning, match="few thousand weights"):
        LevenbergMarquardt(pde, trainer.model)


@pytest.mark.parametrize("name", ["heat", "a system", "scaled inputs and outputs"])
def test_the_jacobian_of_chosen_parameters(name):
    pde, trainer, x, t = _build(name)
    lin = Linearization(pde, trainer.model)
    full = lin.linearize(x, t)
    names = lin._names[-2:]  # the last layer: its weight and its bias
    width = sum(dict(trainer.model.named_parameters())[n].numel() for n in names)
    part = lin.linearize(x, t, only=names)
    torch.testing.assert_close(part.residual, full.residual)
    assert part.jacobian.shape == (full.jacobian.shape[0], width)
    last = lin._model_size
    torch.testing.assert_close(part.jacobian, full.jacobian[:, last - width : last])
    first = lin.linearize(x, t, only=lin._names[:1])
    torch.testing.assert_close(first.jacobian, full.jacobian[:, : first.jacobian.shape[1]])


def test_the_last_layer_solved_on_a_linear_equation():
    pde, trainer, x, t = _build("heat", n=32, optimizer="lm", lm={"last_layer": "solved"})
    optimizer = trainer.optimizer
    assert optimizer.last_layer == "solved" and optimizer.warm_steps == 60
    lin = optimizer.linearization
    names, solved, moved = optimizer._last
    assert names == lin._names[-2:] and len(solved) == 6 and len(solved) + len(moved) == lin.size
    before = lin.loss(x, t)
    theta = optimizer._solve_last(lin.read(), x, t)
    lin.write(theta)
    state = lin.linearize(x, t)
    assert state.loss < before
    slope = state.jacobian[:, solved].T @ state.residual  # zero at a least-squares solution
    assert float(slope.abs().max()) < 1e-9 * float(state.jacobian[:, solved].abs().max())
    torch.testing.assert_close(theta[moved], lin.read()[moved])  # the other weights stay
    again = optimizer._solve_last(theta, x, t)
    torch.testing.assert_close(again, theta, rtol=0, atol=1e-7 * float(theta.abs().max()))


def test_a_solved_last_layer_is_more_accurate_on_a_linear_equation():
    errors = {}
    for last_layer in ("trained", "solved"):
        pde, trainer, _, _ = _build(
            "heat", n=128, optimizer="lm", lm={"last_layer": last_layer, "warm_steps": 0}
        )
        out = trainer.train_steps(num_steps=10, resample_every=5)
        assert out["loss"][-1] < out["loss"][0]
        errors[last_layer] = pde.validate(trainer.model)["l2_error"]
    assert errors["solved"] < 0.5 * errors["trained"]


def test_the_warm_steps_train_every_weight():
    weights = {}
    for last_layer in ("trained", "solved"):
        _, trainer, _, _ = _build(
            "burgers", n=32, optimizer="lm", lm={"last_layer": last_layer, "warm_steps": 3}
        )
        trainer.train_steps(num_steps=3, resample_every=3)
        weights[last_layer] = trainer.optimizer.linearization.read()
        if last_layer == "solved":  # then the last layer is solved, on a nonlinear equation too
            out = trainer.train_steps(num_steps=3, resample_every=3)
            assert out["loss"][-1] <= out["loss"][0] and trainer.optimizer.steps == 6
    torch.testing.assert_close(weights["solved"], weights["trained"])


@pytest.mark.parametrize("name", ["a system", "observations", "scaled inputs and outputs"])
def test_a_solved_last_layer_on_other_problems(name):
    pde, trainer, _, _ = _build(
        name, n=32, optimizer="lm", lm={"last_layer": "solved", "warm_steps": 1}
    )
    out = trainer.train_steps(num_steps=5, resample_every=5)
    assert out["loss"][-1] < out["loss"][0]
    assert bool(torch.isfinite(trainer.optimizer.linearization.read()).all())


def test_a_solved_last_layer_with_the_data_built_in():
    pde, trainer, _, _ = _build(
        "heat",
        n=64,
        optimizer="lm",
        conditions="built_in",
        lm={"last_layer": "solved", "warm_steps": 0},
    )
    out = trainer.train_steps(num_steps=6, resample_every=3)
    assert out["loss"][-1] < 1e-2 * out["loss"][0]


def test_a_solved_last_layer_refuses_what_it_cannot_use():
    pde, trainer, _, _ = _build("heat")
    with pytest.raises(ValueError, match="last_layer"):
        LevenbergMarquardt(pde, trainer.model, last_layer="frozen")
    with pytest.raises(ValueError, match="last_layer"):
        TrainingConfig.from_dict({"lm": {"last_layer": "frozen"}})
    config = TrainingConfig.from_dict({"lm": {"last_layer": "solved", "warm_steps": 5}})
    assert config.lm.last_layer == "solved" and config.lm.warm_steps == 5
    assert TrainingConfig.from_dict({}).lm.last_layer == "trained"

    class Squared(torch.nn.Module):  # an output that is not linear in the last layer
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, z):
            return self.inner(z) ** 2

    with pytest.raises(ValueError, match="linear in the last layer"):
        LevenbergMarquardt(pde, Squared(trainer.model), last_layer="solved")

    class NoLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))

        def forward(self, z):
            return self.scale * z.sum(dim=1, keepdim=True)

    with pytest.raises(ValueError, match="ends in a linear layer"):
        LevenbergMarquardt(pde, NoLinear(), last_layer="solved")


def test_rows_without_their_counts():
    pde, trainer, x, t = _build("heat")
    got = Linearization(pde, trainer.model).linearize(x, t)
    r, J = got.per_row()
    assert got.term_sizes.tolist() == [9.0] * 9 + [5.0] * 10 + [5.0] * 5
    torch.testing.assert_close(r, got.residual * got.term_sizes.sqrt())
    torch.testing.assert_close(J, got.jacobian * got.term_sizes.sqrt()[:, None])
    assert float(r @ r) == pytest.approx(float((got.residual**2 * got.term_sizes).sum()))


def test_the_kalman_filter_trains_through_the_trainer():
    pde, trainer, _, _ = _build("heat", n=24, optimizer="filter")
    optimizer = trainer.optimizer
    assert isinstance(optimizer, KalmanFilter) and trainer.scheduler is None
    first = [p.clone() for p in pde._seeded_points("initial", 5)]
    out = trainer.train_steps(num_steps=60)
    assert min(out["loss"][-5:]) < 1e-2 * out["loss"][0]
    assert optimizer.steps == 60
    P = optimizer.covariance
    assert P.shape == (optimizer.linearization.size,) * 2
    torch.testing.assert_close(P, P.T)
    assert float(P.diagonal().min()) > 0
    # the boundary and initial points are drawn again at every step
    assert not torch.equal(pde._seeded_points("initial", 5)[0], first[0])


@pytest.mark.parametrize("noise", [1.0, 4.0])
def test_the_filter_takes_the_covariance_step_through_its_square_root(monkeypatch, noise):
    pde, trainer, x, t = _build("heat", optimizer="filter")
    optimizer = trainer.optimizer
    lin = optimizer.linearization
    optimizer.step(x, t)  # a covariance that is no longer the prior
    P, theta = optimizer.covariance, lin.read().double()
    pde._points_epoch = optimizer.steps + 1  # the points the next step draws
    pde._fixed_points.clear()
    r, J = lin.linearize(x, t).per_row()
    K = P @ J.T @ torch.linalg.inv(J @ P @ J.T + noise * torch.eye(J.shape[0], dtype=J.dtype))
    forget = 1.0 - 1.0 / optimizer.shortest
    true_loss, calls = lin.loss, []

    def first_try_fails(x, t):  # so the step is taken with four times the noise
        calls.append(1)
        return float("inf") if len(calls) == 1 else true_loss(x, t)

    if noise > 1.0:
        monkeypatch.setattr(lin, "loss", first_try_fails)
    optimizer.step(x, t)
    torch.testing.assert_close(lin.read().double(), theta - K @ r, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(
        optimizer.covariance, (P - K @ J @ P) / forget, rtol=1e-9, atol=1e-12
    )
    torch.testing.assert_close(optimizer.root @ optimizer.root.T, optimizer.covariance)


def test_the_filter_skips_a_batch_whose_factorization_fails(monkeypatch):
    pde, trainer, x, t = _build("heat", optimizer="filter")
    optimizer = trainer.optimizer
    optimizer.step(x, t)
    before = optimizer.linearization.read()

    def fails(*args, **kwargs):
        raise torch.linalg.LinAlgError("no convergence")

    monkeypatch.setattr(torch.linalg, "svd", fails)
    optimizer.step(x, t)
    torch.testing.assert_close(optimizer.linearization.read(), before)
    assert optimizer.rejected == 1
    torch.testing.assert_close(optimizer.root, torch.eye(before.numel(), dtype=torch.float64))


def test_the_filter_refuses_a_step_that_raises_the_loss(monkeypatch):
    pde, trainer, x, t = _build("heat", optimizer="filter")
    optimizer = trainer.optimizer
    optimizer.step(x, t)
    before = optimizer.linearization.read()
    monkeypatch.setattr(optimizer.linearization, "loss", lambda x, t: float("inf"))
    optimizer.step(x, t)
    torch.testing.assert_close(optimizer.linearization.read(), before)
    assert optimizer.rejected >= 1 and optimizer.steps == 2
    torch.testing.assert_close(optimizer.covariance, torch.eye(before.numel(), dtype=torch.float64))


def test_the_filter_tries_a_refused_step_again_with_more_noise(monkeypatch):
    pde, trainer, x, t = _build("heat", optimizer="filter")
    optimizer = trainer.optimizer
    lin = optimizer.linearization
    before = lin.read()
    true_loss, calls = lin.loss, []

    def first_try_fails(x, t):
        calls.append(1)
        return float("inf") if len(calls) == 1 else true_loss(x, t)

    monkeypatch.setattr(lin, "loss", first_try_fails)
    optimizer.step(x, t)
    assert (optimizer.retried, optimizer.rejected, len(calls)) == (1, 0, 2)
    assert not torch.equal(lin.read(), before)
    # the covariance is the one of the step taken: below the prior where the rows measured
    P = optimizer.covariance
    assert float(torch.linalg.eigvalsh(P).min()) > 0
    assert float(P.diagonal().sum()) < P.shape[0] / (1.0 - 1.0 / optimizer.shortest)


def test_the_filter_caps_every_variance():
    torch.manual_seed(0)
    pde = from_catalog("heat")
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [6, 5], "layer_norm": False},
        optimizer="filter",
        filter={"cap": 1.5, "shortest": 2.0, "memory": 1.0},
        num_collocation_points=4,
        batch_size=4,
        num_boundary_points=1,
        num_initial_points=1,
        early_stopping={"enabled": False},
    )
    trainer.train_steps(num_steps=12)
    assert float(trainer.optimizer.covariance.diagonal().max()) <= 1.5 * (1 + 1e-12)
    assert trainer.optimizer.shortest == 2.0 and trainer.optimizer.memory == 1.0


def test_the_filter_refuses_what_it_cannot_use(monkeypatch):
    pde, trainer, x, t = _build("heat")
    with pytest.raises(ValueError, match="positive"):
        KalmanFilter(pde, trainer.model, prior=0.0)
    monkeypatch.setattr(KalmanFilter, "MAX_SIZE", 10)
    with pytest.raises(ValueError, match="covariance"):
        KalmanFilter(pde, trainer.model)
    monkeypatch.undo()
    optimizer = KalmanFilter(pde, trainer.model)
    with torch.no_grad():
        next(trainer.model.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        optimizer.step(x, t)


def test_the_configuration_checks_the_new_options():
    base = dict(num_epochs=1, batch_size=8, num_collocation_points=8)
    config = TrainingConfig.from_dict({**base, "optimizer": "lm", "lm": {"damping": "1e-2"}})
    assert config.lm.damping == 0.01 and config.lm.tries == 8 and config.precision == "auto"
    with pytest.raises(ValueError, match="precision"):
        TrainingConfig.from_dict({**base, "precision": "float16"})
    with pytest.raises(ValueError, match="unknown optimizer 'newton'; known: .*filter, lbfgs, lm"):
        TrainingConfig.from_dict({**base, "optimizer": "newton"})
    with pytest.raises(ValueError, match="did you mean 'stratified'"):
        TrainingConfig.from_dict({**base, "collocation_distribution": "stratify"})
    config = TrainingConfig.from_dict({**base, "optimizer": "filter", "filter": {"memory": "50"}})
    assert config.filter.memory == 50.0 and config.filter.cap == 1e20


def test_layer_norm_is_the_same_inside_a_function_transform():
    torch.manual_seed(0)
    norm = ExactLayerNorm(5).double()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-1.0, 1.0)
    x = torch.randn(3, 5, dtype=torch.float64)
    inside = torch.func.vmap(norm)(x)
    torch.testing.assert_close(inside, norm(x), rtol=1e-14, atol=1e-15)
