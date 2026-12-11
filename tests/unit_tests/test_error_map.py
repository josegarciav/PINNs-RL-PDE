"""The error of a network measured by a coarse solve (pinnrl.analysis.error_map)."""

import numpy as np
import pytest
import torch

from pinnrl import CustomPDE
from pinnrl.analysis import ErrorMap, error_map
from pinnrl.pdes.catalog import from_catalog

DOMAIN = {"x": (0.0, 1.0), "t": (0.0, 1.0)}


def _periodic_heat():
    return CustomPDE(
        "u_t - 0.05*u_xx",
        domain=DOMAIN,
        initial_condition="sin(2*pi*x)",
        boundary_conditions={"periodic": {}},
        exact_solution="exp(-0.05*4*pi^2*t)*sin(2*pi*x)",
    )


def _two_kinds_of_sides():
    return CustomPDE(
        ["u_t - 0.1*u_xx", "v_t + v_x - 0.05*v_xx"],
        fields=["u", "v"],
        domain=DOMAIN,
        initial_condition={"u": "sin(pi*x)", "v": "sin(2*pi*x)"},
        boundary_conditions={"u": {"dirichlet": {"value": 0.0}}, "v": {"periodic": {}}},
        exact_solution={
            "u": "exp(-0.1*pi^2*t)*sin(pi*x)",
            "v": "exp(-0.05*4*pi^2*t)*sin(2*pi*(x - t))",
        },
    )


def _trained(key, steps, conditions="loss", optimizer="lm"):
    torch.manual_seed(0)
    pde = from_catalog(key) if isinstance(key, str) else (key() if callable(key) else key)
    trainer = pde.build_trainer(
        "feedforward",
        model={"hidden_dims": [12, 12], "layer_norm": False},
        optimizer=optimizer,
        conditions=conditions,
        batch_size=128,
        num_collocation_points=128,
        num_boundary_points=32,
        num_initial_points=32,
        early_stopping={"enabled": False},
    )
    trainer.train_steps(num_steps=steps, resample_every=4)
    return pde, trainer.model


def _truth(pde, measured):
    """The true error and the exact solution on the map's nodes: ``(fields, time, space)``."""
    grid_x, grid_t = np.meshgrid(measured.x, measured.t)
    points = torch.tensor(np.stack([grid_x.ravel(), grid_t.ravel()], axis=1))
    exact = pde.exact_solution(points[:, :1], points[:, 1:]).numpy()
    exact = np.moveaxis(exact.reshape(*grid_x.shape, -1), 2, 0)
    return measured.solution[: exact.shape[0]] - exact, exact


def _rms(values):
    return float(np.sqrt(np.mean(values**2)))


@pytest.mark.parametrize(
    "key, conditions",
    [
        ("heat", "loss"),
        ("heat", "built_in"),
        ("heat_source", "loss"),
        ("reaction_diffusion_linear", "loss"),
        ("reaction_diffusion_pair", "loss"),  # two fields
        ("advection_diffusion", "loss"),  # periodic sides
        (_periodic_heat, "loss"),
        (_two_kinds_of_sides, "loss"),  # one field with values on its sides, one periodic
    ],
)
def test_the_measured_error_is_the_true_error(key, conditions):
    pde, model = _trained(key, 8, conditions)
    measured = error_map(pde, model, n=64)
    assert isinstance(measured, ErrorMap)
    fields = int(pde.config.output_dim or 1)
    assert measured.error.shape == measured.solution.shape == (fields, 65, 65)
    assert measured.residual.shape == (fields, 65, 65)
    assert measured.x.shape == measured.t.shape == (65,)
    error, exact = _truth(pde, measured)
    assert _rms(measured.error - error) < 0.02 * _rms(error)  # the map, node by node
    assert measured.relative_error == pytest.approx(_rms(error) / _rms(exact), rel=0.02)
    assert measured.trusted and measured.spread < 0.1
    assert _rms(measured.corrected - exact) < 0.01 * _rms(error)  # the error taken off


def test_a_nonlinear_equation_and_the_second_grid():
    pde, model = _trained("burgers_travelling_wave", 12)
    fine = error_map(pde, model, n=128)
    error, _ = _truth(pde, fine)
    assert fine.trusted and fine.spread < 0.5
    assert _rms(fine.error - error) < 0.15 * _rms(error)
    coarse = error_map(pde, model, n=16)  # too few cells for this front: said so
    error, _ = _truth(pde, coarse)
    assert not coarse.trusted and coarse.spread > 0.5
    assert _rms(coarse.error - error) > 0.5 * _rms(error)
    unchecked = error_map(pde, model, n=16, check=False)
    assert unchecked.spread is None and unchecked.trusted
    np.testing.assert_allclose(unchecked.error, coarse.error)


@pytest.mark.parametrize(
    "key",
    ["heat", "advection_diffusion", _two_kinds_of_sides],  # sides with values, periodic, both
)
def test_measured_again_a_linear_equation_leaves_nothing(key):
    pde, model = _trained(key, 3)  # a large error: a linear equation is measured at any size
    measured = error_map(pde, model, n=32)
    assert measured.again is not None and measured.again < 1e-8
    assert error_map(pde, model, n=32, again=False).again is None


def test_measured_again_a_nonlinear_equation_leaves_the_second_order():
    pde, model = _trained("burgers_travelling_wave", 2)  # hardly trained: an error of order 1
    early = error_map(pde, model, n=64)
    error, exact = _truth(pde, early)
    assert _rms(error) > 0.3 * _rms(exact)
    assert early.again > 0.1  # the linearization is not to be relied on here
    pde, model = _trained("burgers_travelling_wave", 12)
    late = error_map(pde, model, n=64)
    error, exact = _truth(pde, late)
    assert late.again < 0.1 and late.again < 0.5 * early.again
    relative = _rms(error) / _rms(exact)
    assert 0.2 * relative < late.again < 10 * relative  # of the order of the error itself
    without = error_map(pde, model, n=64, again=False)
    np.testing.assert_allclose(without.error, late.error)  # the first measurement is the same


def test_a_float32_network_trained_by_adam():
    pde, model = _trained("heat", 30, optimizer="adam")
    assert next(model.parameters()).dtype == torch.float32
    measured = error_map(pde, model, n=32)
    error, exact = _truth(pde, measured)
    assert measured.relative_error == pytest.approx(_rms(error) / _rms(exact), rel=0.02)
    assert measured.trusted


def test_a_problem_class_of_the_registry():
    from pinnrl.config import Config, ModelConfig, TrainingConfig
    from pinnrl.neural_networks import PINNModel
    from pinnrl.pdes import HeatEquation, PDEConfig

    torch.manual_seed(0)
    device = torch.device("cpu")
    training = TrainingConfig.from_dict({"num_boundary_points": 16, "num_initial_points": 16})
    pde = HeatEquation(
        PDEConfig(
            name="Heat Equation",
            domain=[[0.0, 1.0]],
            time_domain=[0.0, 1.0],
            parameters={"alpha": 0.1},
            boundary_conditions={"periodic": {}},
            initial_condition={"type": "sine", "amplitude": 1.0, "frequency": 1.0},
            exact_solution={"type": "sin_exp_decay", "amplitude": 1.0, "frequency": 1.0},
            dimension=1,
            device=device,
            training=training,
        )
    )
    config = Config()
    config.device, config.training = device, training
    config.model = ModelConfig.from_architecture(
        "feedforward", {"hidden_dims": [12, 12], "layer_norm": False}, input_dim=2, output_dim=1
    )
    model = PINNModel(config, device=device)  # untrained: the equation is linear
    measured = error_map(pde, model, n=64)
    error, exact = _truth(pde, measured)
    assert _rms(measured.error - error) < 0.02 * _rms(error)
    assert measured.trusted


def test_no_exact_solution_is_needed():
    pde, model = _trained("fisher_kpp", 8)
    assert not pde.has_exact_solution
    measured = error_map(pde, model, n=32)
    assert 0.0 < measured.relative_error < 1.0 and measured.trusted
    assert np.isfinite(measured.error).all()


@pytest.mark.parametrize(
    "key, text",
    [
        ("heat_2d", "one space dimension"),
        ("poisson", "one space dimension"),
        ("logistic", "one space dimension"),
        ("wave", r"derivative \(0, 2\)"),
        ("kdv_soliton", r"derivative \(3, 0\)"),
    ],
)
def test_what_the_map_does_not_cover(key, text):
    pde, model = _trained(key, 0)
    with pytest.raises(NotImplementedError, match=text):
        error_map(pde, model, n=16)


def test_other_refusals():
    pde, model = _trained("heat", 0)
    with pytest.raises(ValueError, match="even"):
        error_map(pde, model, n=15)
    with pytest.raises(ValueError, match="at least 4"):
        error_map(pde, model, n=2)
    error_map(pde, model, n=15, check=False)  # an odd count is fine without the check
    mixed = CustomPDE(
        "u_t - 0.1*u_xx - 0.01*u_xxt",
        domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )
    _, model = _trained(mixed, 0)
    with pytest.raises(NotImplementedError, match=r"derivative \(2, 1\)"):
        error_map(mixed, model, n=16)
    inlet = CustomPDE(
        "u_t + u_x",
        domain=DOMAIN,
        initial_condition="0",
        boundary_conditions={"dirichlet": {"left": "sin(2*pi*t)"}},
    )
    _, model = _trained(inlet, 0)
    with pytest.raises(NotImplementedError, match="dirichlet values on both sides or periodic"):
        error_map(inlet, model, n=16)
    no_data = CustomPDE(
        "u_t - 0.1*u_xx",
        domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        boundary_conditions={"periodic": {}},
    )
    _, model = _trained(no_data, 0)
    with pytest.raises(NotImplementedError, match="initial condition"):
        error_map(no_data, model, n=16)
    steady = CustomPDE(
        "u_xx + sin(pi*x)",
        domain={"x": (0.0, 1.0)},
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )
    _, model = _trained(steady, 0)
    with pytest.raises(NotImplementedError):
        error_map(steady, model, n=16)
