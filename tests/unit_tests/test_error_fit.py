"""The error of a network fitted in random features (pinnrl.analysis.error_fit)."""

import pytest
import torch

from pinnrl import CustomPDE
from pinnrl.analysis import ErrorFit, error_fit
from pinnrl.pdes.catalog import from_catalog

SMALL = dict(features=300, n_points=800)


def _periodic_heat():
    return CustomPDE(
        "u_t - 0.05*u_xx",
        domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
        initial_condition="sin(2*pi*x)",
        boundary_conditions={"periodic": {}},
        exact_solution="exp(-0.05*4*pi^2*t)*sin(2*pi*x)",
    )


def _trained(key, steps, conditions="loss", optimizer="lm", **more):
    torch.manual_seed(0)
    pde = from_catalog(key, **more) if isinstance(key, str) else key()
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


def _truth(pde, fit):
    """The true error and the exact solution on the fit's sample."""
    x, t = fit.points[:, : pde.dimension], fit.points[:, pde.dimension :]
    exact = pde.exact_solution(x.double(), t.double()).reshape(fit.solution.shape)
    return fit.solution.double() - exact, exact


def _rms(values):
    return float(values.double().pow(2).mean().sqrt())


@pytest.mark.parametrize(
    "key, conditions",
    [
        ("heat", "loss"),
        ("heat", "built_in"),
        ("wave", "loss"),  # second order in time
        ("poisson", "loss"),  # steady, two space dimensions
        ("heat_2d", "loss"),
        ("reaction_diffusion_pair", "loss"),  # two fields
        (_periodic_heat, "loss"),
    ],
)
def test_the_fit_is_the_true_error(key, conditions):
    pde, model = _trained(key, 12, conditions)
    fit = error_fit(pde, model, **SMALL)
    true, exact = _truth(pde, fit)
    assert isinstance(fit, ErrorFit) and fit.trusted and fit.left < 0.1 and fit.moved < 0.1
    assert fit.left == min(fit.tried.values()) and fit.tried[fit.scale] == fit.left
    assert _rms(fit.error - true) < 0.1 * _rms(true)
    assert fit.relative_error == pytest.approx(_rms(true) / _rms(exact), rel=0.1)


def test_a_float32_network_trained_by_adam():
    pde, model = _trained("heat", 300, optimizer="adam")
    assert next(model.parameters()).dtype == torch.float32
    fit = error_fit(pde, model, **SMALL)
    true, exact = _truth(pde, fit)
    assert fit.trusted and fit.error.dtype == torch.float32
    assert fit.relative_error == pytest.approx(_rms(true) / _rms(exact), rel=0.05)
    assert fit.relative_error > 1e-3  # a network that is far from the solution


def test_the_error_at_other_points_and_the_corrected_solution():
    pde, model = _trained("heat", 12)
    fit = error_fit(pde, model, **SMALL)
    torch.testing.assert_close(fit.at(fit.points), fit.error)
    points = torch.rand(50, 2, dtype=torch.float64)
    exact = pde.exact_solution(points[:, :1], points[:, 1:])
    with torch.no_grad():
        network = model(points)
    torch.testing.assert_close(fit.corrected(points), network - fit.at(points))
    assert _rms(fit.corrected(points) - exact) < 0.1 * _rms(network - exact)


def test_too_few_features_are_not_trusted():
    pde, model = _trained("heat", 12)
    fit = error_fit(pde, model, features=3, scales=(1.0,), n_points=400)
    assert not fit.trusted and fit.left > 0.1 and fit.scale == 1.0
    assert set(fit.tried_output) == {1.0}  # the second fit was made, and is no better


def test_again_is_small_on_a_good_fit_and_large_on_a_poor_one():
    """The corrected network measured again: what it finds is what the first fit missed."""
    pde, model = _trained("heat", 12)
    good = error_fit(pde, model, **SMALL)
    poor = error_fit(pde, model, features=6, scales=(1.0,), n_points=800, output_features=False)
    true, _ = _truth(pde, good)
    assert good.again < 1e-2 and _rms(good.error - true) < 1e-2 * _rms(true)
    assert poor.again > 0.1 and _rms(poor.error - true) > 0.1 * _rms(true)


class _Front(torch.nn.Module):
    """A front of width 0.03 moving at speed 1, out of place by ``shift``."""

    def __init__(self, shift):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(shift, dtype=torch.float64))

    def forward(self, z):
        return torch.tanh((z[:, :1] - z[:, 1:2] - 0.3 - self.shift) / 0.03)


def _front():
    return CustomPDE(
        "u_t + u_x",
        domain={"x": (0.0, 1.0), "t": (0.0, 0.5)},
        initial_condition="tanh((x - 0.3)/0.03)",
        boundary_conditions={"dirichlet": {"type": "exact"}},
        exact_solution="tanh((x - t - 0.3)/0.03)",
    )


def test_a_front_out_of_place_needs_features_of_the_networks_output():
    pde, model = _front(), _Front(0.002)
    first = error_fit(pde, model, output_features=False, **SMALL)
    true, exact = _truth(pde, first)
    assert not first.trusted and not first.output_features and first.tried_output == {}
    assert _rms(first.error - true) > 0.2 * _rms(true)  # thin in x and t: not resolved
    assert first.again > 0.1  # and the second round says so
    fit = error_fit(pde, model, **SMALL)
    true, exact = _truth(pde, fit)
    assert fit.trusted and fit.output_features and fit.tried == first.tried
    assert fit.left == min(fit.tried_output.values()) and fit.tried_output[fit.scale] == fit.left
    assert _rms(fit.error - true) < 0.01 * _rms(true)  # smooth in (x, t, u)
    assert fit.again < 0.01
    assert fit.relative_error == pytest.approx(_rms(true) / _rms(exact), rel=0.01)
    torch.testing.assert_close(fit.at(fit.points), fit.error)


def test_an_error_that_moves_with_the_weakest_directions_is_not_trusted(monkeypatch):
    import importlib

    module = importlib.import_module("pinnrl.analysis.error_fit")
    solve = module._solve

    def half_without_them(r, J, rcond):
        return solve(r, J, rcond) * (1.0 if rcond == 1e-10 else 0.5)

    pde, model = _trained("heat", 12)
    monkeypatch.setattr(module, "_solve", half_without_them)
    fit = error_fit(pde, model, **SMALL)
    assert fit.left < 0.1 and fit.moved == pytest.approx(0.5) and not fit.trusted


def test_the_rule_is_again_moved_and_jumps():
    """``trusted`` is the rule that passed its test (experiment D13, case 7); ``left`` is not in it."""
    pde, model = _trained("heat", 12)
    fit = error_fit(pde, model, **SMALL)
    assert fit.trusted and max(fit.again, fit.moved, fit.jumps) < 0.1
    # a tolerance under ``again`` refuses the same fit, whatever ``left`` is
    strict = error_fit(pde, model, tolerance=0.5 * fit.again, output_features=False, **SMALL)
    assert strict.again == pytest.approx(fit.again) and not strict.trusted


def test_a_model_with_kinks_is_not_trusted_on_a_second_order_equation():
    """Its residual by automatic differentiation is not the function's, however small ``left``."""
    torch.manual_seed(0)
    pde = from_catalog("heat")
    kinked = torch.nn.Sequential(
        torch.nn.Linear(2, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 1),
    ).double()
    fit = error_fit(pde, kinked, **SMALL)
    assert fit.jumps > 0.5 and not fit.trusted


def test_a_trusted_first_fit_is_kept():
    pde, model = _trained("heat", 12)
    fit = error_fit(pde, model, **SMALL)
    assert fit.trusted and not fit.output_features and fit.tried_output == {}


def test_the_network_and_the_problem_are_left_as_they_were():
    pde, model = _trained("heat", 6)
    pde._points_epoch = 7
    model.train()
    weights = [p.detach().clone() for p in model.parameters()]
    points = {key: value for key, value in pde._fixed_points.items()}
    assert points  # the training drew its boundary and initial points
    random = torch.get_rng_state()
    error_fit(pde, model, features=50, scales=(1.0,), n_points=200)
    assert model.training and all(p.requires_grad for p in model.parameters())
    for before, after in zip(weights, model.parameters(), strict=True):
        assert torch.equal(before, after)
    assert pde._points_epoch == 7 and pde._fixed_points.keys() == points.keys()
    assert all(pde._fixed_points[key] is value for key, value in points.items())
    assert torch.equal(torch.get_rng_state(), random)
    del pde._points_epoch
    error_fit(pde, model, features=50, scales=(1.0,), n_points=200)
    assert not hasattr(pde, "_points_epoch")


def test_the_problems_own_parameters_stay_fixed():
    pde, model = _trained(
        "heat", 6, trainable_parameters=["alpha"], parameter_initial_guesses={"alpha": 0.1}
    )
    before = pde.get_trainable_parameter_values()["alpha"]
    fit = error_fit(pde, model, features=50, scales=(1.0,), n_points=200)
    assert pde.get_trainable_parameter_values()["alpha"] == before
    assert fit.error.shape == (200, 1) and fit.points.shape == (200, 2)


def test_what_it_refuses():
    pde, model = _trained("heat", 2)
    with pytest.raises(ValueError, match="at least one feature"):
        error_fit(pde, model, features=0)
    with pytest.raises(ValueError, match="positive scales"):
        error_fit(pde, model, scales=())
    with pytest.raises(ValueError, match="positive scales"):
        error_fit(pde, model, scales=(1.0, 0.0))
