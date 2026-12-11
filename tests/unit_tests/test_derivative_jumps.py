"""Whether a model has the derivatives its equation uses (pinnrl.analysis._jumps)."""

import pytest
import torch

from pinnrl.analysis import error_fit, error_map
from pinnrl.analysis._jumps import _highest, derivative_jumps
from pinnrl.pdes.catalog import from_catalog
from pinnrl.training.least_squares import Linearization


def _network(activation, inputs=2, dtype=torch.float64, seed=0):
    torch.manual_seed(seed)
    layers = [torch.nn.Linear(inputs, 24), activation(), torch.nn.Linear(24, 24), activation()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(24, 1)).to(dtype)


def _jumps(key, model):
    pde = from_catalog(key)
    lin = Linearization(pde, model)
    x, t = pde.generate_collocation_points(32)
    lin._find_structure(x, t)
    used = {alpha for alphas in lin._structure.values() for alpha in alphas}
    box = [*[(float(a), float(b)) for a, b in pde.domain], tuple(float(v) for v in pde.time_domain)]
    return derivative_jumps(lin, box, used)


def test_the_highest_derivatives_of_a_set():
    assert _highest({(0, 0), (1, 0), (2, 0), (0, 1)}) == [(0, 1), (2, 0)]  # Burgers
    assert _highest({(0, 0), (2, 0), (0, 2)}) == [(0, 2), (2, 0)]  # the wave equation
    assert _highest({(0, 0), (1, 1), (1, 0)}) == [(1, 1)]
    assert _highest({(0, 0)}) == []  # a loss on values alone: nothing to check


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("activation", [torch.nn.Tanh, torch.nn.GELU, torch.nn.Softplus])
def test_a_smooth_network_has_none(activation, dtype):
    assert _jumps("heat", _network(activation, dtype=dtype)) < 1e-3


@pytest.mark.parametrize("activation", [torch.nn.ReLU, torch.nn.LeakyReLU, torch.nn.Hardtanh])
def test_a_network_with_kinks_in_an_equation_of_second_order(activation):
    assert _jumps("heat", _network(activation)) > 0.5


def test_kinks_do_not_matter_to_an_equation_of_first_order():
    # u_t + c u_x: the residual of a piecewise-linear function is right almost everywhere.
    assert _jumps("convection", _network(torch.nn.ReLU)) < 0.05


def test_a_once_differentiable_network_passes_at_second_order():
    # ELU: u_x is continuous and u_xx jumps, so u_x is still the integral of u_xx.
    assert _jumps("heat", _network(torch.nn.ELU)) < 0.05


def test_a_thin_smooth_front_is_not_taken_for_a_kink():
    class Front(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.width = torch.nn.Parameter(torch.tensor(0.004, dtype=torch.float64))

        def forward(self, z):
            return torch.tanh((z[:, :1] - 0.5 - 0.1 * z[:, 1:]) / self.width)

    assert _jumps("heat", Front()) < 0.05  # 1/250 of the box: resolved on the finest nodes


def test_both_measurements_report_it():
    pde = from_catalog("heat")
    smooth, kinked = _network(torch.nn.Tanh), _network(torch.nn.ReLU)
    options = dict(features=60, n_points=300, output_features=False)
    assert error_fit(pde, smooth, **options).jumps < 1e-3
    assert error_fit(pde, kinked, **options).jumps > 0.5
    assert error_map(pde, smooth, n=16).jumps < 1e-3
    assert error_map(pde, kinked, n=16).jumps > 0.5
