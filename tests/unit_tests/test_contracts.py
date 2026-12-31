"""Contracts of the extension points (roadmap T1).

One property per test, run on every entry of a registry. A new architecture is picked up
from ``pinnrl.config.ARCHITECTURES`` and has to meet the same contract without a line
changed here. Each property is one a user of a physics-informed network relies on.
"""

import copy
import io

import numpy as np
import pytest
import torch
import yaml

from pinnrl.config import ARCHITECTURES, DEFAULT_CONFIG_PATH, Config, ModelConfig
from pinnrl.neural_networks import PINNModel
from pinnrl.pdes.catalog import from_catalog

with open(DEFAULT_CONFIG_PATH) as _f:
    PACKAGED = yaml.safe_load(_f)["architectures"]

INPUTS, OUTPUTS = 3, 2  # two space coordinates and time; two fields


def _model(name: str, seed: int = 0, **options) -> PINNModel:
    """The architecture ``name`` with its packaged options, as ``pinnrl-train --arch`` builds it."""
    torch.manual_seed(seed)
    config = Config.__new__(Config)
    config.device = torch.device("cpu")
    config.model = ModelConfig.from_architecture(
        name, {**PACKAGED[name], **options}, input_dim=INPUTS, output_dim=OUTPUTS
    )
    return PINNModel(config, device=config.device)


def _points(n: int = 16, dtype=torch.float32) -> torch.Tensor:
    return torch.rand(n, INPUTS, generator=torch.Generator().manual_seed(1), dtype=dtype)


def test_every_architecture_has_packaged_options():
    assert set(ARCHITECTURES) == set(PACKAGED)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_the_output_has_one_column_per_field_and_is_finite(name):
    u = _model(name)(_points())
    assert u.shape == (16, OUTPUTS)
    assert torch.isfinite(u).all()


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_the_same_seed_builds_the_same_network(name):
    z = _points()
    torch.testing.assert_close(_model(name, seed=3)(z), _model(name, seed=3)(z), rtol=0, atol=0)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_second_derivatives_exist_and_are_not_zero(name):
    """A second-order equation needs ``u_xx`` of the function, not zero almost everywhere."""
    z = _points().requires_grad_(True)
    u = _model(name)(z)[:, 0]
    (first,) = torch.autograd.grad(u.sum(), z, create_graph=True)
    assert first.requires_grad, "the first derivative does not depend on the inputs"
    (second,) = torch.autograd.grad(first[:, 0].sum(), z)
    assert torch.isfinite(second).all()
    assert float(second[:, 0].abs().max()) > 0.0


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_the_slope_changes_by_the_integral_of_the_curvature(name):
    """Along a straight line, ``u'(1) - u'(0)`` is the integral of ``u''``.

    It fails for a network with kinks (ReLU): its second derivative by automatic
    differentiation leaves out the jumps of the first, so the residual of a second-order
    equation computed from it is not the residual of the function.
    """
    model = _model(name).double()
    gen = torch.Generator().manual_seed(2)
    a = torch.rand(6, INPUTS, generator=gen, dtype=torch.float64)
    b = torch.rand(6, INPUTS, generator=gen, dtype=torch.float64)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    panels = 64
    inner = (torch.arange(panels)[:, None] + (torch.tensor(nodes) + 1.0) / 2.0) / panels
    at = torch.cat([torch.tensor([0.0, 1.0]), inner.reshape(-1)]).to(torch.float64)
    weight = (torch.tensor(weights) / 2.0 / panels).repeat(panels)
    s = at.repeat(6, 1).requires_grad_(True)  # one copy of the abscissas per line
    z = a[:, None, :] + s[:, :, None] * (b - a)[:, None, :]
    u = model(z.reshape(-1, INPUTS))[:, 0]
    (slope,) = torch.autograd.grad(u.sum(), s, create_graph=True)
    (curvature,) = torch.autograd.grad(slope.sum(), s)
    slope = slope.detach()
    change = slope[:, 1] - slope[:, 0]
    integral = (curvature[:, 2:] * weight).sum(dim=1)
    size = change.abs() + (curvature[:, 2:].abs() * weight).sum(dim=1)
    share = float((change - integral).abs().sum() / size.sum())
    assert share < 0.01, f"{share:.2f} of the slope's change is not in the second derivative"


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_saved_weights_reload_to_the_same_function(name):
    model = _model(name, seed=0)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    other = _model(name, seed=1)  # other weights until it loads
    other.load_state_dict(torch.load(io.BytesIO(buffer.getvalue())))
    z = _points()
    torch.testing.assert_close(other(z), model(z), rtol=0, atol=0)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_a_copy_is_the_same_function_with_its_own_weights(name):
    model = _model(name)
    twin = copy.deepcopy(model)
    z = _points()
    before = model(z).detach().clone()
    torch.testing.assert_close(twin(z), before, rtol=0, atol=0)
    with torch.no_grad():
        for weight in twin.parameters():
            weight.add_(0.1)
    torch.testing.assert_close(model(z), before, rtol=0, atol=0)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_double_precision_is_kept(name):
    model = _model(name).double()
    assert model(_points(dtype=torch.float64)).dtype == torch.float64
    assert model(_points()).dtype == torch.float64  # the network's precision, not the points'


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_scaled_inputs_and_outputs_are_the_documented_maps(name):
    """``input_bounds`` sends the domain to [-1, 1]; the output is ``offset + scale * net``."""
    bounds = [[0.0, 2.0], [-1.0, 3.0], [0.0, 10.0]]
    offset, scale = [300.0, 0.0], [20.0, 0.5]
    plain = _model(name, seed=5)
    scaled = _model(name, seed=5, input_bounds=bounds, output_offset=offset, output_scale=scale)
    b = torch.tensor(bounds)
    z = b[:, 0] + (b[:, 1] - b[:, 0]) * _points()
    inside = 2.0 * (z - b[:, 0]) / (b[:, 1] - b[:, 0]) - 1.0
    want = torch.tensor(offset) + torch.tensor(scale) * plain(inside)
    torch.testing.assert_close(scaled(z), want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", ARCHITECTURES)
def test_periodic_inputs_make_the_output_and_its_slope_periodic(name):
    model = _model(name, periodic=[[0, 0.0, 2.0]]).double()
    z = _points(dtype=torch.float64)
    faces = []
    for value in (0.0, 2.0):
        face = z.clone()
        face[:, 0] = value
        face.requires_grad_(True)
        u = model(face)
        (slope,) = torch.autograd.grad(u.sum(), face)
        faces.append((u.detach(), slope))
    for lo, hi in zip(*faces, strict=True):
        torch.testing.assert_close(lo, hi, rtol=0, atol=1e-9)


#: Open defect, on the roadmap (first hour, item 11): at the packaged Adam rate of 5e-3 the
#: loss of SIREN overshoots in the first steps and is not back after twelve (it goes to 1e24
#: and stays). D16 found no rate for it under its rule, so it keeps 5e-3; Fourier features
#: start at 2e-4 since D16 (``adam_learning_rate:`` in config.yaml). The mark is strict: it
#: has to go when SIREN's default is fixed.
OVERSHOOTS = pytest.mark.xfail(strict=True, reason="the packaged Adam rate is too high for it")


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=OVERSHOOTS) if n == "siren" else n for n in ARCHITECTURES],
)
def test_it_trains_on_a_catalog_problem(name):
    """The user's path: ``build_trainer(name)`` and a few steps give a finite, lower loss."""
    torch.manual_seed(0)
    pde = from_catalog("heat")
    trainer = pde.build_trainer(
        name,
        num_collocation_points=64,
        batch_size=64,
        num_boundary_points=16,
        num_initial_points=16,
        early_stopping={"enabled": False},
    )
    out = trainer.train_steps(num_steps=12)
    losses = torch.tensor(out["loss"])
    assert torch.isfinite(losses).all()
    assert float(losses[-3:].min()) < float(losses[0])


def test_a_kinked_activation_on_a_second_order_equation_is_reported():
    """ReLU passes no contract above for ``u_xx``; the trainer says so where it matters."""
    import warnings

    from pinnrl import CustomPDE

    def build(equation):
        pde = CustomPDE(
            equation,
            domain={"x": (0.0, 1.0), "t": (0.0, 1.0)},
            initial_condition="sin(2*pi*x)",
            boundary_conditions={"periodic": {}},
        )
        return pde.build_trainer("feedforward", model={"hidden_dims": [6, 6], "activation": "relu"})

    with pytest.warns(UserWarning, match="piecewise-linear"):
        build("u_t - 0.1*u_xx")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # first order: the first derivative is the function's
        build("u_t + u_x")
