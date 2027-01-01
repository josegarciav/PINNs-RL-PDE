"""A network exported to C gives what PyTorch gives (``pinnrl.export``, roadmap: inference outside Python).

Properties a user relies on:

- The exported function's values and first derivatives equal PyTorch's in double precision,
  for every activation, with and without layer normalization, with scaled and periodic inputs
  and scaled outputs, and for a process unit's network form. So do its second derivatives,
  which an equation's residual needs (``u_xx``).
- In single precision they equal the float32 network's to float32's rounding, and the file does
  no arithmetic in double.
- The file compiles as strict C99 without a warning, with ``<math.h>`` alone.
- What cannot be exported is refused with a message, not written wrong.
"""

from __future__ import annotations

import copy
import subprocess
import warnings

import numpy as np
import pytest
import torch

from pinnrl import export
from pinnrl.pdes import CustomPDE

pytestmark = pytest.mark.skipif(export._c_compiler() is None, reason="no C compiler")

STRICT = ("-std=c99", "-pedantic", "-Wall", "-Wextra", "-Wdouble-promotion", "-Werror", "-O1")
DOMAIN = {"x": (0.0, 2.0), "t": (0.0, 1.0)}


def _problem() -> CustomPDE:
    return CustomPDE(
        "u_t - 0.1*u_xx",
        domain=DOMAIN,
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )


def _model(architecture="feedforward", normalize=False, conditions=None, problem=None, **options):
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        extra = {} if conditions is None else {"conditions": conditions}
        trainer = (problem or _problem()).build_trainer(
            architecture,
            optimizer="adam",
            normalize=normalize,
            model={"hidden_dims": [12, 10], **options},
            **extra,
        )
    return trainer.model


def _build(model, tmp_path, name="net", **names):
    source = export.write_c(model, tmp_path / f"{name}.c", **names)
    library = tmp_path / f"{name}.so"
    command = [export._c_compiler(), *STRICT, "-shared", "-fPIC", str(source), "-o", str(library), "-lm"]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr  # strict C99, no warning
    return export.CNetwork(library), source


def _torch(model, x: torch.Tensor, dtype=torch.float64):
    """PyTorch's values and first derivatives in ``dtype``, ``(N, m)`` and ``(N, m, n)``."""
    copied = copy.deepcopy(model).to(dtype)
    copied.native_values = False
    points = x.detach().to(dtype).clone().requires_grad_(True)
    u = copied(points)
    du = torch.stack(
        [
            torch.autograd.grad(u[:, i].sum(), points, retain_graph=True)[0]
            for i in range(u.shape[1])
        ],  # fmt: skip
        dim=1,
    )
    return u.detach().numpy(), du.numpy()


def _torch2(model, x: torch.Tensor, dtype=torch.float64):
    """PyTorch's values, first and second derivatives: ``(N, m)``, ``(N, m, n)``, ``(N, m, n, n)``."""
    copied = copy.deepcopy(model).to(dtype)
    copied.native_values = False
    points = x.detach().to(dtype).clone().requires_grad_(True)
    u = copied(points)
    first, second = [], []
    for i in range(u.shape[1]):
        g = torch.autograd.grad(u[:, i].sum(), points, create_graph=True)[0]
        first.append(g.detach())
        rows = [
            torch.autograd.grad(g[:, j].sum(), points, retain_graph=True)[0]
            for j in range(points.shape[1])
        ]  # fmt: skip
        second.append(torch.stack(rows, dim=1))
    return u.detach().numpy(), torch.stack(first, 1).numpy(), torch.stack(second, 1).numpy()


def _agree2(model, net, x, tol=1e-12, dtype=torch.float64):
    u, du, d2u = _torch2(model, x, dtype)
    got_u, got_du, got_d2u = net(x.numpy(), derivatives=2)
    assert got_d2u.dtype == d2u.dtype and got_d2u.shape == d2u.shape
    np.testing.assert_array_equal(got_d2u, np.swapaxes(got_d2u, 2, 3))  # symmetric, exactly
    for got, want in ((got_u, u), (got_du, du), (got_d2u, d2u)):
        assert np.abs(got - want).max() <= tol * max(np.abs(want).max(), 1.0)
    return np.abs(got_d2u - d2u).max() / max(np.abs(d2u).max(), 1.0)


def _points(n=64, columns=2):
    torch.manual_seed(1)
    span = torch.tensor([2.0, 1.0, 1.0][:columns], dtype=torch.float64)
    return (
        torch.rand(n, columns, dtype=torch.float64) * 1.2 * span - 0.1 * span
    )  # past the edges too


def _agree(model, net, x, tol=1e-12, dtype=torch.float64):
    u, du = _torch(model, x, dtype)
    got_u, got_du = net(x.numpy(), derivatives=True)
    assert got_u.dtype == got_du.dtype == u.dtype
    assert got_u.shape == u.shape and got_du.shape == du.shape
    assert np.abs(got_u - u).max() <= tol * max(np.abs(u).max(), 1.0)
    assert np.abs(got_du - du).max() <= tol * max(np.abs(du).max(), 1.0)


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("activation", ["tanh", "gelu", "relu", "sigmoid", "leaky_relu"])
def test_values_and_derivatives_equal_pytorch(activation, layer_norm, tmp_path):
    model = _model(
        normalize=True, activation=activation, layer_norm=layer_norm, periodic=[[0, 0.0, 2.0]]
    )
    with torch.no_grad():  # outputs off the identity, so their scaling is exercised
        model._out_scale.mul_(3.0)
        model._out_offset.add_(0.5)
    net, _ = _build(model, tmp_path)
    _agree(model, net, _points())


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("activation", ["tanh", "gelu", "relu", "sigmoid", "leaky_relu"])
def test_single_precision_equals_the_float32_network(activation, layer_norm, tmp_path):
    model = _model(
        normalize=True, activation=activation, layer_norm=layer_norm, periodic=[[0, 0.0, 2.0]]
    )
    net, source = _build(model, tmp_path, precision="single")  # -Wdouble-promotion: no double
    assert "double" not in source.read_text().split("*/", 1)[1]
    _agree(model, net, _points(), tol=1e-5, dtype=torch.float32)


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("activation", ["tanh", "gelu", "relu", "sigmoid", "leaky_relu"])
def test_second_derivatives_equal_pytorch(activation, layer_norm, tmp_path):
    model = _model(
        normalize=True, activation=activation, layer_norm=layer_norm, periodic=[[0, 0.0, 2.0]]
    )
    with torch.no_grad():
        model._out_scale.mul_(3.0)
        model._out_offset.add_(0.5)
    net, _ = _build(model, tmp_path)
    _agree2(model, net, _points())


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("activation", ["tanh", "gelu", "relu", "sigmoid", "leaky_relu"])
def test_second_derivatives_in_single_precision(activation, layer_norm, tmp_path):
    model = _model(
        normalize=True, activation=activation, layer_norm=layer_norm, periodic=[[0, 0.0, 2.0]]
    )
    net, _ = _build(model, tmp_path, precision="single")
    _agree2(model, net, _points(), tol=1e-5, dtype=torch.float32)


def test_second_derivatives_of_siren_and_of_gelus_tanh_form(tmp_path):
    siren, _ = _build(_model("siren"), tmp_path, "siren")
    _agree2(_model("siren"), siren, _points(), tol=1e-11)
    model = _model(activation="gelu", layer_norm=True)
    for layer in model.model.layers:
        if isinstance(layer, torch.nn.GELU):
            layer.approximate = "tanh"
    net, _ = _build(model, tmp_path, "gelu_tanh")
    _agree2(model, net, _points())


def test_second_derivatives_in_three_inputs(tmp_path):
    problem = CustomPDE(
        "u_t - 0.1*(u_xx + u_yy)",
        domain={"x": (0.0, 2.0), "y": (0.0, 1.0), "t": (0.0, 1.0)},
        initial_condition="sin(pi*x)*sin(pi*y)",
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )
    model = _model(problem=problem, normalize=True, layer_norm=True, periodic=[[1, 0.0, 1.0]])
    net, _ = _build(model, tmp_path)
    assert net.inputs == 3  # six pairs (j, k), j <= k, written to nine places
    _agree2(model, net, _points(columns=3))


def test_second_derivatives_of_a_process_units_outputs(tmp_path):
    from pinnrl.process import FallingFilmEvaporator

    pde = FallingFilmEvaporator().custom_pde(60.0)
    model = _model(problem=pde, activation="tanh")
    net, _ = _build(model, tmp_path, "evaporator")
    assert net.outputs == len(pde.fields) > 1
    lo, hi = (float(v) for v in pde.domain[0])
    t0, t1 = (float(v) for v in pde.time_domain)
    torch.manual_seed(2)
    x = torch.rand(32, 2, dtype=torch.float64) * torch.tensor([hi - lo, t1 - t0]) + torch.tensor([lo, t0])  # fmt: skip
    _agree2(model, net, x)


def test_the_second_order_function_gives_the_first_orders_numbers(tmp_path):
    model = _model(normalize=True, layer_norm=True, activation="gelu")
    net, _ = _build(model, tmp_path)
    x = _points(16).numpy()
    u, du = net(x, derivatives=True)
    u2, du2, _ = net(x, derivatives=2)
    np.testing.assert_allclose(u2, u, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(du2, du, rtol=1e-14, atol=1e-15)
    one = net(x[3], derivatives=2)
    assert [a.shape for a in one] == [(1,), (1, 2), (1, 2, 2)]
    with pytest.raises(ValueError, match="0, 1 or 2"):
        net(x, derivatives=3)


def test_a_network_without_scaling(tmp_path):
    model = _model(activation="tanh")
    assert not model.scaled and model.periodic is None
    net, _ = _build(model, tmp_path)
    _agree(model, net, _points())


def test_siren(tmp_path):
    model = _model("siren")
    net, _ = _build(model, tmp_path)
    _agree(model, net, _points(), tol=1e-11)  # omega_0 = 30 makes the slopes large


def test_gelu_with_its_tanh_form(tmp_path):
    model = _model(activation="gelu")
    for layer in model.model.layers:
        if isinstance(layer, torch.nn.GELU):
            layer.approximate = "tanh"
    net, _ = _build(model, tmp_path)
    _agree(model, net, _points())


def test_values_alone_and_one_point(tmp_path):
    model = _model(normalize=True, layer_norm=True)
    net, _ = _build(model, tmp_path)
    x = _points(8).numpy()
    u, _ = net(x, derivatives=True)
    np.testing.assert_array_equal(net(x), u)  # the same numbers without the derivatives
    np.testing.assert_array_equal(net(x[3]), u[3])
    assert net.inputs == 2 and net.outputs == 1


def test_a_process_units_network_form(tmp_path):
    from pinnrl.process import FallingFilmEvaporator

    pde = FallingFilmEvaporator().custom_pde(60.0)
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer = pde.build_trainer(
            "feedforward", optimizer="adam", model={"hidden_dims": [16, 16]}, learning_rate=1e-3
        )
        trainer.train_steps(num_steps=5)
    model = trainer.model
    assert model.scaled  # the evaporator's form is scaled by default (D17)
    net, source = _build(model, tmp_path, "evaporator", inputs=("z", "t"), outputs=pde.fields)
    lo, hi = (float(v) for v in pde.domain[0])
    t0, t1 = (float(v) for v in pde.time_domain)
    torch.manual_seed(2)
    x = torch.rand(64, 2, dtype=torch.float64) * torch.tensor([hi - lo, t1 - t0]) + torch.tensor([lo, t0])  # fmt: skip
    _agree(model, net, x)
    assert f"Outputs u ({len(pde.fields)}): {', '.join(pde.fields)}" in source.read_text()


def test_the_file_needs_math_h_alone(tmp_path):
    _, source = _build(_model(normalize=True), tmp_path)
    includes = [line for line in source.read_text().splitlines() if line.startswith("#include")]
    assert includes == ["#include <math.h>", "#include <stddef.h>"]


@pytest.mark.parametrize("architecture", ["fourier", "resnet"])
def test_other_architectures_are_refused(architecture):
    with pytest.raises(ValueError) as refused:
        export.c_source(_model(architecture))
    message = str(refused.value)
    assert f"this {architecture!r} network is not one" in message  # names what the user built
    assert "tanh, sin, sigmoid, relu, leaky_relu, gelu between them" in message  # and what works
    assert "(feedforward and siren networks)" in message


def test_built_in_conditions_are_refused():
    with pytest.raises(ValueError, match="conditions='loss'"):
        export.c_source(_model(conditions="built_in"))


def test_a_precision_that_is_neither_is_refused():
    with pytest.raises(ValueError, match="'double' or 'single'"):
        export.c_source(_model(), precision="half")


def test_a_name_that_is_not_a_c_identifier_is_refused():
    with pytest.raises(ValueError, match="C identifier"):
        export.c_source(_model(), "my-net")


def test_compile_c_reports_the_compilers_message(tmp_path):
    bad = tmp_path / "bad.c"
    bad.write_text("this is not C\n")
    with pytest.raises(RuntimeError, match="failed"):
        export.compile_c(bad)


def test_compile_c_builds_what_write_c_wrote(tmp_path):
    model = _model(normalize=True)
    library = export.compile_c(export.write_c(model, tmp_path / "twin.c"))
    _agree(model, export.CNetwork(library), _points())
