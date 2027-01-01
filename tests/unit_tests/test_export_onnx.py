"""A network exported to ONNX gives what PyTorch gives (``pinnrl.export.write_onnx``).

Properties a user relies on:

- The graph's arithmetic (the module :class:`~pinnrl.export._Jets`) gives PyTorch's values and
  first and second derivatives, for every activation, with and without layer normalization,
  with scaled and periodic inputs and scaled outputs.
- The ``.onnx`` file, run by ONNX Runtime, gives the same numbers: to double precision's
  rounding in double, to float32's in single; for any number of points.
- What cannot be exported is refused with a message: the C file's refusals, and ``gelu`` in
  double precision, which ONNX Runtime cannot run.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from pinnrl import export

from .test_export import _model, _points, _torch2

ACTIVATIONS = ["tanh", "gelu", "relu", "sigmoid", "leaky_relu"]


def _scaled(activation, layer_norm=True):
    model = _model(
        normalize=True, activation=activation, layer_norm=layer_norm, periodic=[[0, 0.0, 2.0]]
    )
    with torch.no_grad():  # outputs off the identity, so their scaling is exercised
        model._out_scale.mul_(3.0)
        model._out_offset.add_(0.5)
    return model


def _close(got, want, tol):
    for g, w in zip(got, want, strict=True):
        assert g.shape == w.shape
        assert np.abs(np.asarray(g) - w).max() <= tol * max(np.abs(w).max(), 1.0)


@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_the_graphs_arithmetic_equals_pytorch(activation, layer_norm):
    model = _scaled(activation, layer_norm)
    x = _points()
    want = _torch2(model, x)
    got = [t.numpy() for t in export._Jets(model, 2, torch.float64)(x)]
    _close(got, want, 1e-12)
    for order in (0, 1):  # the lower orders give the same first outputs
        _close([t.numpy() for t in export._Jets(model, order, torch.float64)(x)], want[: order + 1], 1e-12)  # fmt: skip


def _session(model, tmp_path, **options):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    version = tuple(int(part) for part in ort.__version__.split(".")[:2])
    if options.get("precision") == "double" and version < (1, 29):
        pytest.skip(
            f"ONNX Runtime {ort.__version__} has no double Cos (1.29 and later run the file)"
        )
    path = export.write_onnx(model, tmp_path / "net.onnx", **options)
    return ort.InferenceSession(str(path))


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_the_file_in_single_precision(activation, tmp_path):
    model = _scaled(activation)
    session = _session(model, tmp_path, derivatives=2)
    x = _points()
    got = session.run(None, {"x": x.numpy().astype(np.float32)})
    assert [o.dtype for o in got] == [np.float32] * 3
    _close(got, _torch2(model, x, torch.float32), 1e-5)


@pytest.mark.parametrize("activation", [a for a in ACTIVATIONS if a != "gelu"])
def test_the_file_in_double_precision(activation, tmp_path):
    model = _scaled(activation)
    session = _session(model, tmp_path, derivatives=2, precision="double")
    x = _points()
    _close(session.run(None, {"x": x.numpy()}), _torch2(model, x), 1e-12)


def test_siren_and_gelus_tanh_form_in_double_precision(tmp_path):
    siren = _model("siren")
    x = _points()
    _close(_session(siren, tmp_path, derivatives=2, precision="double").run(None, {"x": x.numpy()}), _torch2(siren, x), 1e-11)  # fmt: skip
    model = _scaled("gelu")
    for layer in model.model.layers:
        if isinstance(layer, torch.nn.GELU):
            layer.approximate = "tanh"
    (tmp_path / "tanh").mkdir()
    session = _session(model, tmp_path / "tanh", derivatives=2, precision="double")
    _close(session.run(None, {"x": x.numpy()}), _torch2(model, x), 1e-12)


def test_the_outputs_are_named_and_the_number_of_points_is_free(tmp_path):
    model = _scaled("tanh")
    for order, names in ((0, ["u"]), (1, ["u", "du"]), (2, ["u", "du", "d2u"])):
        folder = tmp_path / str(order)
        folder.mkdir()
        session = _session(model, folder, derivatives=order)
        assert [o.name for o in session.get_outputs()] == names
        assert [i.name for i in session.get_inputs()] == ["x"]
        for count in (1, 5, 64):
            x = _points(count)
            got = session.run(None, {"x": x.numpy().astype(np.float32)})
            assert got[0].shape == (count, 1)
            _close(got, _torch2(model, x, torch.float32)[: order + 1], 1e-5)


def test_a_process_units_outputs(tmp_path):
    from pinnrl.process import FallingFilmEvaporator

    pde = FallingFilmEvaporator().custom_pde(60.0)
    model = _model(problem=pde, activation="tanh")
    session = _session(model, tmp_path, derivatives=1, precision="double")
    lo, hi = (float(v) for v in pde.domain[0])
    t0, t1 = (float(v) for v in pde.time_domain)
    torch.manual_seed(2)
    x = torch.rand(32, 2, dtype=torch.float64) * torch.tensor([hi - lo, t1 - t0]) + torch.tensor([lo, t0])  # fmt: skip
    got = session.run(None, {"x": x.numpy()})
    assert got[0].shape == (32, len(pde.fields))
    _close(got, _torch2(model, x)[:2], 1e-12)


def test_what_the_c_file_refuses_is_refused():
    pytest.importorskip("onnxscript")
    with pytest.raises(ValueError, match="this 'fourier' network is not one"):
        export.write_onnx(_model("fourier"), "never.onnx")
    with pytest.raises(ValueError, match="conditions='loss'"):
        export.write_onnx(_model(conditions="built_in"), "never.onnx")


def test_gelu_in_double_precision_is_refused_with_the_ways_round_it():
    pytest.importorskip("onnxscript")
    with pytest.raises(ValueError) as refused:
        export.write_onnx(_scaled("gelu"), "never.onnx", precision="double")
    message = str(refused.value)
    assert "ONNX Runtime does not implement" in message
    assert "precision='single'" in message and "tanh form" in message and "write_c" in message


def test_the_orders_and_precisions_that_are_neither_are_refused():
    with pytest.raises(ValueError, match="0, 1 or 2"):
        export.write_onnx(_model(), "never.onnx", derivatives=3)
    with pytest.raises(ValueError, match="'double' or 'single'"):
        export.write_onnx(_model(), "never.onnx", precision="half")


def test_without_the_extra_the_message_says_what_to_install(monkeypatch):
    for name in ("onnx", "onnxscript"):  # importing either raises ImportError
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"\(onnx is missing\): pip install 'pinnrl\[onnx\]'"):
        export.write_onnx(_model(), "never.onnx")
