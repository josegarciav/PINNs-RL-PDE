"""A trained network as one C file, for inference outside Python.

    u = offset + scale * N(embed(z)),    z = 2 (x - lo) / (hi - lo) - 1

- ``x``: the inputs (space, then time), ``u``: the outputs (the fields).
- ``z``: the inputs mapped to [-1, 1] when the network was built with ``input_bounds``
  (``normalize=True``); ``x`` itself otherwise.
- ``embed``: with ``periodic`` inputs, each periodic column becomes the cosine and the sine of
  its angle; otherwise nothing.
- ``N``: the network, a stack of ``Linear`` layers with an activation between them (``tanh``,
  ``sin`` of SIREN, ``sigmoid``, ``relu``, ``leaky_relu``, ``gelu``), with or without layer
  normalization.
- ``offset``, ``scale``: the outputs' physical scale (``output_scale``, ``output_offset``).

:func:`write_c` writes that function with its weights as one C99 source that needs only
``<math.h>``: the values and, on request, the first derivatives ``du_i/dx_j``, in double
precision (``precision="single"`` for ``float``). :func:`compile_c` builds it into a shared library and :class:`CNetwork` calls the
library from Python, which is how the tests check it against PyTorch.

Not exported: initial and side data built into the output (``conditions="built_in"``,
``u = g + d N``), whose ``g`` and ``d`` are Python functions of the problem; and the other
architectures (Fourier features, ResNet, attention, autoencoder, FNO). Both raise.
"""

from __future__ import annotations

import ctypes
import math
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["CNetwork", "c_source", "compile_c", "write_c"]

_ACTIVATIONS = ("tanh", "sin", "sigmoid", "relu", "leaky_relu", "gelu", "gelu_tanh")


def _pinn_model(model: Any):
    """The ``PINNModel`` in ``model``: the model itself, or a trainer's ``.model``."""
    from pinnrl.neural_networks import PINNModel

    if not isinstance(model, PINNModel) and isinstance(getattr(model, "model", None), PINNModel):
        model = model.model
    if not isinstance(model, PINNModel):
        raise TypeError(
            f"export takes a PINNModel or a trainer that holds one; got {type(model).__name__}"
        )
    return model


def _operations(model) -> list[tuple]:
    """The network ``N`` as a list of operations, each ``(kind, ...)`` in double precision."""
    from pinnrl.neural_networks.feedforward import FeedForwardNetwork
    from pinnrl.neural_networks.siren import SIREN, SIRENLayer

    inner = model.model
    # by class: another network may hold a layer stack and transform its inputs before it
    if type(inner) not in (FeedForwardNetwork, SIREN):
        raise ValueError(_unsupported(model, f"it is a {type(inner).__name__}"))
    layers = inner.layers

    def array(t: torch.Tensor) -> np.ndarray:
        return t.detach().to("cpu", torch.float64).numpy()

    ops: list[tuple] = []
    for layer in layers:
        if isinstance(layer, torch.nn.Identity | torch.nn.Dropout):
            continue  # dropout does nothing at inference
        if isinstance(layer, torch.nn.Linear):
            bias = array(layer.bias) if layer.bias is not None else np.zeros(layer.out_features)
            ops.append(("linear", array(layer.weight), bias))
        elif isinstance(layer, SIRENLayer):
            linear = layer.linear
            bias = array(linear.bias) if linear.bias is not None else np.zeros(linear.out_features)
            ops.append(("linear", layer.omega_0 * array(linear.weight), layer.omega_0 * bias))
            ops.append(("activation", "sin", 0.0))
        elif isinstance(layer, torch.nn.LayerNorm) and len(layer.normalized_shape) == 1:
            width = int(layer.normalized_shape[0])
            gamma = array(layer.weight) if layer.weight is not None else np.ones(width)
            beta = array(layer.bias) if layer.bias is not None else np.zeros(width)
            ops.append(("norm", gamma, beta, float(layer.eps)))
        elif isinstance(layer, torch.nn.Tanh):
            ops.append(("activation", "tanh", 0.0))
        elif isinstance(layer, torch.nn.Sigmoid):
            ops.append(("activation", "sigmoid", 0.0))
        elif isinstance(layer, torch.nn.ReLU):
            ops.append(("activation", "relu", 0.0))
        elif isinstance(layer, torch.nn.LeakyReLU):
            ops.append(("activation", "leaky_relu", float(layer.negative_slope)))
        elif isinstance(layer, torch.nn.GELU):
            kind = "gelu_tanh" if layer.approximate == "tanh" else "gelu"
            ops.append(("activation", kind, 0.0))
        else:
            raise ValueError(_unsupported(model, f"it has a {type(layer).__name__} layer"))
    if not ops or ops[0][0] != "linear" or ops[-1][0] != "linear":
        raise ValueError(_unsupported(model, "it does not begin and end on a Linear layer"))
    for op in ops:
        if not all(np.isfinite(a).all() for a in op[1:] if isinstance(a, np.ndarray)):
            raise ValueError("export: the network has weights that are not finite")
    return ops


def _unsupported(model, why: str) -> str:
    return (
        f"export writes a stack of Linear layers with {', '.join(_ACTIVATIONS[:6])} between "
        f"them, with or without layer normalization (feedforward and siren networks); this "
        f"{getattr(model, 'architecture', type(model.model).__name__)!r} network is not one: {why}"
    )


def _numbers(values: np.ndarray) -> str:
    """``values`` as C double literals, eight to a line, each exact (``repr`` round-trips)."""
    flat = [repr(float(v)) for v in np.asarray(values, dtype=np.float64).ravel()]
    lines = [", ".join(flat[i : i + 8]) for i in range(0, len(flat), 8)]
    return "\n    " + ",\n    ".join(lines) + "\n"


def _activation_code(kind: str, slope: float) -> tuple[str, str]:
    """C for ``v = f(a)`` and ``s = f'(a)``, with ``a`` the input and ``v`` the value."""
    if kind == "tanh":
        return "v = tanh(a);", "s = 1.0 - v * v;"
    if kind == "sin":
        return "v = sin(a);", "s = cos(a);"
    if kind == "sigmoid":
        return "v = 1.0 / (1.0 + exp(-a));", "s = v * (1.0 - v);"
    if kind == "relu":
        return "v = a > 0.0 ? a : 0.0;", "s = a > 0.0 ? 1.0 : 0.0;"
    if kind == "leaky_relu":
        return f"v = a > 0.0 ? a : {slope!r} * a;", f"s = a > 0.0 ? 1.0 : {slope!r};"
    if kind == "gelu":  # 0.5 a (1 + erf(a / sqrt 2)), its slope Phi(a) + a phi(a)
        return (
            "v = 0.5 * a * (1.0 + erf(a * 0.7071067811865476));",
            "s = 0.5 * (1.0 + erf(a * 0.7071067811865476)) + a * exp(-0.5 * a * a) * 0.3989422804014327;",
        )
    if kind == "gelu_tanh":  # 0.5 a (1 + tanh(c (a + 0.044715 a^3))), c = sqrt(2 / pi)
        return (
            "t = tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)); v = 0.5 * a * (1.0 + t);",
            "s = 0.5 * (1.0 + t) + 0.5 * a * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * a * a);",
        )
    raise ValueError(kind)


_LITERAL = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")
_MATH = re.compile(r"\b(tanh|sin|cos|exp|erf|sqrt)\(")


def _single(code: str) -> str:
    """The double-precision ``code`` in ``float``: its type, its literals and its math calls.

    Each literal is the exact value of a float32 weight or a constant; read as ``float`` it is
    that weight, or the nearest ``float`` to the constant.
    """
    code = re.sub(r"\bdouble\b", "float", code)
    code = _MATH.sub(r"\1f(", code)
    return _LITERAL.sub(r"\1f", code)


def c_source(
    model: Any,
    name: str = "pinnrl_net",
    *,
    inputs: Sequence[str] | None = None,
    outputs: Sequence[str] | None = None,
    precision: str = "double",
) -> str:
    """The C99 source of ``model``'s function ``u = f(x)`` and its first derivatives.

    The file defines, with ``n`` inputs and ``m`` outputs:

    - ``void <name>(const double *x, double *u, double *du)``: one point. ``x`` holds ``n``
      values, ``u`` receives ``m``; ``du`` is ``NULL`` or receives ``m * n`` values,
      ``du[i * n + j] = du_i / dx_j``.
    - ``void <name>_batch(size_t count, const double *x, double *u, double *du)``: ``count``
      points, row after row, the same layout per point.
    - ``const int <name>_inputs``, ``<name>_outputs``, ``<name>_real_bytes`` (8, or 4 in single
      precision), and the macros ``<NAME>_INPUTS``, ``<NAME>_OUTPUTS``.

    The function is reentrant (its buffers are on the stack) and needs only ``<math.h>``. With
    ``precision="single"`` every ``double`` above is ``float``, and no arithmetic is done in
    double (the file compiles with ``-Wdouble-promotion``).

    Args:
        model: A ``PINNModel``, or a trainer that holds one.
        name: The C name of the function, a C identifier.
        inputs: Names of the input columns, for the file's comment (``x``, ``t``, ...).
        outputs: Names of the outputs, for the file's comment (the fields).
        precision: ``"double"`` or ``"single"``.

    Raises:
        ValueError: The network is not a stack this module writes, or its output has built-in
            initial or side data; ``name`` is not a C identifier; ``precision`` is neither.
    """
    from pinnrl import __version__

    model = _pinn_model(model)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"export: name must be a C identifier; got {name!r}")
    if precision not in ("double", "single"):
        raise ValueError(f"export: precision is 'double' or 'single'; got {precision!r}")
    built = getattr(model, "built_in", None) or {}
    if model.conditions is not None and (built.get("initial") or any(built.get("sides") or ())):
        raise ValueError(
            "export: this network's output has initial or side data built in "
            "(conditions='built_in', u = g + d N); g and d are Python functions of the "
            "problem and are not exported. Train with conditions='loss' to export it"
        )
    ops = _operations(model)
    periodic = getattr(model, "periodic", None)
    columns = [int(r[0]) for r in periodic] if periodic else []
    first = int(ops[0][1].shape[1])  # the inner network's inputs
    n_in = first - len(columns)  # each periodic column enters as two, its cosine and its sine
    kept = [c for c in range(n_in) if c not in columns]
    n_out = int(ops[-1][1].shape[0])
    if inputs is not None and len(inputs) != n_in:
        raise ValueError(f"export: {len(inputs)} input names for {n_in} inputs")
    if outputs is not None and len(outputs) != n_out:
        raise ValueError(f"export: {len(outputs)} output names for {n_out} outputs")

    in_lo = getattr(model, "_in_lo", None)
    n_inner = first
    if in_lo is not None and int(in_lo.numel()) != n_in:
        raise ValueError(
            f"export: input_bounds has {int(in_lo.numel())} columns, the network {n_in}"
        )
    widths = [n_inner, n_in] + [op[1].shape[0] for op in ops if op[0] == "linear"]
    width = max(widths)
    upper = name.upper()

    arrays: list[str] = []

    def constant(label: str, values: np.ndarray) -> str:
        ident = f"{name}_{label}"
        arrays.append(f"static const double {ident}[{values.size}] = {{{_numbers(values)}}};")
        return ident

    body: list[str] = []
    # z: the inputs mapped to [-1, 1], with their slope dz_j/dx_j
    if in_lo is not None:
        lo = constant("in_lo", model._in_lo.detach().double().cpu().numpy())
        span = constant("in_span", model._in_span.detach().double().cpu().numpy())
        body.append(
            f"    for (j = 0; j < {n_in}; j++) {{\n"
            f"        z[j] = 2.0 * (x[j] - {lo}[j]) / {span}[j] - 1.0;\n"
            f"        dz[j] = 2.0 / {span}[j];\n"
            f"    }}"
        )
    else:
        body.append(f"    for (j = 0; j < {n_in}; j++) {{ z[j] = x[j]; dz[j] = 1.0; }}")
    # the inner network's inputs h and their derivatives g = dh/dx
    for row, c in enumerate(kept):
        body.append(f"    h[{row}] = z[{c}];")
        body.append(f"    if (want) g[{row * n_in + c}] = dz[{c}];")
    for k, (c, lo_c, hi_c) in enumerate(periodic or []):
        rate = 2.0 * math.pi / (float(hi_c) - float(lo_c))
        cos_row, sin_row = len(kept) + k, len(kept) + len(columns) + k
        body.append(
            f"    a = (x[{int(c)}] - {float(lo_c)!r}) * {rate!r};\n"
            f"    h[{cos_row}] = cos(a);\n"
            f"    h[{sin_row}] = sin(a);\n"
            f"    if (want) {{ g[{cos_row * n_in + int(c)}] = -sin(a) * {rate!r}; "
            f"g[{sin_row * n_in + int(c)}] = cos(a) * {rate!r}; }}"
        )
    size = n_inner
    for index, op in enumerate(ops):
        if op[0] == "linear":
            weight, bias = op[1], op[2]
            rows, cols = weight.shape
            w = constant(f"w{index}", weight)
            b = constant(f"b{index}", bias)
            body.append(
                f"    /* Linear {cols} -> {rows} */\n"
                f"    for (i = 0; i < {rows}; i++) {{\n"
                f"        const double *w = {w} + i * {cols};\n"
                f"        double sum = {b}[i];\n"
                f"        for (j = 0; j < {cols}; j++) sum += w[j] * h[j];\n"
                f"        h2[i] = sum;\n"
                f"        if (want) for (k = 0; k < {n_in}; k++) {{\n"
                f"            double d = 0.0;\n"
                f"            for (j = 0; j < {cols}; j++) d += w[j] * g[j * {n_in} + k];\n"
                f"            g2[i * {n_in} + k] = d;\n"
                f"        }}\n"
                f"    }}\n"
                f"    swap = h; h = h2; h2 = swap;\n"
                f"    swap = g; g = g2; g2 = swap;"
            )
            size = rows
        elif op[0] == "norm":
            gamma = constant(f"gamma{index}", op[1])
            beta = constant(f"beta{index}", op[2])
            body.append(
                f"    /* LayerNorm {size}: y = gamma c / sqrt(mean(c^2) + eps) + beta, c = h - mean(h) */\n"
                f"    {{\n"
                f"        double mean = 0.0, var = 0.0, r;\n"
                f"        for (i = 0; i < {size}; i++) mean += h[i];\n"
                f"        mean /= {size}.0;\n"
                f"        for (i = 0; i < {size}; i++) {{ h[i] -= mean; var += h[i] * h[i]; }}\n"
                f"        var /= {size}.0;\n"
                f"        r = 1.0 / sqrt(var + {op[3]!r});\n"
                f"        if (want) for (k = 0; k < {n_in}; k++) {{\n"
                f"            double dm = 0.0, dv = 0.0;\n"
                f"            for (i = 0; i < {size}; i++) dm += g[i * {n_in} + k];\n"
                f"            dm /= {size}.0;\n"
                f"            for (i = 0; i < {size}; i++) {{ g[i * {n_in} + k] -= dm; dv += h[i] * g[i * {n_in} + k]; }}\n"
                f"            dv /= {size}.0;\n"
                f"            for (i = 0; i < {size}; i++)\n"
                f"                g[i * {n_in} + k] = {gamma}[i] * r * (g[i * {n_in} + k] - h[i] * r * r * dv);\n"
                f"        }}\n"
                f"        for (i = 0; i < {size}; i++) h[i] = {gamma}[i] * h[i] * r + {beta}[i];\n"
                f"    }}"
            )
        else:
            value, slope = _activation_code(op[1], op[2])
            body.append(
                f"    /* {op[1]} */\n"
                f"    for (i = 0; i < {size}; i++) {{\n"
                f"        a = h[i];\n"
                f"        {value}\n"
                f"        h[i] = v;\n"
                f"        if (want) {{ {slope} for (k = 0; k < {n_in}; k++) g[i * {n_in} + k] *= s; }}\n"
                f"    }}"
            )
    scale = model._out_scale.detach().double().cpu().numpy().ravel()
    offset = model._out_offset.detach().double().cpu().numpy().ravel()
    if np.all(scale == 1.0) and np.all(offset == 0.0):
        body.append(
            f"    for (i = 0; i < {n_out}; i++) u[i] = h[i];\n"
            f"    if (want) for (i = 0; i < {n_out * n_in}; i++) du[i] = g[i];"
        )
    else:
        sc = constant("out_scale", scale)
        off = constant("out_offset", offset)
        body.append(
            f"    for (i = 0; i < {n_out}; i++) u[i] = {off}[i] + {sc}[i] * h[i];\n"
            f"    if (want) for (i = 0; i < {n_out}; i++)\n"
            f"        for (k = 0; k < {n_in}; k++) du[i * {n_in} + k] = {sc}[i] * g[i * {n_in} + k];"
        )

    names_in = ", ".join(inputs) if inputs is not None else f"{n_in} columns"
    names_out = ", ".join(outputs) if outputs is not None else f"{n_out} columns"
    layers = " -> ".join(str(w) for w in [n_inner] + [op[1].shape[0] for op in ops if op[0] == "linear"])  # fmt: skip
    kinds = sorted({op[1] for op in ops if op[0] == "activation"})
    header = (
        f"/* {name}: a network trained with pinnrl {__version__}, written by pinnrl.export.\n"
        f"\n"
        f"   u = f(x). Inputs x ({n_in}): {names_in}. Outputs u ({n_out}): {names_out}.\n"
        f"   Network: {layers} ({', '.join(kinds) or 'linear'}"
        f"{', layer normalization' if any(op[0] == 'norm' for op in ops) else ''})"
        f"{'; inputs mapped to [-1, 1]' if in_lo is not None else ''}"
        f"{'; periodic in column(s) ' + ', '.join(map(str, columns)) if columns else ''}.\n"
        f"\n"
        f"   {name}(x, u, du): one point; du is NULL or receives du[i * {n_in} + j] = du_i/dx_j.\n"
        f"   {name}_batch(count, x, u, du): count points, row after row.\n"
        f"   C99 with <math.h> only, {precision} precision, reentrant. Build: cc -O2 -c {name}.c (link -lm).\n"
        f"*/\n"
    )
    code = (
        "\n#include <math.h>\n#include <stddef.h>\n\n"
        + f"#define {upper}_INPUTS {n_in}\n#define {upper}_OUTPUTS {n_out}\n\n"
        + f"const int {name}_inputs = {n_in};\nconst int {name}_outputs = {n_out};\n"
        + f"const int {name}_real_bytes = {8 if precision == 'double' else 4};\n\n"
        + "\n".join(arrays)
        + "\n\n"
        + f"void {name}(const double *x, double *u, double *du);\n"
        + f"void {name}_batch(size_t count, const double *x, double *u, double *du);\n\n"
        + f"void {name}(const double *x, double *u, double *du)\n{{\n"
        + f"    double z[{n_in}], dz[{n_in}];\n"
        + f"    double buf_h[2][{width}] = {{{{0.0}}}}, buf_g[2][{width * n_in}] = {{{{0.0}}}};\n"
        + "    double *h = buf_h[0], *h2 = buf_h[1], *g = buf_g[0], *g2 = buf_g[1], *swap;\n"
        + "    double a = 0.0, v = 0.0, s = 0.0, t = 0.0;\n"
        + "    int i, j, k;\n"
        + "    const int want = du != NULL;\n"
        + "\n".join(body)
        + "\n    (void)a; (void)v; (void)s; (void)t; (void)k; (void)swap; (void)h2; (void)g2;\n}\n\n"
        + f"void {name}_batch(size_t count, const double *x, double *u, double *du)\n{{\n"
        + "    size_t p;\n"
        + "    for (p = 0; p < count; p++)\n"
        + f"        {name}(x + p * {n_in}, u + p * {n_out}, du ? du + p * {n_out * n_in} : NULL);\n"
        + "}\n"
    )
    return header + (_single(code) if precision == "single" else code)


def write_c(
    model: Any,
    path: str | Path,
    name: str | None = None,
    *,
    inputs: Sequence[str] | None = None,
    outputs: Sequence[str] | None = None,
    precision: str = "double",
) -> Path:
    """Write :func:`c_source` to ``path``; the function is named after the file unless ``name``.

    Returns:
        The path written.
    """
    path = Path(path)
    if name is None:
        name = re.sub(r"\W", "_", path.stem)
        if not name or name[0].isdigit():
            name = "pinnrl_" + name
    path.write_text(c_source(model, name, inputs=inputs, outputs=outputs, precision=precision))
    return path


def _c_compiler() -> str | None:
    return (
        os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    )


def compile_c(
    source: str | Path, library: str | Path | None = None, flags: Sequence[str] = ("-O2",)
) -> Path:
    """Build the C file ``source`` into a shared library with the system's C compiler.

    The compiler is ``$CC``, else ``cc``, ``clang`` or ``gcc``. ``flags`` come before the
    file (``-O2``; add ``-march=native`` for the machine it runs on).

    Returns:
        The library's path: ``library``, or ``source`` with the suffix ``.so``.

    Raises:
        RuntimeError: No C compiler, or the compiler failed (its message is included).
    """
    source = Path(source)
    out = Path(library) if library is not None else source.with_suffix(".so")
    compiler = _c_compiler()
    if compiler is None:
        raise RuntimeError("compile_c: no C compiler found (set CC, or install cc, clang or gcc)")
    command = [compiler, *flags, "-std=c99", "-shared", "-fPIC", str(source), "-o", str(out), "-lm"]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"compile_c: {' '.join(command)} failed:\n{done.stderr.strip()}")
    return out


class CNetwork:
    """A network written by :func:`write_c` and built by :func:`compile_c`, called from Python.

    ``CNetwork(library, name)(x)`` gives ``u``, shape ``(N, outputs)``;
    ``(x, derivatives=True)`` gives ``(u, du)`` with ``du`` of shape ``(N, outputs, inputs)``.
    ``x`` is ``(N, inputs)`` or one point ``(inputs,)``. The arrays are in the file's precision
    (``float64``, or ``float32`` for a file written with ``precision="single"``).
    """

    def __init__(self, library: str | Path, name: str | None = None):
        library = Path(library)
        self.name = name if name is not None else re.sub(r"\W", "_", library.stem)
        self._lib = ctypes.CDLL(str(library.resolve()))
        self.inputs = ctypes.c_int.in_dll(self._lib, f"{self.name}_inputs").value
        self.outputs = ctypes.c_int.in_dll(self._lib, f"{self.name}_outputs").value
        real = ctypes.c_int.in_dll(self._lib, f"{self.name}_real_bytes").value
        self.dtype = np.dtype(np.float64 if real == 8 else np.float32)
        self._batch = getattr(self._lib, f"{self.name}_batch")
        self._batch.restype = None
        self._batch.argtypes = [ctypes.c_size_t] + [ctypes.c_void_p] * 3

    def __call__(self, x, derivatives: bool = False):
        """``u`` at the points ``x``, or ``(u, du)`` with ``derivatives=True``.

        Args:
            x: ``(N, inputs)`` points, or one point ``(inputs,)``.
            derivatives: Also return ``du``, ``(N, outputs, inputs)``, ``du[n, i, j] = du_i/dx_j``.
        """
        points = np.ascontiguousarray(np.asarray(x, dtype=self.dtype))
        one = points.ndim == 1
        points = points.reshape(-1, self.inputs)
        n = points.shape[0]
        u = np.empty((n, self.outputs), dtype=self.dtype)
        du = np.empty((n, self.outputs, self.inputs), dtype=self.dtype) if derivatives else None
        self._batch(
            n, points.ctypes.data, u.ctypes.data, du.ctypes.data if du is not None else None
        )
        if one:
            u = u[0]
            du = du[0] if du is not None else None
        return (u, du) if derivatives else u
