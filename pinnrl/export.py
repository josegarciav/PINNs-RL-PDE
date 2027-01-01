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
``<math.h>``: the values and, on request, the first derivatives ``du_i/dx_j`` and the second
``d2u_i/dx_j dx_k``, in double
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
        f"{model.architecture!r} network is not one: {why}"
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


def _curvature_code(kind: str) -> str:
    """C for ``c2 = f''(a)``, after the value ``v`` and the slope ``s`` of :func:`_activation_code`."""
    if kind == "tanh":
        return "c2 = -2.0 * v * s;"
    if kind == "sin":
        return "c2 = -v;"
    if kind == "sigmoid":
        return "c2 = s * (1.0 - 2.0 * v);"
    if kind in ("relu", "leaky_relu"):
        return "c2 = 0.0;"
    if kind == "gelu":  # phi(a) (2 - a^2)
        return "c2 = exp(-0.5 * a * a) * 0.3989422804014327 * (2.0 - a * a);"
    if kind == "gelu_tanh":  # (1 - t^2) (w' + a/2 (w'' - 2 t w'^2)), w = c (a + 0.044715 a^3)
        return (
            "e = 0.7978845608028654 * (1.0 + 0.134145 * a * a); "
            "c2 = (1.0 - t * t) * (e + 0.5 * a * (0.7978845608028654 * 0.26829 * a - 2.0 * t * e * e));"
        )
    raise ValueError(kind)


def _pairs(n: int) -> list[tuple[int, int]]:
    """The pairs ``(j, k)``, ``j <= k``, of ``n`` inputs: one second derivative each."""
    return [(j, k) for j in range(n) for k in range(j, n)]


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


def _second_order(
    name: str,
    ops: list[tuple],
    idents: dict[str, str],
    periodic: Sequence | None,
    kept: list[int],
    n_in: int,
    n_out: int,
    width: int,
) -> str:
    """C for ``<name>_second``: values, first and second derivatives, by forward mode.

    Each unit carries ``h``, its derivatives ``g[k] = dh/dx_k`` and its second derivatives
    ``q[p] = d2h/dx_k dx_l`` for the pairs ``p = (k, l)``, ``k <= l``, of :func:`_pairs`:

    - a linear layer maps all three by its weights;
    - an activation ``f`` gives ``q' = f'(a) q + f''(a) g[k] g[l]`` and ``g' = f'(a) g``;
    - layer normalization differentiates ``gamma c r + beta``, ``c = h - mean(h)``,
      ``r = (mean(c^2) + eps)^(-1/2)``, twice.
    """
    n = n_in
    pairs = _pairs(n)
    count = len(pairs)
    where = {pair: index for index, pair in enumerate(pairs)}
    body: list[str] = []
    if "in_lo" in idents:
        lo, span = idents["in_lo"], idents["in_span"]
        body.append(
            f"    for (j = 0; j < {n}; j++) {{\n"
            f"        z[j] = 2.0 * (x[j] - {lo}[j]) / {span}[j] - 1.0;\n"
            f"        dz[j] = 2.0 / {span}[j];\n"
            f"    }}"
        )
    else:
        body.append(f"    for (j = 0; j < {n}; j++) {{ z[j] = x[j]; dz[j] = 1.0; }}")
    for row, c in enumerate(kept):  # z is linear in x: no second derivative
        body.append(f"    h[{row}] = z[{c}];")
        body.append(f"    g[{row * n + c}] = dz[{c}];")
    columns = [int(r[0]) for r in periodic] if periodic else []
    for k, (c, lo_c, hi_c) in enumerate(periodic or []):
        rate = 2.0 * math.pi / (float(hi_c) - float(lo_c))
        cos_row, sin_row = len(kept) + k, len(kept) + len(columns) + k
        pc = where[(int(c), int(c))]
        body.append(
            f"    a = (x[{int(c)}] - {float(lo_c)!r}) * {rate!r};\n"
            f"    h[{cos_row}] = cos(a);\n"
            f"    h[{sin_row}] = sin(a);\n"
            f"    g[{cos_row * n + int(c)}] = -sin(a) * {rate!r};\n"
            f"    g[{sin_row * n + int(c)}] = cos(a) * {rate!r};\n"
            f"    q[{cos_row * count + pc}] = -cos(a) * {rate * rate!r};\n"
            f"    q[{sin_row * count + pc}] = -sin(a) * {rate * rate!r};"
        )
    pk, pl = idents["pair_k"], idents["pair_l"]
    size = int(ops[0][1].shape[1])
    for index, op in enumerate(ops):
        if op[0] == "linear":
            rows, cols = op[1].shape
            w, b = idents[f"w{index}"], idents[f"b{index}"]
            body.append(
                f"    /* Linear {cols} -> {rows} */\n"
                f"    for (i = 0; i < {rows}; i++) {{\n"
                f"        const double *w = {w} + i * {cols};\n"
                f"        double sum = {b}[i];\n"
                f"        for (j = 0; j < {cols}; j++) sum += w[j] * h[j];\n"
                f"        h2[i] = sum;\n"
                f"        for (k = 0; k < {n}; k++) {{\n"
                f"            double d = 0.0;\n"
                f"            for (j = 0; j < {cols}; j++) d += w[j] * g[j * {n} + k];\n"
                f"            g2[i * {n} + k] = d;\n"
                f"        }}\n"
                f"        for (p = 0; p < {count}; p++) {{\n"
                f"            double d = 0.0;\n"
                f"            for (j = 0; j < {cols}; j++) d += w[j] * q[j * {count} + p];\n"
                f"            q2[i * {count} + p] = d;\n"
                f"        }}\n"
                f"    }}\n"
                f"    swap = h; h = h2; h2 = swap;\n"
                f"    swap = g; g = g2; g2 = swap;\n"
                f"    swap = q; q = q2; q2 = swap;"
            )
            size = rows
        elif op[0] == "norm":
            gamma, beta = idents[f"gamma{index}"], idents[f"beta{index}"]
            body.append(
                f"    /* LayerNorm {size}, differentiated twice */\n"
                f"    {{\n"
                f"        double mean = 0.0, var = 0.0, r, r3, dv[{n}];\n"
                f"        for (i = 0; i < {size}; i++) mean += h[i];\n"
                f"        mean /= {size}.0;\n"
                f"        for (i = 0; i < {size}; i++) {{ h[i] -= mean; var += h[i] * h[i]; }}\n"
                f"        var /= {size}.0;\n"
                f"        r = 1.0 / sqrt(var + {op[3]!r});\n"
                f"        r3 = r * r * r;\n"
                f"        for (k = 0; k < {n}; k++) {{  /* c_k = g_k - mean(g_k), dv_k = mean(c c_k) */\n"
                f"            double dm = 0.0;\n"
                f"            for (i = 0; i < {size}; i++) dm += g[i * {n} + k];\n"
                f"            dm /= {size}.0;\n"
                f"            dv[k] = 0.0;\n"
                f"            for (i = 0; i < {size}; i++) {{ g[i * {n} + k] -= dm; dv[k] += h[i] * g[i * {n} + k]; }}\n"
                f"            dv[k] /= {size}.0;\n"
                f"        }}\n"
                f"        for (p = 0; p < {count}; p++) {{  /* y_kl = gamma (c_kl r + c_k r_l + c_l r_k + c r_kl) */\n"
                f"            const int kk = {pk}[p], ll = {pl}[p];\n"
                f"            double dm = 0.0, e2 = 0.0, rk, rl, rkl;\n"
                f"            for (i = 0; i < {size}; i++) dm += q[i * {count} + p];\n"
                f"            dm /= {size}.0;\n"
                f"            for (i = 0; i < {size}; i++) {{\n"
                f"                q[i * {count} + p] -= dm;\n"
                f"                e2 += g[i * {n} + kk] * g[i * {n} + ll] + h[i] * q[i * {count} + p];\n"
                f"            }}\n"
                f"            e2 /= {size}.0;\n"
                f"            rk = -r3 * dv[kk];\n"
                f"            rl = -r3 * dv[ll];\n"
                f"            rkl = 3.0 * r3 * r * r * dv[kk] * dv[ll] - r3 * e2;\n"
                f"            for (i = 0; i < {size}; i++)\n"
                f"                q[i * {count} + p] = {gamma}[i] * (q[i * {count} + p] * r + g[i * {n} + kk] * rl\n"
                f"                    + g[i * {n} + ll] * rk + h[i] * rkl);\n"
                f"        }}\n"
                f"        for (k = 0; k < {n}; k++)\n"
                f"            for (i = 0; i < {size}; i++)\n"
                f"                g[i * {n} + k] = {gamma}[i] * r * (g[i * {n} + k] - h[i] * r * r * dv[k]);\n"
                f"        for (i = 0; i < {size}; i++) h[i] = {gamma}[i] * h[i] * r + {beta}[i];\n"
                f"    }}"
            )
        else:
            value, slope = _activation_code(op[1], op[2])
            curve = _curvature_code(op[1])
            body.append(
                f"    /* {op[1]} */\n"
                f"    for (i = 0; i < {size}; i++) {{\n"
                f"        a = h[i];\n"
                f"        {value}\n"
                f"        h[i] = v;\n"
                f"        {slope} {curve}\n"
                f"        for (p = 0; p < {count}; p++)\n"
                f"            q[i * {count} + p] = s * q[i * {count} + p]\n"
                f"                + c2 * g[i * {n} + {pk}[p]] * g[i * {n} + {pl}[p]];\n"
                f"        for (k = 0; k < {n}; k++) g[i * {n} + k] *= s;\n"
                f"    }}"
            )
    scaled = "out_scale" in idents
    sc = (idents["out_scale"] + "[i] * ") if scaled else ""
    plus = (idents["out_offset"] + "[i] + ") if scaled else ""
    body.append(
        f"    for (i = 0; i < {n_out}; i++) {{\n"
        f"        u[i] = {plus}{sc}h[i];\n"
        f"        if (du) for (k = 0; k < {n}; k++) du[i * {n} + k] = {sc}g[i * {n} + k];\n"
        f"        for (p = 0; p < {count}; p++) {{\n"
        f"            const double d = {sc}q[i * {count} + p];\n"
        f"            d2u[(i * {n} + {pk}[p]) * {n} + {pl}[p]] = d;\n"
        f"            d2u[(i * {n} + {pl}[p]) * {n} + {pk}[p]] = d;\n"
        f"        }}\n"
        f"    }}"
    )
    return (
        f"void {name}_second(const double *x, double *u, double *du, double *d2u)\n{{\n"
        + f"    double z[{n}], dz[{n}];\n"
        + f"    double buf_h[2][{width}] = {{{{0.0}}}}, buf_g[2][{width * n}] = {{{{0.0}}}}, "
        + f"buf_q[2][{width * count}] = {{{{0.0}}}};\n"
        + "    double *h = buf_h[0], *h2 = buf_h[1], *g = buf_g[0], *g2 = buf_g[1];\n"
        + "    double *q = buf_q[0], *q2 = buf_q[1], *swap;\n"
        + "    double a = 0.0, v = 0.0, s = 0.0, t = 0.0, c2 = 0.0, e = 0.0;\n"
        + "    int i, j, k, p;\n"
        + "\n".join(body)
        + "\n    (void)a; (void)v; (void)s; (void)t; (void)c2; (void)e; (void)j; (void)k;\n}\n\n"
        + f"void {name}_second_batch(size_t count, const double *x, double *u, double *du, double *d2u)\n{{\n"
        + "    size_t n;\n"
        + "    for (n = 0; n < count; n++)\n"
        + f"        {name}_second(x + n * {n_in}, u + n * {n_out}, du ? du + n * {n_out * n_in} : NULL, "
        + f"d2u + n * {n_out * n_in * n_in});\n"
        + "}\n"
    )


def c_source(
    model: Any,
    name: str = "pinnrl_net",
    *,
    inputs: Sequence[str] | None = None,
    outputs: Sequence[str] | None = None,
    precision: str = "double",
) -> str:
    """The C99 source of ``model``'s function ``u = f(x)`` and its first and second derivatives.

    The file defines, with ``n`` inputs and ``m`` outputs:

    - ``void <name>(const double *x, double *u, double *du)``: one point. ``x`` holds ``n``
      values, ``u`` receives ``m``; ``du`` is ``NULL`` or receives ``m * n`` values,
      ``du[i * n + j] = du_i / dx_j``.
    - ``void <name>_batch(size_t count, const double *x, double *u, double *du)``: ``count``
      points, row after row, the same layout per point.
    - ``void <name>_second(const double *x, double *u, double *du, double *d2u)``: also the
      second derivatives, ``m * n * n`` values, ``d2u[(i * n + j) * n + k] = d2u_i/dx_j dx_k``;
      ``du`` may be ``NULL``. ``<name>_second_batch(count, x, u, du, d2u)`` for ``count`` points.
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
    idents: dict[str, str] = {}

    def constant(label: str, values: np.ndarray) -> str:
        ident = f"{name}_{label}"
        arrays.append(f"static const double {ident}[{values.size}] = {{{_numbers(values)}}};")
        idents[label] = ident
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

    pairs = _pairs(n_in)
    for label, column in (("pair_k", 0), ("pair_l", 1)):
        ident = f"{name}_{label}"
        values = ", ".join(str(pair[column]) for pair in pairs)
        arrays.append(f"static const int {ident}[{len(pairs)}] = {{{values}}};")
        idents[label] = ident
    second = _second_order(name, ops, idents, periodic, kept, n_in, n_out, width)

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
        f"   {name}_second(x, u, du, d2u), {name}_second_batch(count, x, u, du, d2u): also the second\n"
        f"   derivatives, d2u[(i * {n_in} + j) * {n_in} + k] = d2u_i/dx_j dx_k; du may be NULL.\n"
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
        + f"void {name}_batch(size_t count, const double *x, double *u, double *du);\n"
        + f"void {name}_second(const double *x, double *u, double *du, double *d2u);\n"
        + f"void {name}_second_batch(size_t count, const double *x, double *u, double *du, double *d2u);\n\n"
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
        + "}\n\n"
        + second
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
    ``(x, derivatives=True)`` gives ``(u, du)`` with ``du`` of shape ``(N, outputs, inputs)``;
    ``(x, derivatives=2)`` gives ``(u, du, d2u)`` with ``d2u`` of shape
    ``(N, outputs, inputs, inputs)``.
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
        self._second = getattr(self._lib, f"{self.name}_second_batch")
        self._second.restype = None
        self._second.argtypes = [ctypes.c_size_t] + [ctypes.c_void_p] * 4

    def __call__(self, x, derivatives: int = 0):
        """``u`` at the points ``x``; with ``derivatives``, also its derivatives.

        Args:
            x: ``(N, inputs)`` points, or one point ``(inputs,)``.
            derivatives: ``0`` (or ``False``) for ``u``; ``1`` (or ``True``) for ``(u, du)``,
                ``du[n, i, j] = du_i/dx_j``; ``2`` for ``(u, du, d2u)``,
                ``d2u[n, i, j, k] = d2u_i/dx_j dx_k``.
        """
        if derivatives not in (0, 1, 2):
            raise ValueError(f"derivatives is 0, 1 or 2; got {derivatives!r}")
        order = int(derivatives)
        points = np.ascontiguousarray(np.asarray(x, dtype=self.dtype))
        one = points.ndim == 1
        points = points.reshape(-1, self.inputs)
        n = points.shape[0]
        m, k = self.outputs, self.inputs
        out = [np.empty((n, m), dtype=self.dtype)]
        if order >= 1:
            out.append(np.empty((n, m, k), dtype=self.dtype))
        if order == 2:
            out.append(np.empty((n, m, k, k), dtype=self.dtype))
            self._second(n, points.ctypes.data, *(a.ctypes.data for a in out))
        else:
            self._batch(
                n, points.ctypes.data, out[0].ctypes.data, out[1].ctypes.data if order else None
            )
        if one:
            out = [a[0] for a in out]
        return tuple(out) if order else out[0]
