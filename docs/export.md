# Export

This page shows how to take a trained network out of Python: as one C file that runs wherever C runs (a soft sensor in a gateway, a historian calculation, a controller's model), or as an ONNX graph for a runtime that reads ONNX.

$$
u = \text{offset} + \text{scale} \cdot N(\text{embed}(z)), \qquad z = \frac{2 (x - \text{lo})}{\text{hi} - \text{lo}} - 1
$$

- **$x$**: the inputs, space then time. **$u$**: the outputs, the fields.
- **$z$**: the inputs mapped to $[-1, 1]$ when the network is scaled (`normalize=True`), $x$ itself otherwise.
- **embed**: with periodic inputs, each periodic column enters as the cosine and the sine of its angle; otherwise nothing.
- **$N$**: the network, linear layers with an activation between them (`tanh`, SIREN's `sin`, `sigmoid`, `relu`, `leaky_relu`, `gelu`), with or without layer normalization.
- **offset, scale**: the outputs' physical scale, for a scaled network.

The file computes $u$ and, on request, its first derivatives $\partial u_i / \partial x_j$ and its second derivatives $\partial^2 u_i / \partial x_j \partial x_k$, in double precision, or in single with `precision="single"`. It needs only `<math.h>`.

## Write, build, call

```python
import tempfile
from pathlib import Path

from pinnrl import export
from pinnrl.process import FallingFilmEvaporator

pde = FallingFilmEvaporator().custom_pde(60.0)
trainer = pde.build_trainer("feedforward", optimizer="lm")
trainer.train_steps(num_steps=5)  # a short run; train as on the process page

folder = Path(tempfile.mkdtemp())
source = export.write_c(trainer.model, folder / "evaporator.c", inputs=("z", "t"), outputs=pde.fields)
net = export.CNetwork(export.compile_c(source))
u, du = net([[1.0, 30.0]], derivatives=True)
print(pde.fields, u, du.shape)  # du[n, i, j] = du_i/dx_j at point n
```

1. `write_c(model, path)` writes the C file; the function is named after the file (`evaporator`). `model` is a trained network or the trainer that holds it. `inputs` and `outputs` name the columns in the file's header. `precision="single"` writes it in `float`, for a processor whose `double` is slow.
2. `compile_c(path)` builds a shared library with the system's C compiler (`$CC`, else `cc`, `clang` or `gcc`), at `-O2`.
3. `CNetwork(library)` calls the library from Python. It is how the tests compare the file with PyTorch; outside Python the file is used directly.

## In C

The file defines, for $n$ inputs and $m$ outputs:

- `void evaporator(const double *x, double *u, double *du)`: one point. `x` holds $n$ values and `u` receives $m$. `du` is `NULL`, or receives $m \cdot n$ values with `du[i * n + j]` $= \partial u_i / \partial x_j$.
- `void evaporator_batch(size_t count, const double *x, double *u, double *du)`: `count` points, one row after another.
- `void evaporator_second(const double *x, double *u, double *du, double *d2u)`: also the second derivatives. `d2u` receives $m \cdot n \cdot n$ values with `d2u[(i * n + j) * n + k]` $= \partial^2 u_i / \partial x_j \partial x_k$; `du` may be `NULL`. `evaporator_second_batch(count, x, u, du, d2u)` does `count` points.
- `evaporator_inputs`, `evaporator_outputs`, `evaporator_real_bytes` (8, or 4 in single precision), and the macros `EVAPORATOR_INPUTS`, `EVAPORATOR_OUTPUTS`.
- In single precision each `double` is a `float`.

<!-- doctest: skip -->
```c
#include <stdio.h>

void evaporator(const double *x, double *u, double *du);

int main(void)
{
    double x[2] = {1.0, 30.0}, u[2];
    evaporator(x, u, NULL); /* values alone */
    printf("W = %g, X = %g\n", u[0], u[1]);
    return 0;
}
```

Build it with `cc -O2 main.c evaporator.c -lm`. The function keeps its buffers on the stack, so threads can call it at once.

## The equation outside Python

$$
r = u_t - \alpha\, u_{xx}
$$

- **$r$**: the residual of the heat equation at a point; near zero where the network solves it.
- **$u_t$, $u_{xx}$**: read from the file's first and second derivatives.

With the second derivatives a deployed network can check its own equation where it runs, with no Python there.

```python
import torch

from pinnrl import CustomPDE

heat = CustomPDE("u_t - alpha*u_xx", domain={"x": (0, 1), "t": (0, 1)}, parameters={"alpha": 0.1},
                 initial_condition="sin(pi*x)", boundary_conditions={"dirichlet": 0.0})
heat_trainer = heat.build_trainer(optimizer="lm")
heat_trainer.train_steps(num_steps=50, resample_every=5)

heat_net = export.CNetwork(export.compile_c(export.write_c(heat_trainer.model, folder / "heat.c")))
points = [[0.25, 0.5], [0.5, 0.5], [0.75, 0.9]]  # (x, t)
u, du, d2u = heat_net(points, derivatives=2)
residual = du[:, 0, 1] - 0.1 * d2u[:, 0, 0, 0]  # u_t - alpha u_xx, from the C file
x = torch.tensor(points)
print(residual)
print(heat.compute_residual(heat_trainer.model, x[:, :1], x[:, 1:]).detach().ravel())  # the same
```

1. `derivatives=2` gives `(u, du, d2u)`, with `d2u[n, i, j, k]` $= \partial^2 u_i / \partial x_j \partial x_k$ at point `n`.
2. The inputs are in the order of the domain, space then time: here `j = 0` is $x$ and `j = 1` is $t$.
3. The two lines agree to float32's rounding: the package trains in float32, the file computes in double.

## ONNX

- **ONNX**: a file format for a computation graph, read by runtimes in many languages (ONNX Runtime for C, C++, C#, Java, JavaScript and Python, among others).

`write_onnx` writes the same function as the C file, with the same arithmetic, as a graph with the input `x` and the outputs `u` and, on request, `du` and `d2u`. It needs `pip install 'pinnrl[onnx]'`.

```python
import numpy as np
import onnxruntime

path = export.write_onnx(heat_trainer.model, folder / "heat.onnx", derivatives=2)
session = onnxruntime.InferenceSession(str(path))
u, du, d2u = session.run(None, {"x": np.array(points, dtype=np.float32)})
print(du[:, 0, 1] - 0.1 * d2u[:, 0, 0, 0])  # the residual again, from the ONNX file
```

1. `derivatives` is `0`, `1` or `2`: the graph's outputs are `u`; `u, du`; or `u, du, d2u`, with the shapes of `CNetwork`'s.
2. `precision` is `"single"` by default, since every ONNX runtime takes `float`. `"double"` needs a runtime with double kernels: ONNX Runtime 1.29 or later (1.28 has no double `Cos`). On Python 3.10 the extra installs ONNX Runtime 1.23, the last release for 3.10, so single precision only.
3. The number of points is free: the graph takes `x` of shape $(N, n)$ for any $N$.
4. `gelu` in double precision is refused: ONNX Runtime has no double `Erf`. Write it in single precision, use gelu's tanh form, or write the C file.

## What is checked

- **The same numbers as PyTorch.** Values and first derivatives equal PyTorch's in double precision to $10^{-12}$ relative (about $10^{-15}$ in practice) for each activation, with and without layer normalization, with scaled and periodic inputs, for SIREN, and for the evaporator's form. Against the float32 network the difference is about $5 \cdot 10^{-7}$, float32's own rounding.
- **Second derivatives.** Against PyTorch's autograd differentiated twice: $8 \cdot 10^{-16}$ relative at most in double precision, for each activation with and without layer normalization, with a periodic input; also for SIREN, `gelu`'s tanh form, three inputs and the evaporator's outputs. In single precision, $2 \cdot 10^{-8}$ to $1.0 \cdot 10^{-6}$ from the float32 network. The matrix is symmetric exactly (each pair is computed once).
- **Single precision.** The `float` file equals the float32 network to $2 \cdot 10^{-7}$ to $1.2 \cdot 10^{-6}$ relative, for each activation with and without layer normalization, and it does no arithmetic in double (it compiles with `-Wdouble-promotion -Werror`).
- **Portable C.** Each file compiles with `-std=c99 -pedantic -Wall -Wextra -Wdouble-promotion -Werror`.
- **ONNX.** The graph's arithmetic, run in PyTorch, equals autograd's values and first and second derivatives to $1.6 \cdot 10^{-15}$ relative for each activation with and without layer normalization. The file run by ONNX Runtime: $2.7 \cdot 10^{-15}$ at most in double precision (each activation but `gelu`, SIREN, gelu's tanh form, the evaporator's outputs), $2.3 \cdot 10^{-6}$ at most in single. A constant written as a Python number would be float32 in the graph (π to $3 \cdot 10^{-8}$); each is a constant of the graph's precision, and a test fails if one is not.
- **The tests catch a planted defect.** Measured on the 22 double-precision tests: a wrong layer-norm derivative fails 9 of them, the `gelu` slope rounded to six digits fails 2. On the 24 tests of the second derivatives: the layer norm's curvature 3 % off fails 13, `tanh`'s 0.5 % off fails 6, `gelu`'s rounded to six digits fails 2, the periodic input's curvature wrong fails 21, and the matrix's lower half left out fails 21.

The tests are `tests/unit_tests/test_export.py` and `tests/unit_tests/test_export_onnx.py` (skipped without `pinnrl[onnx]`). Planted in the ONNX graph's arithmetic: the layer norm's curvature 3 % off fails 16 of its 26 tests, `tanh`'s 0.5 % off fails 5, the periodic input's curvature wrong fails 21, the periodic rate as a Python number fails 5.

## What is not exported

- **Conditions built into the output** (`conditions="built_in"`, $u = g + d\,N$): $g$ and $d$ are Python functions of the problem. `write_c` and `write_onnx` refuse such a network; train it with `conditions="loss"` to export it.
- **The other architectures** (Fourier features, ResNet, attention, autoencoder, FNO): refused.
