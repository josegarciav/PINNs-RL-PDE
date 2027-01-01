# Export

This page shows how to take a trained network out of Python, as one C file that runs wherever C runs: a soft sensor in a gateway, a historian calculation, a controller's model.

$$
u = \text{offset} + \text{scale} \cdot N(\text{embed}(z)), \qquad z = \frac{2 (x - \text{lo})}{\text{hi} - \text{lo}} - 1
$$

- **$x$**: the inputs, space then time. **$u$**: the outputs, the fields.
- **$z$**: the inputs mapped to $[-1, 1]$ when the network is scaled (`normalize=True`), $x$ itself otherwise.
- **embed**: with periodic inputs, each periodic column enters as the cosine and the sine of its angle; otherwise nothing.
- **$N$**: the network, linear layers with an activation between them (`tanh`, SIREN's `sin`, `sigmoid`, `relu`, `leaky_relu`, `gelu`), with or without layer normalization.
- **offset, scale**: the outputs' physical scale, for a scaled network.

The file computes $u$ and, on request, its first derivatives $\partial u_i / \partial x_j$, in double precision, or in single with `precision="single"`. It needs only `<math.h>`.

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

## What is checked

- **The same numbers as PyTorch.** Values and first derivatives equal PyTorch's in double precision to $10^{-12}$ relative (about $10^{-15}$ in practice) for each activation, with and without layer normalization, with scaled and periodic inputs, for SIREN, and for the evaporator's form. Against the float32 network the difference is about $5 \cdot 10^{-7}$, float32's own rounding.
- **Single precision.** The `float` file equals the float32 network to $2 \cdot 10^{-7}$ to $1.2 \cdot 10^{-6}$ relative, for each activation with and without layer normalization, and it does no arithmetic in double (it compiles with `-Wdouble-promotion -Werror`).
- **Portable C.** Each file compiles with `-std=c99 -pedantic -Wall -Wextra -Wdouble-promotion -Werror`.
- **The tests catch a planted defect.** Measured on the 22 double-precision tests: a wrong layer-norm derivative fails 9 of them, the `gelu` slope rounded to six digits fails 2.

The tests are `tests/unit_tests/test_export.py`.

## What is not exported

- **Conditions built into the output** (`conditions="built_in"`, $u = g + d\,N$): $g$ and $d$ are Python functions of the problem. `write_c` refuses such a network; train it with `conditions="loss"` to export it.
- **The other architectures** (Fourier features, ResNet, attention, autoencoder, FNO): refused.
- **Second derivatives and ONNX**: planned ([roadmap](roadmap.md#after-v090-the-engine-everywhere)).
