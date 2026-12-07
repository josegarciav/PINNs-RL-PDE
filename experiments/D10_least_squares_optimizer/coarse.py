"""A coarse classical solve that measures a network's error (PLAN.md, M2).

The error of a network, e = u_theta - u, solves to first order the equation linearized
about u_theta:

    L e = r,    L = f_ut d/dt + f_u + f_ux d/dx + f_uxx d2/dx2 + f_uxxx d3/dx3

- r: the residual of u_theta, exact (automatic differentiation), at any point.
- f_*: the partial derivatives of the equation's formula f(u, u_x, u_xx, u_xxx, u_t) at
  u_theta's own values and derivatives. No equation-specific code: one backward pass.
- The data of e: the network's misfit on the initial line and on the sides, also exact.

So a classical solver never has to solve the equation, only this linear one, and only
roughly: its answer is a measurement of the error. Here L is discretized by second-order
differences on n x n cells and marched in time by the trapezoid rule (Crank-Nicolson), a
dense solve of n + 1 unknowns per time level.
"""

import math

import numpy as np
import torch


def jets(model, z, order):
    """u, u_x, u_xx, u_xxx, u_t of the network at the points ``z``, detached."""
    z = z.clone().requires_grad_(True)
    u = model(z)[:, 0]
    (g,) = torch.autograd.grad(u.sum(), z, create_graph=True)
    (g2,) = torch.autograd.grad(g[:, 0].sum(), z, create_graph=order >= 3)
    third = torch.zeros_like(u)
    if order >= 3:
        (g3,) = torch.autograd.grad(g2[:, 0].sum(), z)
        third = g3[:, 0]
    return [v.detach() for v in (u, g[:, 0], g2[:, 0], third, g[:, 1])]


def linearize(spec, jet):
    """The residual and its partial derivatives with respect to each entry of the jet."""
    leaves = [v.clone().requires_grad_(True) for v in jet]
    r = spec["residual"](*leaves)
    grads = torch.autograd.grad(r.sum(), leaves, allow_unused=True)
    return r.detach(), [torch.zeros_like(r) if g is None else g for g in grads]


def difference(n, h, order):
    """The ``order``-th derivative on n + 1 equally spaced nodes, second-order accurate:
    centred where the stencil fits, shifted inwards at the ends."""
    width = order + 1 + order % 2
    D = np.zeros((n + 1, n + 1))
    for j in range(n + 1):
        start = min(max(j - width // 2, 0), n + 1 - width)
        offsets = np.arange(start, start + width) - j
        A = np.array([[o**p / math.factorial(p) for o in offsets] for p in range(width)], float)
        rhs = np.zeros(width)
        rhs[order] = 1.0
        D[j, start : start + width] = np.linalg.solve(A, rhs) / h**order
    return torch.tensor(D)


def coarse_error(spec, model, n):
    """The coarse solve of ``L e = r`` for the problem ``spec`` (an entry of ``run.PROBLEMS``).

    Returns ``e`` (the measured error), ``u`` (the network) and ``r`` (its residual) on the
    (n + 1) x (n + 1) nodes, rows in time, with the nodes ``x`` and ``t``."""
    (x0, x1), (t0, t1) = spec["x"], spec["t"]
    x = torch.linspace(x0, x1, n + 1, dtype=torch.float64)
    t = torch.linspace(t0, t1, n + 1, dtype=torch.float64)
    z = torch.stack([x.repeat(n + 1), t.repeat_interleave(n + 1)], 1)
    jet = jets(model, z, spec["order"])
    r, coefficients = linearize(spec, jet)
    r = r.reshape(n + 1, n + 1)
    c_u, c_ux, c_uxx, c_uxxx, c_ut = (c.reshape(n + 1, n + 1) for c in coefficients)
    u, ux = jet[0].reshape(n + 1, n + 1), jet[1].reshape(n + 1, n + 1)
    h, dt = (x1 - x0) / n, (t1 - t0) / n
    D1, D2, D3 = (difference(n, h, order) for order in (1, 2, 3))

    def space(k):
        return (
            torch.diag(c_u[k])
            + c_ux[k][:, None] * D1
            + c_uxx[k][:, None] * D2
            + c_uxxx[k][:, None] * D3
        )

    e = torch.zeros(n + 1, n + 1, dtype=torch.float64)
    e[0] = u[0] - spec["initial"](x)
    left = u[:, 0] - spec["boundary"](torch.full_like(t, x0), t)
    right = u[:, -1] - spec["boundary"](torch.full_like(t, x1), t)
    S = space(0)
    for k in range(n):
        S_next = space(k + 1)
        M = torch.diag(0.5 * (c_ut[k] + c_ut[k + 1])) / dt
        A = M + 0.5 * S_next
        b = (M - 0.5 * S) @ e[k] + 0.5 * (r[k] + r[k + 1])
        A[0], A[n] = 0.0, 0.0
        A[0, 0], A[n, n] = 1.0, 1.0
        b[0], b[n] = left[k + 1], right[k + 1]
        if spec["order"] >= 3:  # the slope on the right takes the place of the last row
            A[n - 1] = D1[n]
            b[n - 1] = ux[k + 1, -1] - spec["slope"](x[-1:], t[k + 1 : k + 2])[0]
        e[k + 1] = torch.linalg.solve(A, b)
        S = S_next
    return {"e": e, "u": u, "r": r, "x": x, "t": t}
