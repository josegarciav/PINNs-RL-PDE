"""Random text equations, and the compiled engines against autograd on them (roadmap T2).

``generate(seed)`` writes a problem the way a user would: an ordinary equation, an equation
in time or a steady one, in zero to two space dimensions, of one to three fields, with
derivatives of total order up to four in any order of their letters (``u_tx``), products,
powers, functions (smooth ones, guarded ones such as ``log(1 + u^2)``, and ones with a kink),
fixed and trainable parameters, unknown functions of the coordinates or of a field, scaled
networks and layer normalization.

``compare(case)`` builds the problem twice, with the same weights, and returns how far the
kernel's residual, loss and gradient are from autograd's.

The same seed gives the same problem on every machine and Python version: only
``random.Random`` methods with a documented, stable sequence are used.
"""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass, field
from typing import Any

import torch

from pinnrl import CustomPDE

FIELDS = ("u", "v", "w", "T", "phi", "h2")
PARAMETERS = ("a", "nu", "k1", "beta")
#: Functions that stay small on any argument.
BOUNDED = ("sin", "cos", "tanh", "atan", "erf", "sigmoid")
#: Functions that grow fast: applied to a value (a field, a coordinate), not to a derivative.
GROWING = ("exp", "sinh", "cosh")
SETTINGS: dict[str, Any] = dict(
    num_collocation_points=48,
    batch_size=48,
    num_boundary_points=12,
    num_initial_points=12,
    weight_decay=0.0,
    gradient_clipping=0.0,
    scheduler_type="constant",
    early_stopping={"enabled": False},
)


@dataclass
class Case:
    """One generated problem: what ``CustomPDE`` and ``build_trainer`` are called with."""

    seed: int
    problem: dict[str, Any]
    trainer: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """One line that rebuilds the case by hand."""
        return f"seed {self.seed}: CustomPDE(**{self.problem!r}).build_trainer(**{self.trainer!r})"


def _pick(r: random.Random, options, weights):
    """One of ``options`` with the given weights (``random.choices`` changed across versions)."""
    mark = r.random() * sum(weights)
    for option, weight in zip(options, weights, strict=True):
        mark -= weight
        if mark < 0:
            return option
    return options[-1]


def _number(r: random.Random, low: float, high: float) -> float:
    return round(low + (high - low) * r.random(), 3)


def generate(seed: int) -> Case:
    """The problem of ``seed``."""
    r = random.Random(seed)
    kind = _pick(r, ("time", "ode", "steady"), (0.6, 0.2, 0.2))
    n_space = {
        "ode": 0,
        "time": _pick(r, (1, 2), (0.7, 0.3)),
        "steady": _pick(r, (1, 2), (0.5, 0.5)),
    }[kind]
    space = ("x", "y")[:n_space]
    coordinates = list(space) + ([] if kind == "steady" else ["t"])
    domain: dict[str, tuple[float, float]] = {}
    for name in space:
        low = _pick(r, (0.0, -1.0, 0.5), (0.5, 0.3, 0.2))
        domain[name] = (low, round(low + _number(r, 0.5, 2.0), 3))
    if kind != "steady":
        domain["t"] = (0.0, _number(r, 0.5, 2.0))
    fields = r.sample(FIELDS, _pick(r, (1, 2, 3), (0.5, 0.35, 0.15)))
    parameters = {
        name: _number(r, 0.2, 1.5) * _pick(r, (1.0, -1.0), (0.7, 0.3))
        for name in r.sample(PARAMETERS, _pick(r, (0, 1, 2), (0.4, 0.4, 0.2)))
    }
    trainable = [name for name in parameters if r.random() < 0.4]
    unknown: dict[str, dict[str, Any]] = {}
    if r.random() < 0.15:  # a coefficient that varies over the domain
        inputs = r.sample(coordinates, r.randint(1, len(coordinates)))
        unknown["kappa"] = {"inputs": inputs, "positive": True, "initial": 0.3, "hidden": [6]}
    if r.random() < 0.1:  # a closure: a function of a field
        unknown["g"] = {"inputs": [fields[0]], "hidden": [6]}

    def derivative(name: str) -> str:
        order = _pick(r, (1, 2, 3, 4), (0.4, 0.35, 0.2, 0.05))
        letters = [r.choice(coordinates) for _ in range(order)]
        return f"{name}_{''.join(letters)}"

    def value() -> str:
        return _pick(r, (r.choice(fields), r.choice(coordinates)), (0.75, 0.25))

    def atom() -> str:
        return _pick(
            r, (r.choice(fields), derivative(r.choice(fields)), value()), (0.35, 0.5, 0.15)
        )

    def factor() -> str:
        form = _pick(
            r,
            ("plain", "power", "bounded", "growing", "guarded", "kink", "parameter power"),
            (0.45, 0.15, 0.15, 0.05, 0.12, 0.08, 0.06 if parameters else 0.0),
        )
        if form == "plain":
            return atom()
        if form == "power":
            return f"{atom()}^{_pick(r, (2, 3, 9), (0.6, 0.3, 0.1))}"
        if form == "parameter power":  # a parameter as the exponent, on a base that may be zero
            p = r.choice(list(parameters))
            return r.choice((f"max({atom()}, 0)^(1 + {p}^2)", f"(1 + {atom()}^2)^{p}"))
        if form == "bounded":
            return f"{r.choice(BOUNDED)}({_number(r, 0.3, 2.0)}*{atom()})"
        if form == "growing":
            return f"{r.choice(GROWING)}({_number(r, 0.2, 0.8)}*{value()})"
        if form == "guarded":
            inner = atom()
            return r.choice(
                (
                    f"log(1 + {inner}^2)",
                    f"sqrt(1 + {inner}^2)",
                    f"1/(1 + {inner}^2)",
                    f"(1 + {inner}^2)^1.5",
                    f"exp(-{inner}^2)",
                    f"(2 + sin({inner}))^(-1)",
                )
            )
        inner = atom()
        return r.choice(
            (
                f"abs({inner})",
                f"relu({inner})",
                f"max({inner}, 0.1)",
                f"min({inner}, {atom()})",
                f"sign({inner})*{inner}",
                f"heaviside({inner})*{inner}",
            )
        )

    def coefficient() -> str:
        names = list(parameters) + list(unknown)
        if names and r.random() < 0.5:
            return r.choice(names)
        return str(_number(r, 0.1, 1.5))

    equations = []
    for name in fields:
        if kind == "steady":
            lead = " + ".join(f"{name}_{c}{c}" for c in space)
        else:
            lead = f"{name}_{_pick(r, ('t', 'tt'), (0.8, 0.2))}"
        terms = [
            f"{coefficient()}*{'*'.join(factor() for _ in range(_pick(r, (1, 2, 3), (0.5, 0.35, 0.15))))}"
            for _ in range(r.randint(1, 4))
        ]
        signs = [_pick(r, (" + ", " - "), (0.5, 0.5)) for _ in terms]
        equations.append(lead + "".join(s + t for s, t in zip(signs, terms, strict=True)))
    # Every parameter and unknown function has to appear, or the problem refuses it.
    for extra in list(parameters) + list(unknown):
        alone = re.compile(rf"(?<![A-Za-z0-9_]){extra}(?![A-Za-z0-9_(])")
        if not any(alone.search(equation) for equation in equations):
            equations[0] += f" + {extra}*{fields[0]}"

    problem: dict[str, Any] = {
        "equations": equations,
        "fields": fields,
        "domain": domain,
        "field_weights": {name: _number(r, 0.5, 4.0) for name in fields},
    }
    if parameters:
        problem["parameters"] = parameters
    if trainable:
        problem["trainable_parameters"] = trainable
    if unknown:
        problem["unknown_functions"] = unknown
    if kind != "steady":
        shapes = ["1", "0.5"] + [f"sin({c})" for c in space] + ["*".join(space)] * bool(space)
        problem["initial_condition"] = {name: r.choice(shapes) for name in fields}
    if space:
        sides: list[dict[str, Any]] = [
            {"dirichlet": {"value": 0.0}},
            {"dirichlet": {"value": 0.3}},
            {"periodic": {}},
            {"neumann": {"value": 0.0}},
        ]
        if n_space == 1:
            sides.append({"dirichlet": {"left": "0.2"}})
        problem["boundary_conditions"] = {name: r.choice(sides) for name in fields}
    trainer = {
        "model": {
            "hidden_dims": r.choice(([12, 12], [10, 8, 6])),
            "layer_norm": r.random() < 0.3,
        },
        "normalize": r.random() < 0.3,
    }
    return Case(seed, problem, trainer)


# ------------------------------------------------------------------------- the engines
def build(case: Case, derivatives: str):
    """The case's problem and trainer; the same seed gives the same weights in every engine."""
    torch.manual_seed(case.seed)
    problem = dict(case.problem)
    pde = CustomPDE(problem.pop("equations"), **problem)
    trainer = pde.build_trainer("feedforward", derivatives=derivatives, **case.trainer, **SETTINGS)
    return pde, trainer


def _points(pde, n: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    low = torch.tensor([b[0] for b in pde.domain])
    high = torch.tensor([b[1] for b in pde.domain])
    t0, t1 = pde.time_domain
    x = low + (high - low) * (0.05 + 0.9 * torch.rand(n, pde.dimension, generator=generator))
    t = t0 + (t1 - t0) * (0.05 + 0.9 * torch.rand(n, 1, generator=generator))
    return x, t


def evaluate(case: Case, derivatives: str, specialize: str = "off") -> dict[str, Any]:
    """Residual, loss and gradient of the case by one engine.

    ``specialize`` is ``PINNRL_NATIVE_SPECIALIZE`` for the calls: ``"off"`` for the general
    kernel, ``"1"`` for the step compiled for this equation from its first call.
    """
    previous = os.environ.get("PINNRL_NATIVE_SPECIALIZE")
    os.environ["PINNRL_NATIVE_SPECIALIZE"] = specialize
    try:
        pde, trainer = build(case, derivatives)
        model = trainer.model
        x, t = _points(pde, 48, case.seed)
        residual = pde.compute_residual(model, x, t).detach()
        torch.manual_seed(1)
        losses = pde.compute_loss(model, x, t)
        weights = list(model.parameters()) + list(pde.trainable_parameters_iter())

        def flat(target, **options):
            grads = torch.autograd.grad(target, weights, allow_unused=True, **options)
            return torch.cat(
                [
                    (torch.zeros_like(w) if g is None else g).reshape(-1).double()
                    for g, w in zip(grads, weights, strict=True)
                ]
            )

        # the residual term alone: the conditions' terms weigh more and would hide it
        residual_gradient = flat(losses["residual"], retain_graph=True)
        gradient = flat(losses["total"])
        return {
            "residual": residual.double(),
            "loss": float(losses["total"].detach()),
            "residual_loss": float(losses["residual"].detach()),
            "gradient": gradient,
            "residual_gradient": residual_gradient,
            "kernel": bool(pde.native_active(model)),
            "specialized": type(losses["residual"].grad_fn).__name__ == "_ResidualStepBackward",
        }
    finally:
        if previous is None:
            del os.environ["PINNRL_NATIVE_SPECIALIZE"]
        else:
            os.environ["PINNRL_NATIVE_SPECIALIZE"] = previous


def gaps(reference: dict[str, Any], other: dict[str, Any]) -> dict[str, float]:
    """Relative distances of an engine's residual, loss and gradient from autograd's."""

    def relative(a: torch.Tensor, b: torch.Tensor) -> float:
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            return float("nan")
        return float((a - b).abs().max()) / max(float(a.abs().max()), 1e-30)

    return {
        "residual": relative(reference["residual"], other["residual"]),
        "loss": abs(reference["loss"] - other["loss"]) / max(abs(reference["loss"]), 1e-30),
        "residual_loss": abs(reference["residual_loss"] - other["residual_loss"])
        / max(abs(reference["residual_loss"]), 1e-30),
        "gradient": relative(reference["gradient"], other["gradient"]),
        "residual_gradient": relative(reference["residual_gradient"], other["residual_gradient"]),
    }


def compare(case: Case, specialize: str = "off") -> dict[str, Any]:
    """The kernel (general, or with the per-equation step) against autograd on one case."""
    reference = evaluate(case, "autograd")
    other = evaluate(case, "auto", specialize)
    return {
        **gaps(reference, other),
        "kernel": other["kernel"],
        "specialized": other["specialized"],
        "finite": bool(torch.isfinite(reference["residual"]).all()),
    }
