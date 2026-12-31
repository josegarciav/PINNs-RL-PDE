"""Contracts of the equations, samplers, optimizers and process units (roadmap T1).

One property per test, run on every entry of a registry:

- equations: ``pinnrl.pdes.catalog.CATALOG``;
- samplers: ``pinnrl.config.SAMPLERS``;
- optimizers: ``pinnrl.config.OPTIMIZERS``;
- process units: every class of ``pinnrl.process`` with a network form (``custom_pde``);
- the functions of a text equation: ``pinnrl.pdes.symbolic.TORCH_FUNCTIONS``.

A new entry is picked up without a line changed here and has to meet the same contract.
``test_contracts.py`` holds the architectures; ``test_catalog.py`` holds the two older
properties of an equation (a finite residual; the exact solution satisfies the equation
and the initial condition).
"""

import functools
import inspect
import random

import numpy as np
import pytest
import torch
import yaml

import pinnrl.process as process
from pinnrl import CustomPDE, native
from pinnrl.config import OPTIMIZERS, SAMPLERS
from pinnrl.pdes.catalog import CATALOG, from_catalog
from pinnrl.pdes.symbolic import _FUNCTION_ALIASES, TORCH_FUNCTIONS, compile_expression

KEYS = sorted(CATALOG)
EXACT = [key for key in KEYS if CATALOG[key].get("exact_solution")]
SMALL = dict(
    num_collocation_points=128,
    batch_size=128,
    num_boundary_points=32,
    num_initial_points=32,
    early_stopping={"enabled": False},
)

needs_kernel = pytest.mark.skipif(not native.available(), reason=str(native.unavailable_reason()))


class _Exact(torch.nn.Module):
    """A 'network' that returns the exact solution."""

    def __init__(self, pde):
        super().__init__()
        self.pde = pde

    def forward(self, inp):
        d = self.pde.dimension
        return self.pde.exact_solution(inp[:, :d], inp[:, d:])


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def _bounds(pde):
    lo = torch.tensor([b[0] for b in pde.domain])
    hi = torch.tensor([b[1] for b in pde.domain])
    return lo, hi, float(pde.time_domain[0]), float(pde.time_domain[1])


def _points(pde, n=64, seed=0):
    """Points off the faces: a closed form with a root or a logarithm can be singular there."""
    g = torch.Generator().manual_seed(seed)
    lo, hi, t0, t1 = _bounds(pde)
    x = lo + (hi - lo) * (0.05 + 0.9 * torch.rand(n, pde.dimension, generator=g))
    t = t0 + (t1 - t0) * (0.05 + 0.9 * torch.rand(n, 1, generator=g))
    return x, t


def _net(pde, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(pde.config.input_dim, 8),
        torch.nn.Tanh(),
        torch.nn.Linear(8, pde.config.output_dim),
    )


# ---------------------------------------------------------------------------- equations
@pytest.mark.parametrize("key", EXACT)
def test_the_whole_loss_vanishes_on_the_exact_solution(key):
    """Its boundary and initial conditions are those of the solution, not only its equation."""
    pde = from_catalog(key)
    x, t = _points(pde)
    losses = pde.compute_loss(_Exact(pde), x, t)
    scale = max(float(pde.exact_solution(x, t).abs().max()), 1.0) ** 2
    for term in ("residual", "boundary", "initial", "total"):
        assert float(losses[term].detach()) < 1e-8 * scale, term


@pytest.mark.parametrize("key", KEYS)
def test_the_text_spec_rebuilds_the_same_problem(key):
    """``to_dict``, a YAML file and ``from_dict`` give the same residual and the same loss."""
    pde = from_catalog(key)
    again = CustomPDE.from_dict(yaml.safe_load(yaml.safe_dump(pde.to_dict())))
    net = _net(pde)
    x, t = _points(pde, n=32)
    first, second = pde.compute_residual(net, x, t), again.compute_residual(net, x, t)
    torch.testing.assert_close(second, first, rtol=0, atol=0)
    _seed(0)
    loss = pde.compute_loss(net, x, t)["total"].detach()
    _seed(0)
    assert float(again.compute_loss(net, x, t)["total"].detach()) == float(loss)


#: Catalog entries the compiled kernel does not take, which then run by autograd. None today:
#: an entry added here is a decision, not an accident.
NOT_COMPILED: set[str] = set()


def _pair(key):
    """The same problem and network with autograd and with the kernel."""
    out = []
    for mode in ("autograd", "native"):
        torch.manual_seed(0)
        pde = from_catalog(key)
        trainer = pde.build_trainer(
            "feedforward", model={"hidden_dims": [12, 12]}, derivatives=mode, **SMALL
        )
        out.append((pde, trainer))
    return out


@needs_kernel
@pytest.mark.parametrize("key", KEYS)
def test_the_compiled_residual_and_gradient_equal_autograd(key):
    (pde_a, tr_a), (pde_n, tr_n) = _pair(key)
    assert not pde_a.native_active(tr_a.model)
    assert pde_n.native_active(tr_n.model) == (key not in NOT_COMPILED)
    x, t = _points(pde_a)
    r_a = pde_a.compute_residual(tr_a.model, x, t).detach()
    r_n = pde_n.compute_residual(tr_n.model, x, t).detach()
    assert float((r_a - r_n).abs().max()) < 1e-4 * float(r_a.abs().max())
    _seed(1)
    loss_a = pde_a.compute_loss(tr_a.model, x, t)["total"]
    _seed(1)
    loss_n = pde_n.compute_loss(tr_n.model, x, t)["total"]
    assert float(loss_n.detach()) == pytest.approx(float(loss_a.detach()), rel=1e-4)
    grads_a = torch.autograd.grad(loss_a, list(tr_a.model.parameters()), allow_unused=True)
    grads_n = torch.autograd.grad(loss_n, list(tr_n.model.parameters()), allow_unused=True)
    largest = max(float(g.abs().max()) for g in grads_a if g is not None)
    for g_a, g_n in zip(grads_a, grads_n, strict=True):
        assert (g_a is None) == (g_n is None)
        if g_a is not None:
            assert float((g_a - g_n).abs().max()) < 1e-3 * largest


@needs_kernel
@pytest.mark.parametrize("key", KEYS)
def test_compiled_training_steps_equal_autograd(key):
    """The trainer's own step: the same losses with the kernel as without it."""
    (_, tr_a), (_, tr_n) = _pair(key)
    _seed(2)
    losses_a = tr_a.train_steps(num_steps=3)["loss"]
    _seed(2)
    losses_n = tr_n.train_steps(num_steps=3)["loss"]
    assert losses_n == pytest.approx(losses_a, rel=1e-3)


# ----------------------------------------------------------------------------- samplers
def _sample(key, strategy, n, seed=3):
    """``n`` points of a new problem, with a network for the samplers that read a residual."""
    _seed(seed)
    pde = from_catalog(key)
    x, t = pde.generate_collocation_points(n, strategy=strategy, model=_net(pde, seed))
    return pde, x, t


def _one_dimension_only(key, strategy) -> bool:
    return strategy == "adaptive" and len(set(CATALOG[key]["domain"]) - {"t"}) > 1


@pytest.mark.parametrize("strategy", SAMPLERS)
@pytest.mark.parametrize("key", KEYS)
def test_a_sampler_returns_the_points_asked_for_inside_the_domain(key, strategy):
    if _one_dimension_only(key, strategy):  # the documented limit, said in words
        with pytest.raises(ValueError, match="1-D PDEs only; use 'residual_based'"):
            _sample(key, strategy, 37)
        return
    pde, x, t = _sample(key, strategy, 37)  # 37: not a square, a cube or a multiple of a batch
    lo, hi, t0, t1 = _bounds(pde)
    assert x.shape == (37, pde.dimension) and t.shape == (37, 1)
    assert x.dtype == t.dtype == torch.float32
    assert torch.isfinite(x).all() and torch.isfinite(t).all()
    assert bool((x >= lo).all() and (x <= hi).all())
    assert bool((t >= t0).all() and (t <= t1).all())


@pytest.mark.parametrize("strategy", SAMPLERS)
@pytest.mark.parametrize("key", KEYS)
def test_the_same_seed_gives_the_same_points(key, strategy):
    if _one_dimension_only(key, strategy):
        pytest.skip("this sampler takes one space dimension")
    _, x, t = _sample(key, strategy, 37)
    _, x_again, t_again = _sample(key, strategy, 37)
    assert torch.equal(x, x_again) and torch.equal(t, t_again)


@pytest.mark.parametrize("strategy", SAMPLERS)
@pytest.mark.parametrize("key", KEYS)
def test_no_quarter_of_an_axis_is_left_without_points(key, strategy):
    """Also the samplers that follow the residual: they keep a share for the whole domain."""
    if _one_dimension_only(key, strategy):
        pytest.skip("this sampler takes one space dimension")
    pde, x, t = _sample(key, strategy, 400)
    lo, hi, t0, t1 = _bounds(pde)
    columns = [(x[:, i], float(lo[i]), float(hi[i])) for i in range(pde.dimension)]
    if t1 > t0:  # a steady problem has one time
        columns.append((t[:, 0], t0, t1))
    for values, low, high in columns:
        quarter = ((values - low) / (high - low) * 4).floor().clamp(0, 3).long()
        assert torch.bincount(quarter, minlength=4).min() > 0


# --------------------------------------------------------------------------- optimizers
#: One problem of each kind: an equation in time, an ordinary equation, a steady equation
#: in two space dimensions, a system.
KINDS = ("heat", "logistic", "poisson", "reaction_diffusion_pair")

#: Steps of the short runs below. One L-BFGS step is up to twenty evaluations of the loss;
#: the filter overshoots in its first dozen steps on ``poisson`` and is back under the start
#: by twenty-five.
STEPS = {"lbfgs": 3, "filter": 25}


def _steps(optimizer: str) -> int:
    return STEPS.get(optimizer, 12)


def _weights(trainer) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1).clone() for p in trainer.model.parameters()])


def _run(optimizer, key):
    """The user's path, kept small: ``build_trainer(optimizer=...)`` and a few steps."""
    _seed(0)
    trainer = from_catalog(key).build_trainer(
        optimizer=optimizer, model={"hidden_dims": [16, 16]}, **SMALL
    )
    start = _weights(trainer)
    losses = trainer.train_steps(num_steps=_steps(optimizer))["loss"]
    return losses, float((_weights(trainer).double() - start.double()).abs().max())


_run_once = functools.lru_cache(maxsize=None)(_run)


@pytest.mark.parametrize("key", KINDS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_an_optimizer_lowers_the_loss_on_every_kind_of_problem(optimizer, key):
    losses, moved = _run_once(optimizer, key)
    assert len(losses) == _steps(optimizer)
    assert all(np.isfinite(losses))
    assert min(losses[-3:]) < losses[0]
    assert moved > 0.0


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_same_seed_gives_the_same_run(optimizer):
    assert _run(optimizer, "heat") == _run_once(optimizer, "heat")


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_an_optimizer_moves_an_unknown_coefficient_towards_its_value(optimizer):
    """An inverse problem: the equation's own parameter is trained with the network."""
    _seed(1)
    pde = CustomPDE(
        "u_t - alpha*u_xx",
        domain={"x": (0, 1), "t": (0, 1)},
        parameters={"alpha": 0.05},
        trainable_parameters=["alpha"],
        parameter_initial_guesses={"alpha": 0.5},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": 0.0},
        exact_solution="exp(-alpha*pi^2*t)*sin(pi*x)",
    )
    pde.generate_synthetic_observations(n_points=100, noise_std=0.005, seed=1)
    trainer = pde.build_trainer(optimizer=optimizer, model={"hidden_dims": [16, 16]}, **SMALL)
    assert float(pde.get_parameter("alpha").detach()) == pytest.approx(0.5)
    trainer.train_steps(num_steps=_steps(optimizer))
    alpha = float(pde.get_parameter("alpha").detach())
    assert np.isfinite(alpha) and abs(alpha - 0.05) < 0.45


# ------------------------------------------------------------------------ process units
UNITS = {
    name: getattr(process, name)
    for name in process.__all__
    if inspect.isclass(getattr(process, name)) and hasattr(getattr(process, name), "custom_pde")
}

#: What a network form asks for, by the argument's name: a horizon of one minute.
ARGUMENTS = {"t_max": 60.0}


def _form(name):
    """The unit as it is built without arguments, and its network form."""
    unit = UNITS[name]()
    parameters = inspect.signature(unit.custom_pde).parameters.values()
    required = [p.name for p in parameters if p.default is p.empty]
    missing = sorted(set(required) - set(ARGUMENTS))
    assert not missing, f"give ARGUMENTS a value for {missing}"
    return unit, unit.custom_pde(**{key: ARGUMENTS[key] for key in required})


def test_the_units_with_a_network_form_are_found():
    assert set(UNITS) >= {
        "CounterCurrentDryer",
        "DryingDroplet",
        "FallingFilmEvaporator",
        "SprayDryer",
    }


@pytest.mark.parametrize("name", sorted(UNITS))
def test_a_unit_builds_without_arguments_and_its_form_has_a_finite_loss(name):
    _, pde = _form(name)
    assert len(pde.fields) >= 1 and pde.config.output_dim == len(pde.fields)
    net = _net(pde)
    x, t = pde.generate_collocation_points(32)
    residual = pde.compute_residual(net, x, t)
    assert residual.shape == (32, len(pde.fields)) and torch.isfinite(residual).all()
    total = pde.compute_loss(net, x, t)["total"]
    assert torch.isfinite(total)
    total.backward()  # the graph reaches the network
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("name", sorted(UNITS))
def test_the_form_of_a_unit_can_be_written_as_text(name):
    _, pde = _form(name)
    spec = yaml.safe_load(yaml.safe_dump(pde.to_dict()))
    assert len(spec["equations"]) == len(pde.fields)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("name", sorted(UNITS))
def test_the_scaled_form_of_a_unit_trains_with_every_optimizer(name, optimizer):
    """With ``normalize=True``: the fields are in physical units (kelvin next to a mass ratio).

    Without it a short run does not always lower the loss; three forms are scaled by default
    since experiment D17, and the counter-current dryer's is not.
    """
    _seed(0)
    _, pde = _form(name)
    trainer = pde.build_trainer(
        optimizer=optimizer, model={"hidden_dims": [16, 16]}, normalize=True, **SMALL
    )
    losses = trainer.train_steps(num_steps=_steps(optimizer))["loss"]
    assert all(np.isfinite(losses))
    assert min(losses[-3:]) < losses[0]


# --------------------------------------------------------- the text of an equation
#: How a function is written when its name in the list is SymPy's (``Abs`` is ``abs``).
WRITTEN = {sympy_name: written for written, sympy_name in _FUNCTION_ALIASES.items()}
TWO_ARGUMENTS = {"atan2", "Min", "Max"}
#: An argument between 0.2 and 0.7, for the functions that are not defined everywhere.
INSIDE = "0.2 + 0.5*{0}^2/(1 + {0}^2)"
NOT_EVERYWHERE = {"log", "sqrt", "asin", "acos"}


@pytest.mark.parametrize("name", sorted(TORCH_FUNCTIONS))
def test_a_function_of_the_list_works_in_an_equation(name):
    """On a batch of points of both signs, with the value the tensor function gives."""
    form = INSIDE if name in NOT_EVERYWHERE else "{0}"
    arguments = [form.format(a) for a in (["u", "x"] if name in TWO_ARGUMENTS else ["u"])]
    text = f"{WRITTEN.get(name, name)}({', '.join(arguments)})"
    expression = compile_expression(text, ["u"], ["x", "t"])
    generator = torch.Generator().manual_seed(0)
    values = {
        "u": torch.randn(16, 1, generator=generator),
        "x": torch.randn(16, 1, generator=generator),
    }
    inside = {a: 0.2 + 0.5 * v**2 / (1 + v**2) for a, v in values.items()}
    given = inside if name in NOT_EVERYWHERE else values
    expected = TORCH_FUNCTIONS[name](*(given[a] for a in ("u", "x")[: len(arguments)]))
    torch.testing.assert_close(expression(values, values["u"]), expected, rtol=1e-6, atol=1e-6)


def test_the_letters_of_a_derivative_name_it_in_any_order():
    """``u_xy`` and ``u_yx`` in one equation are one derivative, asked for once."""
    domain = {"x": (0.0, 1.0), "y": (0.0, 1.0), "t": (0.0, 1.0)}
    both = CustomPDE("u_t - u_xy - u_yx - u_xyx*u_yxx", domain=domain, initial_condition="x*y")
    once = CustomPDE("u_t - 2*u_xy - u_xxy^2", domain=domain, initial_condition="x*y")

    def asked(pde):  # each derivative once, whatever the order of its letters
        return [(name, tuple(sorted(letters))) for name, letters in pde._equations[0].derivatives]

    assert asked(both) == asked(once) and len(set(asked(both))) == len(asked(both))
    net = _net(both)
    x, t = _points(both, n=16)
    first = both.compute_residual(net, x, t).detach()
    torch.testing.assert_close(
        once.compute_residual(net, x, t).detach(), first, rtol=1e-5, atol=1e-6
    )
