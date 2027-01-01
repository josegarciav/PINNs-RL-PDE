"""The compiled engines against autograd on random equations (roadmap T2).

``equation_generator.generate(seed)`` writes a problem as a user would; here the kernel's
residual, loss and gradient have to equal autograd's on each of them, for the general kernel
and for the step compiled per equation. The last tests plant a defect in each engine and
ask that the same comparison catches it.

``PINNRL_GENERATED=N`` runs the first ``N`` seeds through both engines instead of the
default counts (each new equation compiles a step once, a few seconds).
"""

import itertools
import os
import re

import pytest

from pinnrl import native
from pinnrl.native import specialize
from pinnrl.neural_networks import PINNModel

from . import equation_generator as generator

if os.environ.get("PINNRL_REQUIRE_NATIVE") and not native.available():  # CI: never skip silently
    pytest.fail(f"the native kernel must build here: {native.unavailable_reason()}")
pytestmark = pytest.mark.skipif(not native.available(), reason=str(native.unavailable_reason()))

_MORE = int(os.environ.get("PINNRL_GENERATED", "0"))
GENERAL = range(_MORE or 60)  # no compilation: a tenth of a second each

#: Largest relative distance from autograd. Float32 rounding gives 4.4e-05 at most on the
#: first 400 seeds with the general kernel (310 of them reach it) and 5.8e-05 with the step
#: (the 219 time-dependent problems of the first 300 seeds and the 83 steady ones of the first
#: 500); a defect gives a distance of order one.
TOLERANCE = 3e-4
MEASURES = ("residual", "residual_loss", "loss", "gradient", "residual_gradient")


def _step_expected(case) -> bool:
    """Where the step compiled per equation applies: no function of a field to identify."""
    return "g" not in case.problem.get("unknown_functions", {})


def _first(n, wanted):
    """The first ``n`` seeds whose problem satisfies ``wanted``."""
    seeds = (seed for seed in itertools.count() if wanted(generator.generate(seed)))
    return list(itertools.islice(seeds, n))


#: Seeds for the step: a compilation each, kept in the kernel's cache afterwards.
SPECIALIZED = _first(_MORE or 10, _step_expected)

_PARAMETER_POWER = re.compile(r"\^\(1 \+ \w+\^2\)|\)\^[A-Za-z_]\w*")


def _parameter_power(case) -> bool:
    """A parameter as an exponent (item 17: SymPy's derivative of ``b**n`` is 0/0 at ``b = 0``)."""
    return any(_PARAMETER_POWER.search(e) for e in case.problem["equations"])


_TRAINED_EXPONENT = re.compile(r"max\([^()]*, 0\)\^\(1 \+ (\w+)\^2\)")


def _trained_exponent_on_zero(case) -> bool:
    """A trained exponent on a base that is zero in places: ``b**n log b`` is then 0 times -inf."""
    trained = set(case.problem.get("trainable_parameters", ()))
    return any(
        name in trained for e in case.problem["equations"] for name in _TRAINED_EXPONENT.findall(e)
    )


def _assert_equal(case, out):
    assert out["finite"], case.text
    for what in MEASURES:
        assert out[what] < TOLERANCE, f"{what} is {out[what]:.1e} from autograd's on {case.text}"


def _distance(out) -> float:
    return max(out[what] for what in MEASURES)


# ------------------------------------------------------------------------ the generator
def test_a_seed_always_gives_the_same_problem():
    assert generator.generate(11).problem == generator.generate(11).problem
    assert generator.generate(11).trainer == generator.generate(11).trainer
    # the same on every machine and Python version: one problem written down
    assert generator.generate(0).problem["equations"] == [
        "w_xx - k1*atan(1.252*w)*log(1 + w^2)*x - beta*erf(0.866*w_xx)*x"
    ]


def test_the_generator_writes_every_kind_it_names():
    """Counted on 300 seeds, so that a change of the generator cannot narrow it in silence."""
    seen = dict.fromkeys(
        (
            "ode",
            "steady",
            "two space dimensions",
            "several fields",
            "order four",
            "letters out of order",
            "second order in time",
            "trainable parameter",
            "unknown function of the coordinates",
            "closure",
            "kink",
            "a power above eight",
            "a parameter as an exponent",
            "scaled network",
            "layer normalization",
            "condition on one side",
            "periodic sides",
            "neumann sides",
        ),
        0,
    )
    derivative = re.compile(rf"\b(?:{'|'.join(generator.FIELDS)})_([xyt]+)\b")
    for seed in range(300):
        case = generator.generate(seed)
        problem, text = case.problem, " ".join(case.problem["equations"])
        letters = derivative.findall(text)
        sides = list(problem.get("boundary_conditions", {}).values())
        unknown = problem.get("unknown_functions", {})
        seen["ode"] += set(problem["domain"]) == {"t"}
        seen["steady"] += "t" not in problem["domain"]
        seen["two space dimensions"] += "y" in problem["domain"]
        seen["several fields"] += len(problem["fields"]) > 1
        seen["order four"] += any(len(name) == 4 for name in letters)
        seen["letters out of order"] += any(list(name) != sorted(name) for name in letters)
        seen["second order in time"] += "tt" in letters
        seen["trainable parameter"] += bool(problem.get("trainable_parameters"))
        seen["unknown function of the coordinates"] += "kappa" in unknown
        seen["closure"] += "g" in unknown
        seen["kink"] += any(f in text for f in ("abs(", "relu(", "max(", "min(", "sign("))
        seen["a power above eight"] += "^9" in text
        seen["a parameter as an exponent"] += _parameter_power(case)
        seen["scaled network"] += case.trainer["normalize"]
        seen["layer normalization"] += case.trainer["model"]["layer_norm"]
        seen["condition on one side"] += any("left" in str(side) for side in sides)
        seen["periodic sides"] += any("periodic" in side for side in sides)
        seen["neumann sides"] += any("neumann" in side for side in sides)
    assert min(seen.values()) >= 20, seen


# -------------------------------------------------------------------------- the engines
@pytest.mark.parametrize("seed", GENERAL)
def test_the_general_kernel_equals_autograd(seed):
    case = generator.generate(seed)
    _assert_equal(case, generator.compare(case))


@pytest.mark.parametrize("seed", SPECIALIZED)
def test_the_step_compiled_for_an_equation_equals_autograd(seed):
    case = generator.generate(seed)
    out = generator.compare(case, specialize="1")
    assert out["specialized"], f"the step was not compiled for {case.text}"
    _assert_equal(case, out)


@pytest.mark.parametrize("seed", _first(4, lambda case: _step_expected(case) and _parameter_power(case)))  # fmt: skip
def test_the_step_equals_autograd_with_a_parameter_as_an_exponent(seed):
    case = generator.generate(seed)
    out = generator.compare(case, specialize="1")
    assert out["specialized"], f"the step was not compiled for {case.text}"
    _assert_equal(case, out)


@pytest.mark.parametrize("seed", _first(2, lambda case: _step_expected(case) and _trained_exponent_on_zero(case)))  # fmt: skip
def test_the_step_equals_autograd_with_a_trained_exponent_on_a_base_that_is_zero(seed):
    case = generator.generate(seed)
    out = generator.compare(case, specialize="1")
    assert out["specialized"], f"the step was not compiled for {case.text}"
    _assert_equal(case, out)


@pytest.mark.parametrize("seed", _first(12, lambda case: not _step_expected(case)))
def test_where_the_step_does_not_apply_the_result_is_still_autograds(seed):
    case = generator.generate(seed)
    out = generator.compare(case, specialize="1")
    assert not out["specialized"]
    _assert_equal(case, out)


# ------------------------------------------------------------------- planted defects
def _kernel_cases(n):
    """The first ``n`` generated problems whose residual the general kernel computes."""
    found = []
    for seed in range(200):
        case = generator.generate(seed)
        if generator.evaluate(case, "auto")["kernel"]:
            found.append(case)
        if len(found) == n:
            return found
    raise AssertionError("too few generated problems reach the kernel")


def _jets_off_by_one_per_cent(only_highest: bool):
    original = PINNModel.jets

    def jets(self, x, derivatives=()):
        out = original(self, x, derivatives)
        if out is None or not out[1]:
            return out
        u, du = out
        wrong = [max(du, key=len)] if only_highest else list(du)
        return u, {**du, **{key: 1.01 * du[key] for key in wrong}}

    return jets


def test_every_derivative_of_the_kernel_one_per_cent_off_is_caught_on_each_problem(monkeypatch):
    """Measured on 60 problems: caught on all of them."""
    cases = _kernel_cases(12)
    monkeypatch.setattr(PINNModel, "jets", _jets_off_by_one_per_cent(only_highest=False))
    for case in cases:
        assert _distance(generator.compare(case)) > TOLERANCE, case.text


def test_one_derivative_of_the_kernel_one_per_cent_off_is_caught(monkeypatch):
    """The highest derivative alone. Where its term is a small part of the residual the
    defect does not show: measured on 60 problems, it is caught on 46."""
    cases = _kernel_cases(12)
    monkeypatch.setattr(PINNModel, "jets", _jets_off_by_one_per_cent(only_highest=True))
    caught = [_distance(generator.compare(case)) > TOLERANCE for case in cases]
    assert sum(caught) >= len(caught) // 2, caught


def _plant(monkeypatch, defect):
    original = specialize.residual_code

    def planted(*args, **kwargs):
        code = original(*args, **kwargs)
        if code is None:
            return None
        changed = defect(code)
        assert changed != code, "the defect was not planted"
        return changed

    monkeypatch.setattr(specialize, "residual_code", planted)


def test_a_residual_of_the_generated_code_one_per_cent_off_is_caught(monkeypatch):
    """Every residual times 1.01: the residual term of the loss is 2 % off, whatever else."""
    _plant(
        monkeypatch,
        lambda code: re.sub(r"const float r(\d+) = m\[", r"const float r\1 = 1.01f * m[", code),
    )
    for seed in SPECIALIZED[:2]:
        case = generator.generate(seed)
        out = generator.compare(case, specialize="1")
        assert out["specialized"], case.text
        assert out["residual_loss"] == pytest.approx(0.0201, rel=0.02), case.text


def test_an_adjoint_left_out_of_the_generated_code_is_caught(monkeypatch):
    """The loss is right and its gradient is not: the first stream's adjoint is dropped.

    Measured on the ten seeds of the step: caught on each, by 6e-04 at the least.
    """
    _plant(monkeypatch, lambda code: re.sub(r"\n\s*G\[[^\n]*", "", code, count=1))
    for seed in SPECIALIZED[:3]:
        case = generator.generate(seed)
        out = generator.compare(case, specialize="1")
        assert out["specialized"], case.text
        assert out["residual_loss"] < TOLERANCE, case.text  # the value is untouched
        assert out["residual_gradient"] > TOLERANCE, case.text
