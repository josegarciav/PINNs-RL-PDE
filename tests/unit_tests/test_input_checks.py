"""A mistake in a name or a form is refused with a message that says what to write.

Before these checks a misspelt argument or option was ignored: ``inital_condition=...``
built a problem without an initial condition, ``lr=1e-4`` trained at the default rate.
"""

import warnings

import pytest

from pinnrl import CustomPDE
from pinnrl.config import ARCHITECTURES, MODEL_KEYS, TRAINING_BLOCKS, TRAINING_KEYS, unknown_names

DOMAIN = {"x": (0.0, 1.0), "t": (0.0, 1.0)}


def _heat(equations="u_t - alpha*u_xx", **more):
    spec = dict(
        domain=DOMAIN,
        parameters={"alpha": 0.1},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": {"value": 0.0}},
    )
    return CustomPDE(equations, **{**spec, **more})


def test_the_message_names_the_closest_known_name_and_lists_them_all():
    text = unknown_names("option", ["valeu", "lr", "zzz"], ["value", "learning_rate", "left"])
    assert "'valeu' (did you mean 'value'?)" in text
    assert "'lr' (did you mean 'learning_rate'?)" in text  # a short name people type
    assert "'zzz';" in text  # nothing close: no guess
    assert text.endswith("known: learning_rate, left, value")
    assert text == (  # the whole message, as a user reads it
        "unknown option 'valeu' (did you mean 'value'?), 'lr' (did you mean 'learning_rate'?), "
        "'zzz'; known: learning_rate, left, value"
    )


@pytest.mark.parametrize(
    "argument, meant",
    [
        ("inital_condition", "initial_condition"),
        ("boundry_conditions", "boundary_conditions"),
        ("exact", "exact_solution"),
        ("parameter", "parameters"),
    ],
)
def test_a_misspelt_argument_of_the_problem_is_refused(argument, meant):
    with pytest.raises(TypeError, match=f"unknown argument '{argument}' .did you mean '{meant}'"):
        _heat(**{argument: "x"})


def test_a_description_with_a_misspelt_key_is_refused_too():
    spec = _heat().to_dict()
    spec["exact_solutoin"] = "x"
    with pytest.raises(TypeError, match="did you mean 'exact_solution'"):
        CustomPDE.from_dict(spec)
    assert CustomPDE.from_dict(_heat().to_dict()).fields == ("u",)  # its own description passes


def test_an_equation_with_an_equals_sign_says_how_to_write_it():
    with pytest.raises(
        ValueError, match=r"holds an '='.*every term on one side: u_t - \(alpha\*u_xx\)"
    ):
        _heat("u_t = alpha*u_xx")
    pde = _heat("u_t - alpha*u_xx + relu(x - 0.5)*0")  # other expressions are untouched
    assert pde.time_order == 1


def test_a_function_the_expressions_do_not_have_is_named():
    with pytest.raises(ValueError, match="Unknown function 'sinc' in 'sinc.x.'; available: .*tanh"):
        _heat(initial_condition="sinc(x)")


def test_a_function_called_on_numbers_gives_its_value():
    """SymPy prints ``sqrt(2)`` and ``atan2(1, 1)`` as calls on numbers; they are evaluated as such."""
    import math

    import torch

    from pinnrl.pdes.symbolic import compile_expression

    f = compile_expression("sqrt(2)*sin(pi*x) + atan2(1, 1) + max(x, 0.5)", fields=(), coordinates=("x",))  # fmt: skip
    x = torch.tensor([0.25, 0.75], dtype=torch.float64)
    expected = [math.sqrt(2) * math.sin(math.pi * v) + math.pi / 4 + max(v, 0.5) for v in (0.25, 0.75)]  # fmt: skip
    assert torch.allclose(
        f({"x": x}, like=x), torch.tensor(expected, dtype=torch.float64), atol=1e-6
    )


def test_the_message_offers_every_function_an_equation_may_call_and_the_docs_list_them():
    """The list in the message, the parser and the docs' table agree (found by mutation testing, T6)."""
    import re
    from pathlib import Path

    with pytest.raises(ValueError) as refused:
        _heat(initial_condition="sinc(x)")
    offered = str(refused.value).split("available: ")[1].split(", ")
    two = {"atan2", "min", "max"}  # the functions of two arguments
    for name in offered:  # each one works in an equation
        call = f"{name}(x, 0.5)" if name in two else f"{name}(0.5*x)"
        _heat(initial_condition=f"{call}*0 + sin(pi*x)")
    table = Path(__file__).resolve().parents[2] / "docs" / "custom_equations.md"
    row = next(line for line in table.read_text().splitlines() if "`pi` |" in line)
    documented = re.search(r"`([a-z0-9 ]+)`, `pi`", row).group(1).split()
    assert sorted(offered) == sorted(documented)


@pytest.mark.parametrize(
    "equation, more, hint",
    [
        ("u_t - alpha*uxx", {}, "For a derivative of 'u' write 'u_xx', not 'uxx'"),
        (
            "v_t - alpha*u_xx",
            {},
            "'v_t' reads as a derivative of 'v', which is not one of the fields",
        ),
        (
            "u_t - alpha*u_xx",
            {"initial_condition": "t*sin(pi*x)"},
            "appear in initial_condition .*initial_condition is a function of space alone",
        ),
    ],
)
def test_a_name_that_is_not_a_parameter_gets_a_hint(equation, more, hint):
    with pytest.raises(ValueError, match=hint):
        _heat(equation, **more)


def test_a_missing_parameter_without_a_likely_mistake_keeps_the_plain_message():
    with pytest.raises(
        ValueError, match=r"Parameters \['beta'\] appear in the equations"
    ) as raised:
        _heat("u_t - beta*u_xx")
    assert "derivative" not in str(raised.value)


def test_a_number_is_a_constant_condition():
    pde = _heat(initial_condition=0.0, boundary_conditions={"dirichlet": 3.0})
    assert pde.boundary_conditions == {"dirichlet": {"value": 3.0}}
    assert pde._ic["u"].text == "0.0"
    per_field = _heat(boundary_conditions={"u": {"dirichlet": 2}})
    assert per_field.boundary_conditions == {"u": {"dirichlet": {"value": 2.0}}}
    assert _heat(fields="u").fields == ("u",)  # one field named by a string


def test_the_form_of_the_domain_and_of_the_conditions_is_checked():
    with pytest.raises(TypeError, match="domain maps each coordinate to its interval"):
        CustomPDE("u_t - u_xx", domain=[(0, 1), (0, 1)])
    with pytest.raises(TypeError, match="boundary_conditions maps a kind to its options"):
        _heat(boundary_conditions="dirichlet")
    with pytest.raises(TypeError, match="boundary condition 'dirichlet' takes a mapping"):
        _heat(boundary_conditions={"dirichlet": "zero"})
    with pytest.raises(ValueError, match="'dirichlet': unknown option 'val' .did you mean 'value'"):
        _heat(boundary_conditions={"dirichlet": {"val": 3.0}})


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"architecture": "fourrier"}, "unknown architecture 'fourrier' .did you mean 'fourier'"),
        ({"lr": 1e-4}, "unknown training option 'lr' .did you mean 'learning_rate'"),
        ({"epochs": 5, "banana": True}, "'epochs' .did you mean 'num_epochs'.., 'banana';"),
        ({"model": {"hidden": [8]}}, "unknown model option 'hidden' .did you mean 'hidden_dims'"),
        ({"early_stopping": {"enable": False}}, "'enable' .did you mean 'enabled'"),
        ({"lm": {"last_layers": "solved"}}, "'last_layers' .did you mean 'last_layer'"),
        ({"loss_weights": {"residul": 1.0}}, "'residul' .did you mean 'residual'"),
    ],
)
def test_a_misspelt_option_of_the_trainer_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        _heat().build_trainer(**{"architecture": "feedforward", **arguments})


def test_true_or_false_switches_a_block_that_can_be_switched():
    small = {"model": {"hidden_dims": [8]}}
    assert (
        _heat().build_trainer("feedforward", early_stopping=False, **small).early_stopping_enabled
        is False
    )
    assert (
        _heat().build_trainer("feedforward", early_stopping=True, **small).early_stopping_enabled
        is True
    )
    with pytest.raises(TypeError, match="'lm' takes a mapping"):
        _heat().build_trainer("feedforward", lm=False, **small)


def test_the_lists_of_names_cover_the_packaged_defaults():
    import yaml

    from pinnrl.config import DEFAULT_CONFIG_PATH

    with open(DEFAULT_CONFIG_PATH) as f:
        defaults = yaml.safe_load(f)
    assert set(defaults["training"]) <= TRAINING_KEYS
    for block, keys in TRAINING_BLOCKS.items():
        assert set(defaults["training"].get(block) or {}) <= keys, block
    assert set(defaults["architectures"]) == set(ARCHITECTURES)
    for name, entry in defaults["architectures"].items():
        assert set(entry) <= MODEL_KEYS, name


def test_early_stopping_says_that_it_stopped():
    trainer = _heat().build_trainer(
        "feedforward",
        model={"hidden_dims": [8]},
        num_epochs=40,
        batch_size=16,
        num_collocation_points=16,
        num_boundary_points=8,
        num_initial_points=8,
        validation_frequency=1,
        early_stopping={"enabled": True, "patience": 2, "min_delta": 1e9},
    )
    with pytest.warns(UserWarning, match="stopped early, at epoch 3 of 40.*early_stopping=False"):
        trainer.train()
    quiet = _heat().build_trainer(
        "feedforward",
        model={"hidden_dims": [8]},
        num_epochs=3,
        batch_size=16,
        num_collocation_points=16,
        num_boundary_points=8,
        num_initial_points=8,
        early_stopping=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        quiet.train()
