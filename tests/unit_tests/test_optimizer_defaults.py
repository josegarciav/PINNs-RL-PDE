"""The defaults of ``build_trainer`` follow the optimizer and the problem.

- ``lm`` and ``filter`` solve a dense system in the weights at every step. With the packaged
  network of 1.3 million weights their first step does not end, so with those optimizers
  the network and the points come from the ``least_squares:`` block of ``config.yaml``.
- The packaged weight decay and clipping of the gradient bias an identified parameter, so
  an inverse run takes the ``inverse_training:`` block: neither.
- Adam starts each network at the rate experiment D16 confirmed for it (the
  ``adam_learning_rate:`` block); a network without one keeps the packaged rate.
- A process unit's network form is scaled by default where experiment D17 found the scaled
  network more accurate.

Both apply wherever the caller names nothing else.
"""

from __future__ import annotations

import pytest
import torch
import yaml

from pinnrl import CustomPDE
from pinnrl.config import (
    ARCHITECTURES,
    DEFAULT_CONFIG_PATH,
    MODEL_KEYS,
    TRAINING_KEYS,
    device_for,
    set_adam_rate,
)
from pinnrl.pdes.catalog import from_catalog
from pinnrl.training.train import (
    choose_architecture,
    closing_lines,
    relax_for_inverse,
    size_for_least_squares,
)
from pinnrl.training.trainer import duration


def heat(**options) -> CustomPDE:
    return CustomPDE(
        "u_t - alpha*u_xx",
        domain={"x": (0, 1), "t": (0, 1)},
        parameters={"alpha": 0.1},
        initial_condition="sin(pi*x)",
        boundary_conditions={"dirichlet": 0.0},
        exact_solution="exp(-alpha*pi^2*t)*sin(pi*x)",
        **options,
    )


def points(trainer) -> tuple[int, int, int, int]:
    training = trainer.config.training
    return (
        training.batch_size,
        training.num_collocation_points,
        training.num_boundary_points,
        training.num_initial_points,
    )


def test_lm_takes_a_small_network_and_the_points_of_its_recipe():
    trainer = heat().build_trainer(optimizer="lm")
    model = trainer.config.model
    assert model.architecture == "feedforward"
    assert list(model.hidden_dims) == [32, 32, 32]
    assert model.layer_norm is False
    assert sum(p.numel() for p in trainer.model.parameters()) == 2241
    assert points(trainer) == (2000, 2000, 500, 500)


def test_filter_takes_the_same_network_and_small_batches():
    trainer = heat().build_trainer(optimizer="filter")
    assert trainer.config.model.architecture == "feedforward"
    assert list(trainer.config.model.hidden_dims) == [32, 32, 32]
    assert points(trainer) == (48, 48, 4, 8)


@pytest.mark.parametrize("optimizer", ["adam", "lbfgs", "adam_lbfgs"])
def test_the_other_optimizers_keep_the_packaged_defaults(optimizer):
    with open(DEFAULT_CONFIG_PATH) as f:
        packaged = yaml.safe_load(f)
    trainer = heat().build_trainer(optimizer=optimizer)
    assert trainer.config.model.architecture == "fourier"
    assert list(trainer.config.model.hidden_dims) == packaged["architectures"]["fourier"]["hidden_dims"]  # fmt: skip
    assert trainer.config.training.batch_size == packaged["training"]["batch_size"]


def test_what_the_call_names_is_kept():
    trainer = heat().build_trainer(
        optimizer="lm", batch_size=300, model={"layer_norm": True, "hidden_dims": [8, 8]}
    )
    assert list(trainer.config.model.hidden_dims) == [8, 8]
    assert trainer.config.model.layer_norm is True
    assert points(trainer) == (300, 2000, 500, 500)


def test_an_architecture_named_in_the_call_keeps_its_own_block():
    trainer = heat().build_trainer("fourier", optimizer="lm", model={"hidden_dims": [16, 16]})
    assert trainer.config.model.architecture == "fourier"
    assert trainer.config.model.layer_norm is True  # the fourier block's, not the small network's
    assert points(trainer) == (2000, 2000, 500, 500)


def test_an_architecture_named_by_the_problem_is_kept():
    trainer = heat(architecture="siren").build_trainer(optimizer="lm", model={"hidden_dims": [16]})
    assert trainer.config.model.architecture == "siren"


def test_feedforward_named_in_the_call_is_the_small_network():
    trainer = heat().build_trainer("feedforward", optimizer="lm")
    assert list(trainer.config.model.hidden_dims) == [32, 32, 32]
    assert trainer.config.model.layer_norm is False


def test_a_catalog_problem_follows_the_optimizer_too():
    trainer = from_catalog("heat").build_trainer(optimizer="lm")
    assert trainer.config.model.architecture == "feedforward"
    assert points(trainer) == (2000, 2000, 500, 500)


def test_a_config_file_without_the_block_keeps_its_own_values(tmp_path):
    with open(DEFAULT_CONFIG_PATH) as f:
        own = yaml.safe_load(f)
    del own["least_squares"]
    own["architectures"]["fourier"]["hidden_dims"] = [8, 8]
    own["training"]["batch_size"] = 64
    path = tmp_path / "own.yaml"
    path.write_text(yaml.safe_dump(own))
    trainer = heat().build_trainer(config_path=str(path), optimizer="lm")
    assert trainer.config.model.architecture == "fourier"
    assert list(trainer.config.model.hidden_dims) == [8, 8]
    assert trainer.config.training.batch_size == 64


def test_the_block_holds_only_known_names():
    with open(DEFAULT_CONFIG_PATH) as f:
        block = yaml.safe_load(f)["least_squares"]
    assert set(block) == {"architecture", "model", "lm", "filter"}
    assert block["architecture"] in yaml.safe_load(open(DEFAULT_CONFIG_PATH))["architectures"]
    assert set(block["model"]) <= MODEL_KEYS
    assert set(block["lm"]) <= TRAINING_KEYS
    assert set(block["filter"]) <= TRAINING_KEYS


def test_the_first_example_of_the_readme_trains():
    """Three lines after the problem: build, train, validate."""
    torch.manual_seed(0)
    pde = heat()
    trainer = pde.build_trainer(optimizer="lm")
    before = pde.validate(trainer.model)["l2_error"]
    trainer.train_steps(num_steps=8, resample_every=5)
    after = pde.validate(trainer.model)["l2_error"]
    assert after < 0.05 * before


def test_the_command_line_sizes_a_least_squares_run_the_same_way():
    with open(DEFAULT_CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    before = yaml.safe_dump(config)
    size_for_least_squares(config, "feedforward")  # the optimizer is adam: nothing changes
    assert yaml.safe_dump(config) == before
    config["training"]["optimizer"] = "lm"
    size_for_least_squares(config, "feedforward", named=["batch_size"])  # --batch-size was given
    assert config["architectures"]["feedforward"]["hidden_dims"] == [32, 32, 32]
    assert config["architectures"]["feedforward"]["layer_norm"] is False
    assert config["training"]["num_collocation_points"] == 2000
    assert config["training"]["batch_size"] == yaml.safe_load(before)["training"]["batch_size"]
    with open(DEFAULT_CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    config["training"]["optimizer"] = "filter"
    size_for_least_squares(config, "fourier")  # another architecture keeps its own block
    assert config["architectures"]["fourier"] == yaml.safe_load(before)["architectures"]["fourier"]
    assert config["training"]["batch_size"] == 48
    own = {"training": {"optimizer": "lm", "batch_size": 64}}
    size_for_least_squares(own, "feedforward")  # a file without the block
    assert own == {"training": {"optimizer": "lm", "batch_size": 64}}


def test_the_command_line_chooses_an_architecture_when_none_is_named(monkeypatch):
    with open(DEFAULT_CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    assert choose_architecture(config, "heat") == "fourier"  # the problem's own
    own = config["pde_configs"]["burgers"]["architecture"]
    assert choose_architecture(config, "Burgers Equation") == own  # by its display name
    for optimizer in ("lm", "filter"):
        config["training"]["optimizer"] = optimizer
        assert choose_architecture(config, "heat") == "feedforward"  # the small dense solve
    spec = {"equations": "u_t - u_xx", "architecture": "siren"}
    assert choose_architecture(config, None, spec) == "siren"  # a spec that names one keeps it
    assert choose_architecture(config, None, {"equations": "u_t - u_xx"}) == "feedforward"
    config["training"]["optimizer"] = "adam"
    assert choose_architecture(config, None, {"equations": "u_t - u_xx"}) == "fourier"
    bare = {"training": {"optimizer": "lm"}}  # a config file without the least_squares block
    assert choose_architecture(bare, "heat") == "fourier"

    # --arch is no longer required: the parser accepts a run without it
    from pinnrl.training import train

    seen = {}

    def stop(yaml_config, pde_name, arch_type, *rest, **more):
        seen["architecture"] = arch_type
        raise SystemExit(0)

    monkeypatch.setattr(train, "build_config_dict", stop)
    monkeypatch.setattr("sys.argv", ["pinnrl-train", "--pde", "heat", "--optimizer", "lm"])
    with pytest.raises(SystemExit) as stopped:
        train.main()
    assert stopped.value.code == 0 and seen["architecture"] == "feedforward"
    monkeypatch.setattr("sys.argv", ["pinnrl-train", "--pde", "heat", "--arch", "resnet"])
    with pytest.raises(SystemExit):
        train.main()
    assert seen["architecture"] == "resnet"


def test_a_double_precision_run_leaves_the_apple_gpu(recwarn):
    mps, cpu, cuda = torch.device("mps"), torch.device("cpu"), torch.device("cuda")
    assert device_for(mps, "lm") == cpu and device_for(mps, "filter") == cpu  # float64 by default
    assert device_for(mps, "adam", "float64") == cpu
    assert len(recwarn) == 0  # a default device is replaced without a word
    assert device_for(mps, "adam") == mps and device_for(mps, "lm", "float32") == mps
    assert device_for(cuda, "lm") == cuda and device_for(cpu, "lm") == cpu
    with pytest.warns(UserWarning, match="no float64"):
        assert device_for(mps, "lm", named=True) == cpu  # a device that was asked for: said


# ------------------------------------------------------------------ inverse runs
def regularization(trainer) -> tuple[float, float]:
    return trainer.config.training.weight_decay, trainer.config.training.gradient_clipping


def packaged() -> dict:
    with open(DEFAULT_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def test_a_forward_run_keeps_the_packaged_decay_and_clipping():
    trainer = heat().build_trainer("feedforward")
    assert trainer.config.training.mode == "forward"
    assert regularization(trainer) == (packaged()["training"]["optimizer_config"]["weight_decay"], 1.0)  # fmt: skip
    assert regularization(trainer)[0] > 0


def test_an_inverse_run_takes_no_decay_and_no_clipping():
    trainer = heat(trainable_parameters=["alpha"]).build_trainer("feedforward")
    assert trainer.config.training.mode == "inverse"
    assert regularization(trainer) == (0.0, 0.0)
    assert regularization(heat().build_trainer("feedforward", mode="inverse")) == (0.0, 0.0)


@pytest.mark.parametrize(
    "named, expected",
    [
        ({"weight_decay": 1e-4}, (1e-4, 0.0)),
        ({"gradient_clipping": 0.5}, (0.0, 0.5)),
        ({"optimizer_config": {"weight_decay": 2e-4}}, (2e-4, 0.0)),
        ({"optimizer_config": {"learning_rate": 1e-3}}, (0.0, 0.0)),
    ],
)
def test_what_an_inverse_run_names_is_kept(named, expected):
    trainer = heat(trainable_parameters=["alpha"]).build_trainer("feedforward", **named)
    assert regularization(trainer) == expected


def test_an_inverse_run_from_a_file_without_the_block_keeps_its_values(tmp_path):
    own = packaged()
    del own["inverse_training"]
    own["training"]["optimizer_config"]["weight_decay"] = 3e-4
    own["training"]["gradient_clipping"] = 0.7
    path = tmp_path / "own.yaml"
    path.write_text(yaml.safe_dump(own))
    trainer = heat(trainable_parameters=["alpha"]).build_trainer("feedforward", config_path=str(path))  # fmt: skip
    assert regularization(trainer) == (3e-4, 0.7)


def test_the_command_line_relaxes_an_inverse_run_the_same_way():
    config = packaged()
    relax_for_inverse(config)
    assert config["training"]["optimizer_config"]["weight_decay"] == 0.0
    assert config["training"]["gradient_clipping"] == 0.0
    config = packaged()
    relax_for_inverse(config, named=["weight_decay"])  # --weight-decay was given
    assert config["training"]["optimizer_config"]["weight_decay"] == packaged()["training"]["optimizer_config"]["weight_decay"]  # fmt: skip
    assert config["training"]["gradient_clipping"] == 0.0
    own = {"training": {"optimizer_config": {"weight_decay": 3e-4}}}
    relax_for_inverse(own)  # a file without the block
    assert own == {"training": {"optimizer_config": {"weight_decay": 3e-4}}}


def test_the_inverse_block_holds_only_what_is_documented():
    assert packaged()["inverse_training"] == {"weight_decay": 0.0, "gradient_clipping": 0.0}


# ------------------------------------------------------------------ Adam's rate per network (D16)
def test_adam_starts_each_network_at_its_measured_rate():
    rates = packaged()["adam_learning_rate"]
    default = packaged()["training"]["optimizer_config"]["learning_rate"]
    for name in ARCHITECTURES:
        trainer = heat().build_trainer(name)
        assert trainer.config.training.learning_rate == rates.get(name, default), name
        assert trainer.optimizer.param_groups[0]["initial_lr"] == rates.get(name, default), name


@pytest.mark.parametrize(
    "named", [{"learning_rate": 1e-3}, {"optimizer_config": {"learning_rate": 1e-3}}]
)
def test_a_rate_the_call_names_is_kept(named):
    assert heat().build_trainer("feedforward", **named).config.training.learning_rate == 1e-3


@pytest.mark.parametrize("optimizer", ["lbfgs", "adam_lbfgs", "lm"])
def test_the_measured_rates_are_for_adam_alone(optimizer):
    trainer = heat().build_trainer("feedforward", optimizer=optimizer)
    assert trainer.config.training.learning_rate == packaged()["training"]["optimizer_config"]["learning_rate"]  # fmt: skip


def test_a_config_file_without_the_rates_keeps_its_own(tmp_path):
    own = packaged()
    del own["adam_learning_rate"]
    own["training"]["optimizer_config"]["learning_rate"] = 3e-3
    path = tmp_path / "own.yaml"
    path.write_text(yaml.safe_dump(own))
    trainer = heat().build_trainer("feedforward", config_path=str(path))
    assert trainer.config.training.learning_rate == 3e-3


def test_the_command_line_takes_the_same_rates():
    config = packaged()
    set_adam_rate(config, config["training"], "feedforward", named=False)
    assert config["training"]["optimizer_config"]["learning_rate"] == packaged()["adam_learning_rate"]["feedforward"]  # fmt: skip
    for name, named, optimizer in (("feedforward", True, "adam"), ("feedforward", False, "lbfgs"), ("siren", False, "adam")):  # fmt: skip
        config = packaged()
        config["training"]["optimizer"] = optimizer
        set_adam_rate(config, config["training"], name, named=named)  # --lr given, L-BFGS, no entry
        assert config["training"] == {**packaged()["training"], "optimizer": optimizer}


def test_the_rates_are_for_packaged_networks_and_leave_siren_out():
    rates = packaged()["adam_learning_rate"]
    assert set(rates) <= set(ARCHITECTURES)
    assert all(0 < float(rate) < 1 for rate in rates.values())
    assert "siren" not in rates  # D16: no rate passed its rule; the contract test keeps it open


# ------------------------------------------------------------------ what a run says at its end
def test_a_duration_is_written_for_a_person():
    assert duration(29.0214170) == "29 s"
    assert duration(119.4) == "119 s"
    assert duration(204.0) == "3.4 min"


def test_the_command_line_closes_with_the_error_and_the_unknowns():
    forward = heat()
    lines = closing_lines(forward, forward.build_trainer(optimizer="lm").model)
    assert len(lines) == 1 and lines[0].startswith("Relative L2 error against the exact solution: ")
    inverse = heat(trainable_parameters=["alpha"])
    lines = closing_lines(inverse, inverse.build_trainer("feedforward", model={"hidden_dims": [8]}).model)  # fmt: skip
    assert lines[1] == "Identified: alpha = 0.1"
    unknown = CustomPDE("u_t - u_xx", domain={"x": (0, 1), "t": (0, 1)}, initial_condition="sin(pi*x)", boundary_conditions={"dirichlet": 0.0})  # fmt: skip
    assert closing_lines(unknown, unknown.build_trainer(optimizer="lm").model) == []


# ------------------------------------------------------- a unit's form scaled by default (D17)
#: D17's verdict, and its addendum's for the counter-current dryer: the forms scaled by default.
SCALED = {"DryingDroplet": True, "FallingFilmEvaporator": True, "SprayDryer": True, "CounterCurrentDryer": True}  # fmt: skip


def unit_form(name):
    from pinnrl import process

    unit = getattr(process, name)()
    return unit.custom_pde() if name == "SprayDryer" else unit.custom_pde(60.0)


@pytest.mark.parametrize("name", SCALED)
def test_a_units_form_is_scaled_where_d17_found_it_more_accurate(name):
    form = unit_form(name)
    assert form.normalize is SCALED[name]
    small = {"model": {"hidden_dims": [8]}}
    assert form.build_trainer("feedforward", **small).model.scaled is SCALED[name]
    assert form.build_trainer("feedforward", normalize=not SCALED[name], **small).model.scaled is not SCALED[name]  # fmt: skip


def test_the_default_is_part_of_the_problems_text():
    spec = unit_form("DryingDroplet").to_dict()
    assert spec["normalize"] is True
    assert CustomPDE.from_dict(spec).normalize is True
    del spec["normalize"]  # a spec written before the key: unscaled, as it was
    assert CustomPDE.from_dict(spec).normalize is False
    assert (
        heat().normalize is False and heat(normalize=True).build_trainer("feedforward").model.scaled
    )


@pytest.mark.parametrize("flag, scaled", [((), True), (("--normalize",), True), (("--no-normalize",), False)])  # fmt: skip
def test_the_command_line_follows_the_problems_default(tmp_path, monkeypatch, flag, scaled):
    import sys

    from pinnrl.training import train as cli

    path = tmp_path / "droplet.yaml"
    path.write_text(yaml.safe_dump(unit_form("DryingDroplet").to_dict()))
    seen = {}

    def stop(config_dict, *args, **kwargs):
        seen["bounds"] = config_dict["model"].get("input_bounds")
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_training", stop)
    monkeypatch.setattr(sys, "argv", ["pinnrl-train", "--pde-file", str(path), "--arch", "feedforward", "--epochs", "1", *flag])  # fmt: skip
    with pytest.raises(SystemExit):
        cli.main()
    assert (seen["bounds"] is not None) is scaled
