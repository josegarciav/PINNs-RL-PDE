"""The defaults of ``build_trainer`` follow the optimizer.

``lm`` and ``filter`` solve a dense system in the weights at every step. With the packaged
network of 1.3 million weights their first step does not end, so with those optimizers the
network and the points come from the ``least_squares:`` block of ``config.yaml``, wherever
the caller names nothing else.
"""

from __future__ import annotations

import pytest
import torch
import yaml

from pinnrl import CustomPDE
from pinnrl.config import DEFAULT_CONFIG_PATH, MODEL_KEYS, TRAINING_KEYS
from pinnrl.pdes.catalog import from_catalog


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
