#!/usr/bin/env python3
"""Headless training script for PINNs-RL-PDE.

Launched by the dashboard or CLI (``pinnrl-train``). Reads config.yaml, accepts
PDE/architecture and hyperparameter overrides via CLI arguments, and runs
training to completion in a run folder under ``paths.results_dir`` (``./runs/``
by default). :func:`load_run` rebuilds a finished run.
"""

import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

from pinnrl.config import (
    ARCHITECTURES,
    DEFAULT_CONFIG_PATH,
    Config,
    ModelConfig,
    RLConfig,
    TrainingConfig,
    device_for,
    resolve_device,
    set_adam_rate,
)
from pinnrl.neural_networks import PINNModel
from pinnrl.pdes.custom import CustomPDE
from pinnrl.pdes.pde_base import PDEConfig, periodic_sides
from pinnrl.pdes.registry import PDE_SPECS, get_pde_spec
from pinnrl.training.trainer import PDETrainer


def _apply_well_dataset_defaults(config: dict, dataset_cfg: dict) -> dict:
    """Overlay a Well-dataset block onto the config in place.

    Always sets ``pde.observation_data`` to the Well spec. With
    ``use_defaults`` (the default) it also overwrites the PDE domain,
    dimension and input/output dims (and the model's input/output dims)
    with the registry entry's values, clears the time domain so the PDE
    spans the time range of the observations it loads, and sets
    ``training.mode`` to ``dataset_cfg["mode"]`` when given (an explicit
    ``--mode``), else to the entry's ``recommended_mode``. No-op when
    ``dataset_cfg`` has no ``name``.
    """
    from pinnrl.datasets import get_entry

    name = dataset_cfg.get("name")
    if not name:
        return config
    entry = get_entry(name)

    pde_block = config.setdefault("pde", {})
    pde_block["observation_data"] = {
        "source": "well",
        "name": name,
        "split": dataset_cfg.get("split", "train"),
        "n_traj": int(dataset_cfg.get("n_traj", 1)),
        "n_points": int(dataset_cfg.get("n_points", 4096)),
        "seed": int(dataset_cfg.get("seed", 0)),
        "base": dataset_cfg.get("base"),
        "n_steps": dataset_cfg.get("n_steps"),
    }

    if dataset_cfg.get("use_defaults", True):
        # Picking a Well dataset is an explicit "I want THIS dataset's
        # defaults" — overwrite the PDE shape fields the analytical config
        # populated, since they no longer match the data we'll fit.
        pde_block["domain"] = [list(b) for b in entry.domain]
        # The PDE takes the time range of the observations it loads: the
        # registry cannot know it, since trajectory length can differ by file.
        pde_block["time_domain"] = None
        pde_block["dimension"] = entry.n_spatial_dims
        pde_block["input_dim"] = entry.default_input_dim
        pde_block["output_dim"] = entry.default_output_dim
        model_block = config.setdefault("model", {})
        model_block["input_dim"] = entry.default_input_dim
        model_block["output_dim"] = entry.default_output_dim
        # An explicit mode (e.g. --mode inverse alongside --dataset) wins;
        # otherwise the dataset's recommended mode replaces config.yaml's.
        training_block = config.setdefault("training", {})
        training_block["mode"] = dataset_cfg.get("mode") or entry.recommended_mode
    return config


def build_config_dict(
    yaml_config,
    pde_name,
    arch_type,
    use_rl=False,
    epochs=None,
    dataset=None,
    custom=None,
    normalize=False,
    conditions="loss",
):
    """Build a full config dict from yaml base + overrides.

    Args:
        yaml_config: Parsed ``config.yaml``.
        pde_name: PDE key or display name (resolved through the registry);
            ignored when ``custom`` is given.
        custom: A user-defined equation spec (the dict form of
            :class:`~pinnrl.pdes.custom.CustomPDE`, e.g. a parsed
            ``--pde-file``). The PDE block is built from it and kept under
            ``pde.custom`` so :func:`create_pde` and :func:`load_run` rebuild it.
        arch_type: Architecture key from the ``architectures:`` block.
        use_rl: Enable the experimental RL bandit sampler.
        epochs: Optional override of ``training.num_epochs``.
        normalize: Non-dimensionalize the network: ``model.input_bounds`` from
            the domain, and ``output_offset`` / ``output_scale`` from a custom
            spec's ``scales`` (see :class:`~pinnrl.pdes.custom.CustomPDE`).
        conditions: ``"built_in"`` puts the initial and boundary data into the
            network's output (``model.conditions``; see
            :meth:`~pinnrl.pdes.pde_base.PDEBase.build_in`); ``"loss"`` keeps them
            as terms of the loss.
        dataset: Optional Well dataset block, e.g.
            ``{"name": "active_matter", "split": "train", "n_traj": 1,
            "n_points": 4096, "seed": 0, "base": None,
            "use_defaults": True}``. When supplied, registry defaults are
            overlaid on the PDE/model blocks before training starts.

    Returns:
        The config dict: a deep copy of ``yaml_config`` (the input is not
        modified) with new ``pde``, ``model`` and ``pde_type`` entries.
    """
    config = copy.deepcopy(yaml_config)

    if custom is not None:
        pde = CustomPDE.from_dict(custom)
        pde_name, pde_key = pde.config.name, "custom"
        pde_config = {  # plain lists: the run snapshot must stay yaml.safe_load-able
            "domain": [list(axis) for axis in pde.config.domain],
            "time_domain": list(pde.config.time_domain),
            "parameters": dict(pde.config.parameters),
            "boundary_conditions": pde.config.boundary_conditions,
            "initial_condition": pde.config.initial_condition,
            "exact_solution": pde.config.exact_solution,
            "dimension": pde.config.dimension,
            "input_dim": pde.config.input_dim,
            "output_dim": pde.config.output_dim,
            "custom": pde.to_dict(),
        }
    else:
        spec = get_pde_spec(pde_name)
        pde_name, pde_key = spec.display_name, spec.key
        # Copies, so the new pde/model blocks share no lists or dicts with the
        # input or with the pde_configs/architectures blocks they came from.
        pde_config = copy.deepcopy(yaml_config.get("pde_configs", {}).get(pde_key, {}))
    arch_config = copy.deepcopy(yaml_config.get("architectures", {}).get(arch_type, {}))

    if epochs is not None:
        config["training"]["num_epochs"] = epochs

    config["rl"]["enabled"] = use_rl

    config["pde"] = {
        "name": pde_name,
        "domain": pde_config.get("domain"),
        "time_domain": pde_config.get("time_domain"),
        "parameters": pde_config.get("parameters", {}),
        "boundary_conditions": pde_config.get("boundary_conditions", {}),
        "initial_condition": pde_config.get("initial_condition", {}),
        "exact_solution": pde_config.get("exact_solution", {}),
        "dimension": pde_config.get("dimension", 1),
        "input_dim": pde_config.get("input_dim", 2),
        "output_dim": pde_config.get("output_dim", 1),
        "architecture": arch_type,
    }
    if "custom" in pde_config:
        config["pde"]["custom"] = pde_config["custom"]

    hidden_dim = arch_config.get("hidden_dim", 128)
    if "hidden_dims" in arch_config:
        hidden_dim = arch_config["hidden_dims"][0]

    config["model"] = {
        "architecture": arch_type,
        "input_dim": pde_config.get("input_dim", 2),
        "hidden_dim": hidden_dim,
        "output_dim": pde_config.get("output_dim", 1),
        "num_layers": arch_config.get("num_layers", len(arch_config.get("hidden_dims", [128] * 4))),
        **arch_config,
    }

    config["pde_type"] = pde_key

    if dataset:
        _apply_well_dataset_defaults(config, dataset)

    if conditions != "loss":
        config["model"]["conditions"] = conditions
    if conditions == "built_in":
        # Periodic sides hold exactly: the network sees cosines and sines of those axes.
        if custom is not None:
            around = pde.periodic_inputs()
        elif config["pde"]["domain"] is not None and periodic_sides(
            config["pde"]["boundary_conditions"]
        ):
            around = [
                [float(axis), float(lo), float(hi)]
                for axis, (lo, hi) in enumerate(config["pde"]["domain"])
            ]
        else:
            around = []
        if around:
            config["model"]["periodic"] = around
    if normalize and config["pde"]["domain"] is not None:
        bounds = [[float(lo), float(hi)] for lo, hi in config["pde"]["domain"]]
        t0, t1 = (float(v) for v in (config["pde"]["time_domain"] or (0.0, 1.0)))
        bounds.append([t0, t1] if t1 > t0 else [t0, t0 + 1.0])
        config["model"]["input_bounds"] = bounds
        if custom is not None:
            fields = list(custom.get("fields") or ["u"])
            scales = {
                k: (v if isinstance(v, (list, tuple)) else [0.0, v])
                for k, v in (custom.get("scales") or {}).items()
            }
            config["model"]["output_offset"] = [float(scales.get(f, [0.0, 1.0])[0]) for f in fields]
            config["model"]["output_scale"] = [float(scales.get(f, [0.0, 1.0])[1]) for f in fields]

    return config


def closing_lines(pde, model) -> list[str]:
    """What a run found, in a line each: the error where it can be known, and the unknowns."""
    lines = []
    if getattr(pde, "has_exact_solution", False):
        error = pde.validate(model)["l2_error"]
        lines.append(f"Relative L2 error against the exact solution: {error:.2e}")
    found = pde.get_trainable_parameter_values()
    if found:
        lines.append("Identified: " + ", ".join(f"{name} = {value:.6g}" for name, value in found.items()))  # fmt: skip
    return lines


def size_for_least_squares(yaml_config: dict, architecture: str, named=()) -> None:
    """With the optimizer ``lm`` or ``filter``: the ``least_squares:`` block over the sizes.

    Both solve a dense system in the weights at every step, so the points of the block
    replace those of ``training:`` and its ``model`` replaces keys of its ``architecture``
    (3 x 32 without layer normalization for ``feedforward``). Another architecture keeps its
    own block; what the caller ``named`` is kept, and so is everything in a config file that
    has no ``least_squares:`` block.
    """
    training = yaml_config.setdefault("training", {})
    block = yaml_config.get("least_squares") or {}
    optimizer = training.get("optimizer")
    if optimizer not in ("lm", "filter") or not block:
        return
    for key, value in (block.get(optimizer) or {}).items():
        if key not in named:
            training[key] = value
    if architecture == block.get("architecture"):
        own = yaml_config.setdefault("architectures", {}).setdefault(architecture, {})
        own.update(block.get("model") or {})


def choose_architecture(yaml_config: dict, pde_name: str | None, custom: dict | None = None) -> str:
    """The architecture of a run that names none.

    - A custom spec that names one: that one.
    - With the optimizer ``lm`` or ``filter``: the one of the ``least_squares:`` block
      (``feedforward``), whose dense solve the packaged Fourier-feature network does not fit.
    - Otherwise the problem's own, from its ``pde_configs`` block, and ``fourier`` when it
      names none.
    """
    if custom is not None and custom.get("architecture"):
        return str(custom["architecture"])
    block = yaml_config.get("least_squares") or {}
    if yaml_config.get("training", {}).get("optimizer") in ("lm", "filter"):
        if block.get("architecture"):
            return str(block["architecture"])
    own = None
    if custom is None and pde_name is not None:
        key = get_pde_spec(pde_name).key
        own = (yaml_config.get("pde_configs", {}).get(key) or {}).get("architecture")
    return str(own or "fourier")


def relax_for_inverse(yaml_config: dict, named=()) -> None:
    """For an inverse run: the ``inverse_training:`` block over the ``training:`` block.

    The packaged weight decay and clipping of the gradient are for a forward fit; in an
    inverse run both bias the identified parameter. What the caller ``named`` is kept, and
    so is everything in a config file that has no ``inverse_training:`` block.
    """
    training = yaml_config.setdefault("training", {})
    relaxed = yaml_config.get("inverse_training") or {}
    if "weight_decay" in relaxed and "weight_decay" not in named:
        training.setdefault("optimizer_config", {})["weight_decay"] = relaxed["weight_decay"]
    if "gradient_clipping" in relaxed and "gradient_clipping" not in named:
        training["gradient_clipping"] = relaxed["gradient_clipping"]


def create_pde(config_dict, device):
    """Create the PDE described by a ``build_config_dict`` result.

    In inverse mode with trainable parameters but no observation data,
    synthetic noisy observations are generated (``inverse.obs_points``,
    ``obs_noise``, ``obs_seed``; defaults 200, 0.01, 0).
    """
    training_cfg = config_dict["training"]
    pde_cfg = config_dict["pde"]

    if pde_cfg.get("custom"):
        pde = CustomPDE.from_dict(
            pde_cfg["custom"],
            device=device,
            training=TrainingConfig.from_dict(training_cfg),
            trainable_parameters=list(pde_cfg.get("trainable_parameters", []) or []),
            parameter_initial_guesses=dict(pde_cfg.get("parameter_initial_guesses", {}) or {}),
            observation_data=pde_cfg.get("observation_data"),
        )
        # A normalized run scales the loss terms by the field scales too.
        pde._normalized = config_dict.get("model", {}).get("input_bounds") is not None
        pde.derivatives = config_dict.get("model", {}).get("derivatives", "auto")
        return _attach_synthetic_observations(pde, config_dict)
    pde_cls = get_pde_spec(pde_cfg["name"]).cls

    pde_config = PDEConfig(
        name=pde_cfg["name"],
        domain=pde_cfg["domain"],
        time_domain=pde_cfg["time_domain"],
        parameters=pde_cfg.get("parameters", {}),
        boundary_conditions=pde_cfg["boundary_conditions"],
        initial_condition=pde_cfg["initial_condition"],
        exact_solution=pde_cfg["exact_solution"],
        dimension=pde_cfg["dimension"],
        device=device,
        training=TrainingConfig.from_dict(training_cfg),
        trainable_parameters=list(pde_cfg.get("trainable_parameters", []) or []),
        parameter_initial_guesses=dict(pde_cfg.get("parameter_initial_guesses", {}) or {}),
        observation_data=pde_cfg.get("observation_data"),
    )

    pde = pde_cls(config=pde_config)
    pde.derivatives = config_dict.get("model", {}).get("derivatives", "auto")
    return _attach_synthetic_observations(pde, config_dict)


def _attach_synthetic_observations(pde, config_dict):
    """Inverse mode without observations: generate noisy ones from the exact solution."""
    mode = config_dict["training"].get("mode", "forward")
    inverse_cfg = config_dict.get("inverse", {})
    has_unknowns = pde.config.trainable_parameters or getattr(pde, "unknown_functions", None)
    sensors = getattr(pde, "sensors", [])
    if sensors and any(s.values is None for s in sensors):
        pde.observe(seed=int(inverse_cfg.get("obs_seed", 0)))  # each sensor's own noise
    elif mode == "inverse" and pde.observation_data is None and has_unknowns and not sensors:
        if not pde.has_exact_solution:
            raise ValueError(
                f"{pde.config.name}: an inverse run needs measurements and this problem has "
                "none. Give it sensors with records (`sensors:` in the specification), a file "
                "of observations (`--obs-path`), or an `exact_solution` to draw synthetic "
                "ones from."
            )
        n_obs = int(inverse_cfg.get("obs_points", 200))
        noise = float(inverse_cfg.get("obs_noise", 0.01))
        seed = int(inverse_cfg.get("obs_seed", 0))
        pde.generate_synthetic_observations(n_points=n_obs, noise_std=noise, seed=seed)
    return pde


def build_model(config_dict, device):
    """Build the PINNModel described by a ``build_config_dict`` result.

    Returns:
        ``(model, config)`` with the model on ``device`` and the
        :class:`~pinnrl.config.Config` it was built from.
    """
    arch_type = config_dict["model"]["architecture"]
    config_obj = Config()
    config_obj.device = device
    config_obj.model = ModelConfig.from_architecture(
        arch_type,
        config_dict["architectures"].get(arch_type, {}),
        input_dim=config_dict["model"]["input_dim"],
        output_dim=config_dict["model"]["output_dim"],
    )
    for key in ("input_bounds", "output_scale", "output_offset", "conditions", "periodic"):
        if config_dict["model"].get(key) is not None:
            setattr(config_obj.model, key, config_dict["model"][key])
    config_obj.training = TrainingConfig.from_dict(config_dict["training"])
    model = PINNModel(config=config_obj, device=device).to(device)
    model.native_values = config_dict["model"].get("derivatives", "auto") != "autograd"
    return model, config_obj


def load_run(run_dir, device=None):
    """Rebuild the PDE and trained model of a finished run.

    Reads the run's ``config.yaml`` snapshot and ``final_model.pt`` and goes
    through the same builders as :func:`run_training`, so the result matches
    what was trained. The PDE is the forward problem at the configured (true)
    parameters, so its exact solution is the reference even for inverse runs;
    observation data is not reloaded (a Well run's snapshot records the time
    window its observations covered). The weights of a custom problem's
    unknown functions (``unknown_functions.pt``) are restored, so
    ``pde.evaluate_unknown`` gives the identified function.

    Args:
        run_dir: Run folder written by :func:`run_training`.
        device: Torch device; defaults to CPU.

    Returns:
        ``(pde, model, config_dict)`` with the model in eval mode.
    """
    device = device or torch.device("cpu")
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        config_dict = yaml.safe_load(f)
    pde_only = {
        **config_dict,
        "pde": {
            **config_dict["pde"],
            "observation_data": None,
            "trainable_parameters": [],
            "parameter_initial_guesses": {},
        },
    }
    pde_only["training"] = {**config_dict["training"], "mode": "forward"}
    pde = create_pde(pde_only, device)
    model, _ = build_model(config_dict, device)
    if config_dict["model"].get("conditions") == "built_in":
        pde.build_in(model)
    model.load_state_dict(torch.load(run_dir / "final_model.pt", map_location=device))
    model.eval()
    unknowns_path = run_dir / "unknown_functions.pt"
    if unknowns_path.exists() and getattr(pde, "unknown_functions", None):
        pde.load_unknown_state_dict(torch.load(unknowns_path, map_location=device))
    return pde, model, config_dict


def run_name(subject: str, architecture: str, rl_enabled: bool, when=None) -> str:
    """Directory name of a run: ``<YYYYMMDD>_<HHMMSS>_<subject>_<architecture>_<rl|no_rl>``.

    ``subject`` is the PDE display name or the Well dataset name.
    """
    stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{subject}_{architecture}_{'rl' if rl_enabled else 'no_rl'}"


def parse_run_name(name: str):
    """Split a :func:`run_name` back into its parts.

    Returns:
        ``{"started": "YYYY-MM-DD HH:MM:SS", "subject", "architecture", "rl"}``,
        or ``None`` when ``name`` does not follow the format. Subjects may
        contain underscores (``active_matter``); architecture names do not.
    """
    if name.endswith("_no_rl"):
        rest, rl = name[: -len("_no_rl")], False
    elif name.endswith("_rl"):
        rest, rl = name[: -len("_rl")], True
    else:
        return None
    parts = rest.split("_", 2)
    if len(parts) < 3 or not (parts[0].isdigit() and len(parts[0]) == 8):
        return None
    if not (parts[1].isdigit() and len(parts[1]) == 6) or "_" not in parts[2]:
        return None
    subject, architecture = parts[2].rsplit("_", 1)
    date, clock = parts[0], parts[1]
    started = f"{date[:4]}-{date[4:6]}-{date[6:]} {clock[:2]}:{clock[2:4]}:{clock[4:]}"
    return {"started": started, "subject": subject, "architecture": architecture, "rl": rl}


def run_training(config_dict, device):
    """Run a full training session.

    Creates ``<paths.results_dir>/<timestamp>_<pde name or dataset>_<arch>_<rl|no_rl>``,
    writes the ``config.yaml`` snapshot there and trains into it. On failure
    the error is recorded in ``metadata.json`` (``status: failed``) and re-raised.
    """
    arch_type = config_dict["model"]["architecture"]
    pde_name = config_dict["pde"]["name"]
    rl_enabled = config_dict["rl"]["enabled"]

    # Experiment directory
    obs = config_dict.get("pde", {}).get("observation_data") or {}
    dataset_tag = obs.get("name") if isinstance(obs, dict) and obs.get("source") == "well" else None
    experiment_name = run_name(dataset_tag or pde_name, arch_type, rl_enabled)
    experiment_dir = Path(config_dict["paths"]["results_dir"]) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # The config snapshot is what load_run() rebuilds the run from. Everything
    # else in the run dir (.running, metadata.json, weights, plots) is the
    # trainer's job.
    snapshot_path = experiment_dir / "config.yaml"
    with open(snapshot_path, "w") as f:
        yaml.dump(config_dict, f)

    print(f"Experiment: {experiment_name}")
    print(f"Directory: {experiment_dir}")

    try:
        # Create PDE
        pde = create_pde(config_dict, device)
        if config_dict["pde"].get("time_domain") is None:
            # The window came from the observations (a Well run): record it, since
            # load_run() rebuilds the PDE without loading them.
            snapshot = {**config_dict, "pde": {**config_dict["pde"]}}
            snapshot["pde"]["time_domain"] = [float(t) for t in pde.time_domain]
            with open(snapshot_path, "w") as f:
                yaml.dump(snapshot, f)

        model, config_obj = build_model(config_dict, device)

        # Experimental RL bandit sampler (1-D PDEs) when --rl / rl.enabled is set
        rl_config = RLConfig.from_dict(config_dict["rl"])
        bandit_sampler = rl_config.build_sampler(pde, device) if rl_config.enabled else None

        # Create trainer
        trainer = PDETrainer(
            model=model,
            pde=pde,
            config=config_obj,
            device=device,
            bandit_sampler=bandit_sampler,
        )

        # The trainer writes final_model.pt, history/metrics and the completed metadata.
        trainer.train(experiment_dir=str(experiment_dir))

        print("Training completed successfully.")
        for line in closing_lines(pde, model):
            print(line)

    except Exception as e:
        # Record the failure for the dashboard, then let the traceback surface.
        metadata_path = experiment_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        metadata.update(
            status="failed",
            error=str(e),
            pde_name=pde_name,
            architecture=arch_type,
            end_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        metadata_path.write_text(json.dumps(metadata, indent=2))
        raise
    finally:
        (experiment_dir / ".running").unlink(missing_ok=True)


def main():
    """Entry point of ``pinnrl-train``: parse flags, build the config and train."""
    # Headless CLI: save figures without a GUI backend. Library imports leave the
    # user's backend alone (inline plots in notebooks keep working).
    import matplotlib

    matplotlib.use("agg")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Train a PINN model")
    parser.add_argument(
        "--pde",
        default=None,
        help="PDE config key or display name (e.g. 'heat' or 'Heat Equation')",
    )
    parser.add_argument(
        "--derivatives",
        choices=["auto", "autograd", "native"],
        default="auto",
        help=(
            "'auto' (default) takes the residual's derivatives from the compiled kernel "
            "(pinnrl.native: macOS or Linux, a feed-forward tanh network with or without layer "
            "norm, CPU, derivatives of any order), two to three times as fast per step, and "
            "autograd wherever it does not apply; 'autograd' never uses the kernel; 'native' is "
            "the earlier name of 'auto'."
        ),
    )
    parser.add_argument(
        "--conditions",
        choices=["loss", "built_in"],
        default="loss",
        help=(
            "'built_in' puts the initial and boundary data into the network's output, "
            "u = g + d N, where they hold exactly and need no loss weight: the initial line "
            "always, the dirichlet sides in one space dimension. 'loss' (default) keeps them "
            "as terms of the loss."
        ),
    )
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Non-dimensionalize the network: inputs mapped from the domain to [-1, 1], "
            "outputs scaled by the 'scales' of a --pde-file spec, loss terms in those units. "
            "Default: the spec's 'normalize' (on for the network forms of pinnrl.process "
            "where experiment D17 found it more accurate), else off."
        ),
    )
    parser.add_argument(
        "--pde-file",
        default=None,
        help=(
            "YAML file defining your own equation(s): 'equations', 'domain', 'fields', "
            "'parameters', 'initial_condition', 'boundary_conditions', 'exact_solution' "
            "(see the Custom equations guide). Replaces --pde."
        ),
    )
    parser.add_argument(
        "--arch",
        default=None,
        choices=ARCHITECTURES,
        help="Architecture of the network. Default: feedforward with --optimizer lm or filter, "
        "otherwise the problem's own (fourier for the packaged problems)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument(
        "--collocation-points", type=int, default=None, help="Override collocation points"
    )
    parser.add_argument(
        "--boundary-points", type=int, default=None, help="Override boundary points"
    )
    parser.add_argument("--initial-points", type=int, default=None, help="Override initial points")
    parser.add_argument(
        "--rl",
        action="store_true",
        help="Enable the experimental RL bandit collocation sampler (1-D PDEs)",
    )
    parser.add_argument(
        "--collocation-distribution",
        choices=["uniform", "stratified", "residual_based"],
        default=None,
        help=("Collocation point sampling strategy. Overridden to 'adaptive' when --rl is set."),
    )
    parser.add_argument(
        "--optimizer",
        choices=["adam", "lbfgs", "adam_lbfgs", "lm", "filter"],
        default=None,
        help="Optimizer to use",
    )
    parser.add_argument(
        "--mode",
        choices=["forward", "inverse", "data_only", "data_augmented"],
        default=None,
        help=(
            "Training mode: forward (residual + IC/BC), inverse (residual + "
            "IC/BC + data + trainable parameters), data_only (regression on "
            "observed snapshots only), data_augmented (residual + IC/BC + data)."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Well dataset name (registered in pinnrl.datasets.WELL_REGISTRY)",
    )
    parser.add_argument(
        "--dataset-split", default="train", help="Well dataset split (train/valid/test)"
    )
    parser.add_argument(
        "--dataset-traj",
        type=int,
        default=1,
        help="Number of WellDataset samples to draw (random, without replacement)",
    )
    parser.add_argument(
        "--dataset-points",
        type=int,
        default=4096,
        help="Number of (x, t, u) points to sub-sample from the loaded slice",
    )
    parser.add_argument("--dataset-seed", type=int, default=0, help="RNG seed for sub-sampling")
    parser.add_argument(
        "--dataset-steps",
        type=int,
        default=None,
        help="Time steps read per trajectory (default: the dataset's; 101, or 11 for 3-D)",
    )
    parser.add_argument(
        "--dataset-base",
        default=None,
        help="Local Well download dir; omit to stream from Hugging Face",
    )
    parser.add_argument(
        "--identify",
        action="append",
        default=[],
        help="Name of a PDE parameter to identify in inverse mode (repeatable)",
    )
    parser.add_argument(
        "--initial-guess",
        action="append",
        default=[],
        help="Initial guess for an identifiable parameter, e.g. 'alpha=0.5' (repeatable)",
    )
    parser.add_argument(
        "--obs-path",
        default=None,
        help="Path to an .npz file with observation data (keys 'x','t','u')",
    )
    parser.add_argument(
        "--obs-noise",
        type=float,
        default=None,
        help="Stddev of Gaussian noise added to synthetic observations",
    )
    parser.add_argument(
        "--obs-points",
        type=int,
        default=None,
        help="Number of synthetic observation points to generate",
    )
    parser.add_argument(
        "--loss-function",
        choices=["mse", "mae", "huber"],
        default=None,
        help="Reduction for residual/BC/IC/data losses",
    )
    parser.add_argument(
        "--huber-delta",
        type=float,
        default=None,
        help="Delta for Huber loss (only used when --loss-function=huber)",
    )
    parser.add_argument(
        "--adaptive-weights",
        choices=["off", "lrw", "rbw"],
        default=None,
        help=(
            "Adaptive loss-term weighting: 'off' for static weights, "
            "'lrw' (gradient-balanced), or 'rbw' (loss-balanced)."
        ),
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=["cosine", "reduce_lr"],
        default=None,
        help=(
            "Learning-rate scheduler: 'cosine' annealing or 'reduce_lr' on a plateau "
            "of the epoch training loss."
        ),
    )
    parser.add_argument(
        "--early-stopping",
        choices=["on", "off"],
        default=None,
        help="Toggle early stopping on validation loss.",
    )
    parser.add_argument(
        "--gradient-clipping",
        type=float,
        default=None,
        help="Max gradient norm; pass 0 to disable clipping.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="L2 regularisation coefficient on optimiser weights.",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--device", default=None, help="Device (cpu, mps, cuda)")
    args = parser.parse_args()

    custom_spec = None
    if args.pde_file:
        with open(args.pde_file) as f:
            custom_spec = yaml.safe_load(f) or {}
        from pinnrl.pdes.custom import resolve_input_paths

        custom_spec = resolve_input_paths(custom_spec, Path(args.pde_file).parent)
    elif args.pde is None:
        parser.error("one of --pde or --pde-file is required")
    else:
        try:
            get_pde_spec(args.pde)
        except KeyError:
            print(f"Unknown PDE: {args.pde}")
            print(f"Available: {', '.join(spec.key for spec in PDE_SPECS)}")
            sys.exit(1)

    with open(args.config) as f:
        yaml_config = yaml.safe_load(f)

    if args.device:
        yaml_config["device"] = args.device

    # Apply hyperparameter overrides from CLI
    if args.lr is not None:
        yaml_config.setdefault("training", {}).setdefault("optimizer_config", {})[
            "learning_rate"
        ] = args.lr
    if args.batch_size is not None:
        yaml_config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.collocation_points is not None:
        yaml_config.setdefault("training", {})["num_collocation_points"] = args.collocation_points
    if args.boundary_points is not None:
        yaml_config.setdefault("training", {})["num_boundary_points"] = args.boundary_points
    if args.initial_points is not None:
        yaml_config.setdefault("training", {})["num_initial_points"] = args.initial_points
    if args.collocation_distribution is not None:
        yaml_config.setdefault("training", {})["collocation_distribution"] = (
            args.collocation_distribution
        )
    if args.optimizer is not None:
        yaml_config.setdefault("training", {})["optimizer"] = args.optimizer
    if args.mode is not None:
        yaml_config.setdefault("training", {})["mode"] = args.mode
    if args.loss_function is not None:
        yaml_config.setdefault("training", {})["loss_function"] = args.loss_function
    if args.huber_delta is not None:
        yaml_config.setdefault("training", {})["huber_delta"] = args.huber_delta
    if args.adaptive_weights is not None:
        aw_block = yaml_config.setdefault("training", {}).setdefault("adaptive_weights", {})
        if args.adaptive_weights == "off":
            aw_block["enabled"] = False
        else:
            aw_block["enabled"] = True
            aw_block["strategy"] = args.adaptive_weights
    if args.lr_scheduler is not None:
        yaml_config.setdefault("training", {})["scheduler_type"] = args.lr_scheduler
    if args.early_stopping is not None:
        es_block = yaml_config.setdefault("training", {}).setdefault("early_stopping", {})
        es_block["enabled"] = args.early_stopping == "on"
    if args.gradient_clipping is not None:
        yaml_config.setdefault("training", {})["gradient_clipping"] = args.gradient_clipping
    if args.weight_decay is not None:
        yaml_config.setdefault("training", {}).setdefault("optimizer_config", {})[
            "weight_decay"
        ] = args.weight_decay
    points = {
        "batch_size": args.batch_size,
        "num_collocation_points": args.collocation_points,
        "num_boundary_points": args.boundary_points,
        "num_initial_points": args.initial_points,
    }
    architecture = args.arch or choose_architecture(yaml_config, args.pde, custom_spec)
    set_adam_rate(yaml_config, yaml_config.setdefault("training", {}), architecture, named=args.lr is not None)  # fmt: skip
    size_for_least_squares(
        yaml_config, architecture, [name for name, value in points.items() if value is not None]
    )
    if yaml_config.get("training", {}).get("mode") == "inverse" or args.identify:
        flags = {"weight_decay": args.weight_decay, "gradient_clipping": args.gradient_clipping}
        relax_for_inverse(yaml_config, [name for name, value in flags.items() if value is not None])

    training_block = yaml_config.get("training", {})
    device = device_for(
        resolve_device(yaml_config.get("device", "cpu")),
        training_block.get("optimizer"),
        training_block.get("precision", "auto"),
        named=args.device is not None,
    )
    dataset_block = None
    if args.dataset:
        dataset_block = {
            "name": args.dataset,
            "split": args.dataset_split,
            "n_traj": args.dataset_traj,
            "n_points": args.dataset_points,
            "seed": args.dataset_seed,
            "base": args.dataset_base,
            "n_steps": args.dataset_steps,
            "use_defaults": True,
            "mode": args.mode,
        }
    normalize = args.normalize
    if normalize is None:  # neither --normalize nor --no-normalize: the problem's own default
        normalize = bool((custom_spec or {}).get("normalize", False))
    config_dict = build_config_dict(
        yaml_config,
        args.pde,
        architecture,
        args.rl,
        args.epochs,
        dataset=dataset_block,
        custom=custom_spec,
        normalize=normalize,
        conditions=args.conditions,
    )
    config_dict["device"] = str(device)
    config_dict["model"]["derivatives"] = args.derivatives

    # Wire inverse-problem flags through to the PDE config + run-time options.
    if args.identify:
        config_dict["pde"]["trainable_parameters"] = list(args.identify)
    if args.initial_guess:
        guesses = {}
        for spec in args.initial_guess:
            if "=" not in spec:
                print(f"Ignoring malformed --initial-guess '{spec}' (expected name=value)")
                continue
            name, value = spec.split("=", 1)
            try:
                guesses[name.strip()] = float(value)
            except ValueError:
                print(f"Ignoring non-numeric --initial-guess '{spec}'")
        if guesses:
            config_dict["pde"]["parameter_initial_guesses"] = guesses
    if args.obs_path:
        config_dict["pde"]["observation_data"] = {"path": args.obs_path}
    inverse_runtime = {}
    if args.obs_noise is not None:
        inverse_runtime["obs_noise"] = args.obs_noise
    if args.obs_points is not None:
        inverse_runtime["obs_points"] = args.obs_points
    if inverse_runtime:
        config_dict["inverse"] = inverse_runtime

    run_training(config_dict, device)


if __name__ == "__main__":
    main()
