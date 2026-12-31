"""Configuration dataclasses built from ``config.yaml`` and device resolution."""

import difflib
import os
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

DEFAULT_CONFIG_PATH = str(Path(__file__).parent / "config.yaml")


def resolve_device(name: str) -> torch.device:
    """Return ``torch.device(name)`` if that backend is available, else CPU.

    Only ``"cuda"`` and ``"mps"`` are probed; any other name resolves to CPU,
    so a config written on one machine still runs on another.
    """
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_for(
    device: torch.device, optimizer: str | None, precision: str = "auto", named: bool = False
) -> torch.device:
    """The device a run trains on: the CPU when it needs double precision and was given MPS.

    ``lm`` and ``filter`` solve in float64 (``precision: auto``), which the Apple GPU does not
    have. A device the caller ``named`` is answered with a warning; a default is replaced
    without one.
    """
    double = precision == "float64" or (precision == "auto" and optimizer in ("lm", "filter"))
    if device.type != "mps" or not double:
        return device
    if named:
        warnings.warn(
            "The Apple GPU (mps) has no float64, which this run needs "
            f"(optimizer {optimizer!r}, precision {precision!r}): it runs on the CPU. "
            "Pass device 'cpu' to say so, or precision 'float32' to stay on mps.",
            stacklevel=3,
        )
    return torch.device("cpu")


@dataclass
class LearningRateSchedulerConfig:
    """Learning rate scheduler settings.

    Attributes:
        type: Scheduler type (``"cosine"``, ``"reduce_lr"`` or ``"constant"``).
        warmup_epochs: Epochs of linear LR warm-up before the scheduler starts;
            cosine then anneals over ``num_epochs - warmup_epochs``.
        min_lr: Minimum learning rate (cosine ``eta_min`` and ``reduce_lr`` floor).
        factor: Multiplicative factor for ``reduce_lr`` scheduler.
        patience: Epochs without improvement before ``reduce_lr`` lowers the LR.
    """

    type: str
    warmup_epochs: int
    min_lr: float
    factor: float
    patience: int


@dataclass
class EarlyStoppingConfig:
    """Early-stopping criteria for training.

    Attributes:
        enabled: Whether early stopping is active.
        patience: Epochs without validation-loss improvement before stopping
            (checked every ``validation_frequency`` epochs).
        min_delta: Minimum validation-loss decrease to count as improvement.
    """

    enabled: bool
    patience: int
    min_delta: float


@dataclass
class LBFGSConfig:
    """L-BFGS optimizer settings.

    Attributes:
        history_size: Number of past gradients/updates retained for the
            inverse-Hessian approximation.
        max_iter: Max L-BFGS iterations per ``step()`` call.
        line_search_fn: Line-search strategy passed to ``torch.optim.LBFGS``
            (``"strong_wolfe"`` or ``None``).
        tolerance_grad: First-order optimality tolerance.
        tolerance_change: Loss-change tolerance for early termination.
    """

    history_size: int = 50
    max_iter: int = 20
    line_search_fn: str | None = "strong_wolfe"
    tolerance_grad: float = 1e-7
    tolerance_change: float = 1e-9


_LBFGS_FIELDS = tuple(LBFGSConfig.__dataclass_fields__)


#: Short names people type, and the name the package uses.
_SHORT_NAMES = {"lr": "learning_rate", "epochs": "num_epochs", "hidden": "hidden_dims", "ic": "initial_condition", "bc": "boundary_conditions", "exact": "exact_solution"}  # fmt: skip


def unknown_names(what: str, given: Iterable[Any], known: Iterable[str]) -> str:
    """The message for names that are not known: the closest known name, then all of them.

    Args:
        what: What the names are, in the singular ("training option").
        given: The names that were not recognized.
        known: Every name that would have been.
    """
    known = sorted(known)
    parts = []
    for name in given:
        short = _SHORT_NAMES.get(str(name))
        close = [short] if short in known else difflib.get_close_matches(str(name), known, n=1)
        parts.append(f"{name!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
    return f"unknown {what} {', '.join(parts)}; known: {', '.join(known)}"


#: The optimizers :class:`~pinnrl.training.PDETrainer` runs (``training.optimizer``).
OPTIMIZERS = ("adam", "lbfgs", "adam_lbfgs", "lm", "filter")


def set_adam_rate(
    defaults: Mapping[str, Any], training: dict, architecture: str | None, named: bool
) -> None:
    """Set Adam's starting rate for ``architecture`` from the ``adam_learning_rate:`` block.

    The block of ``config.yaml`` holds the networks for which experiment D16 found a
    better starting rate than ``training.optimizer_config.learning_rate``. Nothing changes
    when the caller ``named`` a rate, when ``training["optimizer"]`` is not Adam (the
    rates were measured with Adam alone), or when ``defaults`` has no such block (a config
    file of your own without it keeps its own rate for every network).

    Args:
        defaults: The whole config, as read from the YAML file.
        training: Its ``training:`` block, changed in place.
        architecture: The network's name in the ``architectures:`` block.
        named: Whether the caller gave a learning rate.
    """
    if named or training.get("optimizer", "adam") != "adam":
        return
    rate = (defaults.get("adam_learning_rate") or {}).get(architecture)
    if rate is not None:
        training.setdefault("optimizer_config", {})["learning_rate"] = float(rate)


#: The ways of choosing the residual points (``training.collocation_distribution``).
SAMPLERS = ("uniform", "stratified", "residual_based", "adaptive")


def _lbfgs_value(key: str, value: Any) -> Any:
    """Coerce YAML L-BFGS settings (``1e-7`` parses as a string) to their field types."""
    if key in ("tolerance_grad", "tolerance_change"):
        return float(value)
    if key in ("history_size", "max_iter"):
        return int(value)
    return value


@dataclass
class LMConfig:
    """Levenberg-Marquardt settings (``optimizer: lm``).

    Attributes:
        damping: The first damping ``lambda`` of ``(J^T J + lambda I) delta = -J^T r``;
            adapted at every step after that.
        tries: Dampings tried on one linearization before the step is given up.
        last_layer: ``"trained"`` with the other weights, or ``"solved"``: the last layer
            is the least-squares solution for the other weights at every step (variable
            projection), and the step moves those alone.
        warm_steps: With ``last_layer: solved``, the first steps that train every weight.
    """

    damping: float = 1e-3
    tries: int = 8
    last_layer: str = "trained"  # "trained" | "solved"
    warm_steps: int = 60

    def __post_init__(self):
        if self.last_layer not in ("trained", "solved"):
            raise ValueError(
                f"lm.last_layer must be 'trained' or 'solved', not {self.last_layer!r}"
            )


@dataclass
class FilterConfig:
    """Kalman-filter settings (``optimizer: filter``).

    Attributes:
        prior: The first variance of every weight.
        memory: The filter remembers one batch in ``memory`` of those seen.
        shortest: The least number of batches it remembers.
        cap: No variance may exceed ``cap`` times ``prior``.
    """

    prior: float = 1.0
    memory: float = 25.0
    shortest: float = 20.0
    cap: float = 1e20


@dataclass
class AdaptiveWeightsConfig:
    """Configuration for adaptive loss weighting.

    Attributes:
        enabled: Whether adaptive weighting is active.
        strategy: Weight adaptation strategy (``"lrw"`` or ``"rbw"``).
        alpha: EMA retention factor (0–1); higher adapts more slowly.
        eps: Small constant for numerical stability.
        initial_weights: Weights for [residual, boundary, initial] returned by
            the first update.
    """

    enabled: bool = False
    strategy: str = "rbw"  # Options: "lrw" or "rbw"
    alpha: float = 0.9  # EMA retention factor (0-1)
    eps: float = 1e-5  # Small constant for numerical stability
    initial_weights: list[float] | None = (
        None  # First-step weights for [residual, boundary, initial]
    )

    def __post_init__(self):
        if self.initial_weights is None:
            self.initial_weights = [0.5, 0.3, 0.2]  # Default initial weights


@dataclass
class TrainingConfig:
    """Training hyper-parameters and sub-configurations.

    Attributes:
        num_epochs: Total training epochs.
        batch_size: Mini-batch size.
        num_collocation_points: Number of interior collocation points.
        num_boundary_points: Number of boundary condition points.
        num_initial_points: Number of initial condition points.
        learning_rate: Optimizer learning rate.
        weight_decay: L2 regularisation coefficient.
        gradient_clipping: Max gradient norm for clipping (``0`` disables).
        early_stopping: Early-stopping configuration.
        learning_rate_scheduler: LR scheduler configuration.
        collocation_distribution: Collocation sampling strategy (``"uniform"``,
            ``"stratified"``, ``"residual_based"`` or ``"adaptive"``).
        adaptive_weights: Adaptive loss weighting configuration.
        loss_weights: Static weights for ``residual``, ``boundary``, ``initial``
            and ``data``.
        optimizer: ``"adam"``, ``"lbfgs"``, ``"adam_lbfgs"``, ``"lm"``
            (Levenberg-Marquardt on the rows of the loss) or ``"filter"`` (a Kalman
            filter over a stream of fresh rows). The last two need
            ``loss_function: mse`` and fixed loss weights.
        adam_lbfgs_switch_ratio: Fraction of ``num_epochs`` run with Adam before
            ``adam_lbfgs`` switches to L-BFGS.
        lbfgs: L-BFGS settings.
        lm: Levenberg-Marquardt settings.
        filter: Kalman-filter settings.
        precision: ``"float32"``, ``"float64"`` or ``"auto"`` (float64 with ``lm`` and
            ``filter``, whose accuracy single precision would cap; float32 otherwise).
        mode: ``"forward"``, ``"inverse"``, ``"data_only"`` or ``"data_augmented"``.
        loss_function: Reduction of each loss term (``"mse"``, ``"mae"`` or ``"huber"``).
        huber_delta: Delta of the Huber loss.
        validation_frequency: Epochs between validation, logging and run checkpoints.
    """

    num_epochs: int
    batch_size: int
    num_collocation_points: int
    num_boundary_points: int
    num_initial_points: int
    learning_rate: float
    weight_decay: float
    gradient_clipping: float
    early_stopping: EarlyStoppingConfig
    learning_rate_scheduler: LearningRateSchedulerConfig
    collocation_distribution: str = "uniform"
    adaptive_weights: AdaptiveWeightsConfig | None = None
    loss_weights: dict[str, float] | None = None
    optimizer: str = "adam"  # "adam" | "lbfgs" | "adam_lbfgs" | "lm"
    adam_lbfgs_switch_ratio: float = 0.7
    lbfgs: LBFGSConfig | None = None
    lm: LMConfig | None = None
    filter: FilterConfig | None = None
    precision: str = "auto"  # "auto" | "float32" | "float64"
    mode: str = "forward"  # "forward" | "inverse" | "data_only" | "data_augmented"
    loss_function: str = "mse"  # "mse" | "mae" | "huber"
    huber_delta: float = 1.0
    validation_frequency: int = 10  # validate, log and checkpoint every N epochs

    def __post_init__(self):
        if self.loss_weights is None:
            self.loss_weights = {"residual": 1.0, "boundary": 1.0, "initial": 1.0}
        if "data" not in self.loss_weights:
            self.loss_weights["data"] = 1.0
        if self.adaptive_weights is None:
            self.adaptive_weights = AdaptiveWeightsConfig()
        if self.lbfgs is None:
            self.lbfgs = LBFGSConfig()
        if self.lm is None:
            self.lm = LMConfig()
        if self.filter is None:
            self.filter = FilterConfig()
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(unknown_names("optimizer", [self.optimizer], OPTIMIZERS))
        if self.collocation_distribution not in SAMPLERS:
            raise ValueError(
                unknown_names("collocation_distribution", [self.collocation_distribution], SAMPLERS)
            )
        if self.precision not in ("auto", "float32", "float64"):
            raise ValueError(
                f"Invalid precision '{self.precision}'. Choose 'auto', 'float32', or 'float64'."
            )
        if self.mode not in ("forward", "inverse", "data_only", "data_augmented"):
            raise ValueError(
                f"Invalid mode '{self.mode}'. Choose 'forward', 'inverse', "
                "'data_only', or 'data_augmented'."
            )
        if self.loss_function not in ("mse", "mae", "huber"):
            raise ValueError(
                f"Invalid loss_function '{self.loss_function}'. Choose 'mse', 'mae', or 'huber'."
            )

    @property
    def optimizer_config(self) -> dict[str, Any]:
        """Learning rate and weight decay, shaped like the ``optimizer_config`` YAML block."""
        return {"learning_rate": self.learning_rate, "weight_decay": self.weight_decay}

    def __getitem__(self, key: str) -> Any:
        """Get the value for a given key, also to make it subscriptible."""
        if key == "optimizer_config":
            return self.optimizer_config
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        """Get the value for a given key or return the default value if the key doesn't exist."""
        if key == "optimizer_config":
            return self.optimizer_config
        return getattr(self, key, default)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "TrainingConfig":
        """Build from the ``training:`` block of ``config.yaml``.

        This is the one place the YAML layout is translated into a
        ``TrainingConfig``; both :class:`Config` and ``pinnrl-train`` use it.
        ``learning_rate`` and ``weight_decay`` come from ``optimizer_config``
        (or the top level); the scheduler from ``scheduler_type``,
        ``warmup_epochs`` and ``reduce_lr_params``; a legacy ``pde`` key in
        ``loss_weights`` is renamed to ``residual``. Missing keys fall back to
        defaults. Float fields are coerced with ``float()`` because YAML 1.1
        reads ``1e-7`` (no decimal point) as a string.
        """
        unknown = [key for key in cfg if key not in TRAINING_KEYS]
        if unknown:
            raise ValueError(unknown_names("training option", unknown, TRAINING_KEYS))
        for block, keys in TRAINING_BLOCKS.items():
            value = cfg.get(block)
            if value is None:
                continue
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"training option {block!r} takes a mapping with the keys "
                    f"{', '.join(sorted(keys))}, not {value!r}"
                )
            unknown = [key for key in value if key not in keys]
            if unknown:
                raise ValueError(unknown_names(f"key of {block!r}", unknown, keys))
        optimizer_cfg = cfg.get("optimizer_config") or {}
        early_stopping = cfg.get("early_stopping") or {}
        reduce_lr = cfg.get("reduce_lr_params") or {}
        adaptive = cfg.get("adaptive_weights") or {}
        lbfgs = cfg.get("lbfgs") or {}
        lm = cfg.get("lm") or {}
        kalman = cfg.get("filter") or {}

        loss_weights = cfg.get("loss_weights")
        if loss_weights is not None and "pde" in loss_weights:
            loss_weights = dict(loss_weights)
            loss_weights["residual"] = loss_weights.pop("pde")

        return cls(
            num_epochs=cfg.get("num_epochs", 10000),
            batch_size=cfg.get("batch_size", 128),
            num_collocation_points=cfg.get("num_collocation_points", 1000),
            num_boundary_points=cfg.get("num_boundary_points", 100),
            num_initial_points=cfg.get("num_initial_points", 100),
            learning_rate=float(
                optimizer_cfg.get("learning_rate", cfg.get("learning_rate", 0.001))
            ),
            weight_decay=float(optimizer_cfg.get("weight_decay", cfg.get("weight_decay", 0.0001))),
            gradient_clipping=float(cfg.get("gradient_clipping", 1.0)),
            early_stopping=EarlyStoppingConfig(
                enabled=early_stopping.get("enabled", True),
                patience=early_stopping.get("patience", 100),
                min_delta=float(early_stopping.get("min_delta", 1e-4)),
            ),
            learning_rate_scheduler=LearningRateSchedulerConfig(
                type=cfg.get("scheduler_type", "cosine"),
                warmup_epochs=cfg.get("warmup_epochs", 0),
                min_lr=float(reduce_lr.get("min_lr", 1e-6)),
                factor=float(reduce_lr.get("factor", 0.5)),
                patience=reduce_lr.get("patience", 50),
            ),
            collocation_distribution=cfg.get("collocation_distribution", "uniform"),
            adaptive_weights=AdaptiveWeightsConfig(
                enabled=adaptive.get("enabled", False),
                strategy=adaptive.get("strategy", "rbw"),
                alpha=float(adaptive.get("alpha", 0.9)),
                eps=float(adaptive.get("eps", 1e-5)),
                initial_weights=adaptive.get("initial_weights"),
            ),
            loss_weights=loss_weights,
            optimizer=cfg.get("optimizer", "adam"),
            adam_lbfgs_switch_ratio=float(cfg.get("adam_lbfgs_switch_ratio", 0.7)),
            lbfgs=LBFGSConfig(
                **{k: _lbfgs_value(k, v) for k, v in lbfgs.items() if k in _LBFGS_FIELDS}
            ),
            lm=LMConfig(
                damping=float(lm.get("damping", 1e-3)),
                tries=int(lm.get("tries", 8)),
                last_layer=str(lm.get("last_layer", "trained")),
                warm_steps=int(lm.get("warm_steps", 60)),
            ),
            filter=FilterConfig(
                **{k: float(kalman[k]) for k in FilterConfig.__dataclass_fields__ if k in kalman}
            ),
            precision=cfg.get("precision", "auto"),
            mode=cfg.get("mode", "forward"),
            loss_function=cfg.get("loss_function", "mse"),
            huber_delta=float(cfg.get("huber_delta", 1.0)),
            validation_frequency=int(cfg.get("validation_frequency", 10)),
        )


@dataclass
class ModelConfig:
    """Configuration for neural network models.

    Attributes:
        input_dim: Number of input features (e.g. 2 for (x, t)).
        hidden_dim: Width of hidden layers.
        output_dim: Number of output features.
        num_layers: Depth: linear layers after the feature map for Fourier
            (the last is the output layer), attention blocks, and the block
            count for ResNet / FNO when ``num_blocks`` is unset.
        activation: Activation function name.
        fourier_features: ``True`` for the Fourier architecture (informational;
            no network reads it).
        fourier_scale: Copy of ``scale`` (informational; no network reads it).
        dropout: Dropout rate (0.0 disables).
        layer_norm: Whether to apply layer normalisation.
        architecture: Architecture backend name.
        hidden_dims: Hidden-layer widths for feedforward, SIREN and the
            autoencoder encoder; defaults to ``[hidden_dim] * num_layers``.
        omega_0: Frequency factor for SIREN networks.
        num_blocks: Number of residual / FNO blocks.
        num_heads: Number of attention heads.
        latent_dim: Latent dimension for the AutoEncoder.
        mapping_size: Size of the Fourier feature mapping.
        scale: Scale for Fourier feature mapping.
        modes: Number of Fourier modes for FNO.
    """

    input_dim: int
    hidden_dim: int
    output_dim: int
    num_layers: int
    activation: str
    fourier_features: int
    fourier_scale: float | None
    dropout: float
    layer_norm: bool
    architecture: str
    hidden_dims: list[int] | None = None
    omega_0: float | None = None  # For SIREN networks
    num_blocks: int | None = None  # For ResNet and FNO
    num_heads: int | None = None  # For attention networks
    latent_dim: int | None = None  # For autoencoder
    mapping_size: int = 32  # Default mapping size for Fourier features
    scale: float = 10.0  # Default scale for Fourier features
    modes: int | None = None  # For FNO (number of Fourier modes)
    # Non-dimensionalization (see PINNModel): inputs are mapped from these bounds
    # to [-1, 1]; outputs are offset + scale * net(...), one entry per field.
    input_bounds: list[list[float]] | None = None
    output_scale: list[float] | None = None
    output_offset: list[float] | None = None
    # Periodic inputs (see PINNModel): one [column, lo, hi] per input column the output is
    # periodic in. The column enters the network as the cosine and the sine of its angle.
    periodic: list[list[float]] | None = None
    # "loss": the initial and boundary data are terms of the loss. "built_in": they are
    # part of the network's output, u = g + d N (PDEBase.build_in), and hold exactly.
    conditions: str = "loss"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        activation: str,
        fourier_features: int = 0,
        fourier_scale: float = 1.0,
        dropout: float = 0.0,
        layer_norm: bool = False,
        architecture: str = "feedforward",
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.activation = activation
        self.fourier_features = fourier_features
        self.fourier_scale = fourier_scale
        self.dropout = dropout
        self.layer_norm = layer_norm
        self.architecture = architecture

        # Configure hidden_dims as a list based on hidden_dim when not explicitly set
        self.hidden_dims = [hidden_dim] * num_layers

        # For ResNet and FNO, set num_blocks to be the same as num_layers
        if architecture in ("resnet", "fno"):
            self.num_blocks = num_layers

    def get(self, key: str, default: Any = None) -> Any:
        """Return the attribute ``key``, or ``default`` when it is missing or ``None``.

        Optional fields (``omega_0``, ``num_heads``, ``latent_dim``, ``modes``) default
        to ``None``; treating ``None`` as unset lets each network apply its own default.
        """
        value = getattr(self, key, None)
        return default if value is None else value

    def __getitem__(self, key: str) -> Any:
        """Get the value for a given key, also to make it subscriptable."""
        return getattr(self, key)

    @classmethod
    def from_architecture(
        cls,
        architecture: str,
        arch_cfg: dict[str, Any],
        input_dim: int,
        output_dim: int,
    ) -> "ModelConfig":
        """Build from one entry of the ``architectures:`` block of ``config.yaml``.

        ``hidden_dim`` and ``num_layers`` default to the first width and the
        length of ``hidden_dims`` when only the list is given (else 128 and 4);
        ``activation`` defaults to ``tanh``. Architecture extras
        (``omega_0``, ``modes``, ...) are copied when present.
        """
        if architecture not in ARCHITECTURES:
            raise ValueError(unknown_names("architecture", [architecture], ARCHITECTURES))
        unknown = [key for key in arch_cfg if key not in MODEL_KEYS | _WRITTEN_MODEL_KEYS]
        if unknown:
            raise ValueError(unknown_names("model option", unknown, MODEL_KEYS))
        hidden_dims = arch_cfg.get("hidden_dims")
        model = cls(
            input_dim=input_dim,
            hidden_dim=arch_cfg.get("hidden_dim", hidden_dims[0] if hidden_dims else 128),
            output_dim=output_dim,
            num_layers=arch_cfg.get("num_layers", len(hidden_dims) if hidden_dims else 4),
            activation=arch_cfg.get("activation", "tanh"),
            fourier_features=architecture == "fourier",
            fourier_scale=arch_cfg.get("scale", 1.0),
            dropout=arch_cfg.get("dropout", 0.0),
            layer_norm=arch_cfg.get("layer_norm", False),
            architecture=architecture,
        )
        for key in _ARCHITECTURE_EXTRAS:
            if key in arch_cfg:
                setattr(model, key, arch_cfg[key])
        if model.conditions not in ("loss", "built_in"):
            raise ValueError(f"conditions must be 'loss' or 'built_in', not {model.conditions!r}")
        return model


_ARCHITECTURE_EXTRAS = (
    "input_bounds",
    "output_scale",
    "output_offset",
    "periodic",
    "hidden_dims",
    "mapping_size",
    "scale",
    "omega_0",
    "num_heads",
    "num_blocks",
    "latent_dim",
    "modes",
    "conditions",
)

#: The architectures :class:`~pinnrl.neural_networks.PINNModel` builds.
ARCHITECTURES = ("feedforward", "fourier", "resnet", "siren", "attention", "autoencoder", "fno")

#: The keys an entry of the ``architectures:`` block, or ``build_trainer(model=...)``, may hold.
MODEL_KEYS = frozenset(
    {"hidden_dim", "num_layers", "activation", "dropout", "layer_norm", *_ARCHITECTURE_EXTRAS}
)

#: What the package itself writes into the ``model:`` block of a run, next to those.
_WRITTEN_MODEL_KEYS = frozenset({"architecture", "input_dim", "output_dim", "derivatives"})

#: The keys of the ``training:`` block that :meth:`TrainingConfig.from_dict` reads.
TRAINING_KEYS = frozenset(
    {
        "num_epochs",
        "batch_size",
        "num_collocation_points",
        "num_boundary_points",
        "num_initial_points",
        "optimizer_config",
        "learning_rate",
        "weight_decay",
        "gradient_clipping",
        "early_stopping",
        "scheduler_type",
        "warmup_epochs",
        "reduce_lr_params",
        "collocation_distribution",
        "adaptive_weights",
        "loss_weights",
        "optimizer",
        "adam_lbfgs_switch_ratio",
        "lbfgs",
        "lm",
        "filter",
        "precision",
        "mode",
        "loss_function",
        "huber_delta",
        "validation_frequency",
    }
)

#: The keys of its nested blocks (``pde`` is the earlier name of the ``residual`` weight).
TRAINING_BLOCKS: dict[str, frozenset[str]] = {
    "optimizer_config": frozenset({"learning_rate", "weight_decay"}),
    "early_stopping": frozenset({"enabled", "patience", "min_delta"}),
    "reduce_lr_params": frozenset({"min_lr", "factor", "patience"}),
    "adaptive_weights": frozenset({"enabled", "strategy", "alpha", "eps", "initial_weights"}),
    "loss_weights": frozenset({"residual", "boundary", "initial", "data", "pde"}),
    "lbfgs": frozenset(_LBFGS_FIELDS),
    "lm": frozenset({"damping", "tries", "last_layer", "warm_steps"}),
    "filter": frozenset(FilterConfig.__dataclass_fields__),
}


@dataclass
class RLConfig:
    """The ``rl:`` block: the experimental residual-bandit sampler (``--rl``).

    Sampler fields left as ``None`` fall back to the defaults of
    :class:`~pinnrl.rl.bandit_sampler.ResidualBanditSampler`, so those
    defaults live in one place.
    """

    enabled: bool = False
    n_x_cells: int | None = None
    n_t_cells: int | None = None
    policy_fraction: float | None = None
    temperature: float | None = None
    probe_cells: int | None = None
    probe_points: int | None = None
    probe_every: int | None = None

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "RLConfig":
        """Build from the ``rl:`` block of ``config.yaml``; unknown keys are ignored."""
        return cls(**{k: v for k, v in cfg.items() if k in cls.__dataclass_fields__})

    def build_sampler(self, pde, device: torch.device | None = None):
        """Create the :class:`ResidualBanditSampler` these settings describe for ``pde``."""
        from pinnrl.rl.bandit_sampler import ResidualBanditSampler

        overrides = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "enabled" and getattr(self, name) is not None
        }
        return ResidualBanditSampler(
            tuple(pde.domain[0]),
            tuple(pde.time_domain),
            device=device or pde.device,
            **overrides,
        )


class Config:
    """Configuration for the PINNs-RL-PDE framework.

    Loads ``device``, ``model``, ``training`` and ``rl`` from ``config.yaml``.
    The model block is taken from the architecture configured for
    ``pde_type`` (falling back to the top-level ``model:`` block).
    """

    def __init__(self, config_path=None):
        if config_path is None:
            config_path = DEFAULT_CONFIG_PATH
        self.config_path = config_path
        self.model = None
        self.training = None
        self.rl = None
        self.device = torch.device("cpu")  # Default to CPU, will be overridden by config

        # Load configuration if file exists
        if os.path.exists(config_path):
            self._load_config()
            self._validate_config()

    def get(self, key: str, default: Any = None) -> Any:
        """Get the value for a given key or return the default value if the key doesn't exist."""
        return getattr(self, key, default)

    def __getitem__(self, key: str) -> Any:
        """Get the value for a given key, also to make it subscriptable."""
        return getattr(self, key)

    def _load_config(self):
        """Load configuration from YAML file."""
        with open(self.config_path) as f:
            config_dict = yaml.safe_load(f)

        self.pde_type = config_dict.get("pde_type", "heat")
        pde_config = config_dict.get("pde_configs", {}).get(self.pde_type, {})
        model_config = config_dict.get("model", {})

        self.device = resolve_device(config_dict.get("device", "mps"))

        architecture = pde_config.get("architecture", model_config.get("architecture", "fourier"))
        arch_config = {**model_config, **config_dict.get("architectures", {}).get(architecture, {})}
        self.model = ModelConfig.from_architecture(
            architecture,
            arch_config,
            input_dim=pde_config.get("input_dim", model_config.get("input_dim", 2)),
            output_dim=pde_config.get("output_dim", model_config.get("output_dim", 1)),
        )

        self.training = TrainingConfig.from_dict(config_dict.get("training", {}))

        self.rl = RLConfig.from_dict(config_dict.get("rl", {}))

    def _validate_config(self):
        """Validate configuration parameters."""
        if self.model.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.model.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.model.output_dim <= 0:
            raise ValueError("output_dim must be positive")
        if self.model.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if self.model.activation not in ["tanh", "relu", "gelu", "leaky_relu", "sigmoid"]:
            raise ValueError(f"Invalid activation: {self.model.activation}")

        if self.training.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.training.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.training.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
