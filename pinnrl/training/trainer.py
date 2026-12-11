"""``PDETrainer``: the single training loop (epoch-based ``train`` and step-based ``train_steps``)."""

import functools
import json
import logging
import math
import os
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm

from pinnrl import plots
from pinnrl.training.adaptive_weights import AdaptiveLossWeights

if TYPE_CHECKING:
    from pinnrl.config import Config
    from pinnrl.pdes.custom import CustomPDE
    from pinnrl.pdes.pde_base import PDEBase


def save_training_metrics(
    history: dict[str, Any],
    experiment_dir: str,
    metadata: dict[str, Any] | None = None,
):
    """Save training metrics to JSON files.

    Writes the same history to ``metrics.json`` and ``history.json``. When
    ``metadata`` is given it is merged into an existing ``metadata.json`` and
    stamped with ``last_updated``.

    Args:
        history: Dictionary containing training metrics
        experiment_dir: Directory to save the metrics
        metadata: Optional metadata about the experiment

    Returns:
        Path of ``history.json``.
    """
    # Create experiment directory if it doesn't exist
    os.makedirs(experiment_dir, exist_ok=True)

    # Convert NumPy arrays to Python lists in history
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj

    serializable_history = convert_to_serializable(history)

    # Save metrics.json directly in the experiment directory
    metrics_file = os.path.join(experiment_dir, "metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(serializable_history, f, indent=2)

    # Save history.json directly in the experiment directory
    history_file = os.path.join(experiment_dir, "history.json")
    with open(history_file, "w") as f:
        json.dump(serializable_history, f, indent=2)

    # Save metadata if provided
    if metadata:
        metadata_file = os.path.join(experiment_dir, "metadata.json")

        # Update existing metadata if it exists
        if os.path.exists(metadata_file):
            try:
                with open(metadata_file) as f:
                    existing_metadata = json.load(f)
                # Update with new metadata
                existing_metadata.update(metadata)
                metadata = existing_metadata
            except Exception:
                pass

        # Add timestamp
        metadata["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Convert metadata to serializable format
        serializable_metadata = convert_to_serializable(metadata)

        with open(metadata_file, "w") as f:
            json.dump(serializable_metadata, f, indent=2)

    return history_file


def _in_precision(method):
    """Run a trainer method with float64 as PyTorch's default type when the trainer is float64.

    The problem draws its points, and builds its constants, in the default type.
    """

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        previous = torch.get_default_dtype()
        if getattr(self, "_dtype", None) is not torch.float64 or previous == torch.float64:
            return method(self, *args, **kwargs)
        from pinnrl.training.least_squares import default_dtype

        with default_dtype(torch.float64):
            return method(self, *args, **kwargs)

    return wrapped


def duration(seconds: float) -> str:
    """A duration for a person: ``29 s`` under two minutes, ``3.4 min`` above."""
    return f"{seconds:.0f} s" if seconds < 120.0 else f"{seconds / 60.0:.1f} min"


def _as_float(value):
    return value.item() if isinstance(value, torch.Tensor) else value


class PDETrainer:
    """Trainer for Physics-Informed Neural Networks."""

    def __init__(
        self,
        model: nn.Module,
        pde: "PDEBase",
        config: "Config",
        device: torch.device | None = None,
        bandit_sampler=None,
    ):
        """Initialize trainer.

        Args:
            model: PINN model.
            pde: PDE instance.
            config: Full configuration object. Optimizer, scheduler, early
                stopping and loss settings all come from ``config.training``.
            device: Device to train on.
            bandit_sampler: Optional ``ResidualBanditSampler``. When given (or when
                ``collocation_distribution`` is ``"adaptive"``) collocation points
                come from the experimental RL bandit sampler.
        """
        # An explicit device wins, then config.device, then MPS if available, else CPU
        self.device = device or (
            config.device
            if hasattr(config, "device")
            else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        )

        self.model = model.to(self.device)
        self.pde = pde
        self.config = config
        self.validation_frequency = config.training.validation_frequency
        wanted = getattr(getattr(config, "model", None), "conditions", "loss")
        if wanted == "built_in" and getattr(self.model, "conditions", None) is None:
            pde.build_in(self.model)  # u = g + d N: the initial and boundary data hold exactly
        order = getattr(pde, "highest_derivative_order", lambda: None)()
        kinked = (nn.ReLU, nn.LeakyReLU, nn.ReLU6, nn.PReLU, nn.Hardtanh)
        if (order is None or order >= 2) and any(isinstance(m, kinked) for m in model.modules()):
            warnings.warn(
                "The network has a piecewise-linear activation (ReLU and its kind). Its second "
                "derivative by automatic differentiation is zero almost everywhere and leaves "
                "out the jumps of the first, so an equation with a second derivative is "
                "trained on a residual that is not the function's. Use 'tanh' or 'gelu'.",
                stacklevel=2,
            )

        # Setup logging up-front so optimizer init can warn through self.logger.
        self._setup_logging()
        self._set_precision()

        # Setup optimizer
        self._num_epochs = config.training.num_epochs
        self._initialize_optimizer_and_scheduler()

        # Training history
        self.history: dict[str, list[Any]] = {
            "train_loss": [],
            "val_loss": [],
            "residual_loss": [],
            "boundary_loss": [],
            "initial_loss": [],
            "learning_rate": [],
            "loss_weights": [],  # adaptive weights at the end of each epoch that updated them
        }
        self._latest_loss_weights = None  # set by every adaptive step, recorded per epoch

        es_cfg = config.training.early_stopping
        self.early_stopping_enabled = es_cfg.enabled
        self.patience = es_cfg.patience
        self.min_delta = float(es_cfg.min_delta)
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        self.use_rl = (
            bandit_sampler is not None
            or getattr(config.training, "collocation_distribution", None) == "adaptive"
        )
        if bandit_sampler is not None:
            pde.bandit_sampler = bandit_sampler

        # Initialize adaptive weights handler if enabled
        self.use_adaptive_weights = config.training.adaptive_weights.enabled
        if self.use_adaptive_weights:
            self.adaptive_weights: AdaptiveLossWeights | None = AdaptiveLossWeights(
                strategy=config.training.adaptive_weights.strategy,
                alpha=config.training.adaptive_weights.alpha,
                eps=config.training.adaptive_weights.eps,
                initial_weights=config.training.adaptive_weights.initial_weights,
            )
        else:
            self.logger.info("Adaptive weights are disabled")
            self.adaptive_weights = None

    def _setup_logging(self):
        """Use the module logger; console output is configured by the application.

        A library must not configure the root logger: ``pinnrl-train`` sets up
        console logging in its entry point, and notebooks stay quiet unless the
        user enables ``logging.getLogger("pinnrl")``.
        """
        self.logger = logging.getLogger(__name__)

    def setup_experiment_logging(self, experiment_dir=None):
        """Log to ``<experiment_dir>/experiment.log``, replacing earlier file handlers.

        Args:
            experiment_dir: Directory for the experiment; ``None`` is a no-op.
        """
        if experiment_dir:
            # Remove all FileHandlers from the logger
            for handler in self.logger.handlers[:]:
                if isinstance(handler, logging.FileHandler):
                    self.logger.removeHandler(handler)

            # Add experiment-specific log file handler
            log_file = os.path.join(experiment_dir, "experiment.log")
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            )
            file_handler.setLevel(logging.INFO)
            self.logger.addHandler(file_handler)
            # The run log records INFO even when the application logs at WARNING.
            if self.logger.getEffectiveLevel() > logging.INFO:
                self.logger.setLevel(logging.INFO)
            self.logger.info(f"Experiment logs will be saved to {log_file}")

    @_in_precision
    def _compute_validation_loss(self, num_points: int = 1000) -> dict[str, float]:
        """Compute the loss on freshly drawn uniform collocation points.

        ``total_loss`` is ``PDEBase.compute_loss``'s total: static
        ``loss_weights``, or unit physics weights when adaptive weighting is on.
        Leaves the model in eval mode.

        Args:
            num_points: Number of validation points.

        Returns:
            ``{"total_loss", "residual_loss", "boundary_loss", "initial_loss"}`` as floats.
        """
        self.model.eval()

        # Generate validation points
        x_val, t_val = self.pde.generate_collocation_points(num_points)
        x_val = x_val.to(self.device).requires_grad_(True)
        t_val = t_val.to(self.device).requires_grad_(True)

        # Compute losses
        losses = self.pde.compute_loss(self.model, x_val, t_val)

        return {
            "total_loss": losses["total"].item(),
            "residual_loss": losses["residual"].item(),
            "boundary_loss": losses["boundary"].item(),
            "initial_loss": losses["initial"].item(),
        }

    def _update_scheduler(self, val_loss=None):
        """Step the LR scheduler.

        ReduceLROnPlateau gets ``val_loss`` (``train`` passes the epoch-mean
        training loss), or the last recorded train loss when it is ``None``.
        """
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            if val_loss is None:
                val_loss = self.history["train_loss"][-1]
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    def _warmup_epochs(self) -> int:
        sched_cfg = self.config.training.learning_rate_scheduler
        return 0 if sched_cfg is None else int(sched_cfg.warmup_epochs or 0)

    def _apply_warmup(self, epoch: int) -> None:
        """Linear LR warm-up over the first ``warmup_epochs`` epochs (first-order phase only)."""
        warmup = self._warmup_epochs()
        if warmup > 0 and epoch < warmup and not getattr(self, "_is_lbfgs", False):
            lr = self.config.training.learning_rate * (epoch + 1) / warmup
            for group in self.optimizer.param_groups:
                group["lr"] = lr

    def _save_live_snapshot(
        self,
        experiment_dir: str,
        epoch: int,
        grid_size: int = 60,
    ) -> None:
        """Persist a small grid of predictions + residuals for the live dashboard.

        Writes ``live_snapshot.npz`` with predicted ``u`` (output channel 0) and
        residual fields on a ``grid_size``² grid: ``(x, t)`` for 1-D PDEs,
        ``(x1, x2)`` at the mid time for 2-D. The dashboard's Monitor sub-tab polls this
        file via the existing ``dcc.Interval`` and renders ``go.Surface``
        plots, giving the user a live view of the solution as it converges.

        Wrapped in a broad ``except`` because viz failures must never crash
        the training loop.
        """
        if not experiment_dir:
            return
        try:
            dim = int(getattr(self.pde, "dimension", 1))
            time_lo, time_hi = float(self.pde.time_domain[0]), float(self.pde.time_domain[1])
            self.model.eval()

            if dim <= 1:
                x_lo, x_hi = float(self.pde.domain[0][0]), float(self.pde.domain[0][1])
                xs = np.linspace(x_lo, x_hi, grid_size, dtype=np.float32)
                ts = np.linspace(time_lo, time_hi, grid_size, dtype=np.float32)
                xx, tt = np.meshgrid(xs, ts, indexing="xy")
                x_flat = torch.tensor(xx.reshape(-1, 1), device=self.device)
                t_flat = torch.tensor(tt.reshape(-1, 1), device=self.device)
                with torch.no_grad():
                    u_pred = self.model(torch.cat([x_flat, t_flat], dim=1))
                # Multi-channel outputs (dataset modes) collapse to channel 0
                # for the dashboard surface plot.
                u_pred_np = u_pred.detach().cpu().numpy()
                if u_pred_np.ndim == 2 and u_pred_np.shape[-1] > 1:
                    u_pred_np = u_pred_np[..., 0]
                u_pred_np = u_pred_np.reshape(grid_size, grid_size)

                # Residual needs grad → enable then detach.
                x_g = x_flat.detach().clone().requires_grad_(True)
                t_g = t_flat.detach().clone().requires_grad_(True)
                try:
                    residual = self.pde.compute_residual(self.model, x_g, t_g)
                    residual_np = residual.detach().cpu().numpy().reshape(grid_size, grid_size)
                except Exception:
                    residual_np = np.zeros_like(u_pred_np)

                np.savez(
                    os.path.join(experiment_dir, "live_snapshot.npz"),
                    axis_x=xs,
                    axis_y=ts,
                    u_pred=u_pred_np,
                    residual=residual_np,
                    epoch=int(epoch),
                    dimension=1,
                    x_label="x",
                    y_label="t",
                    fixed_t=float("nan"),
                )
            else:
                x1_lo, x1_hi = float(self.pde.domain[0][0]), float(self.pde.domain[0][1])
                x2_lo, x2_hi = float(self.pde.domain[1][0]), float(self.pde.domain[1][1])
                fixed_t = 0.5 * (time_lo + time_hi)
                xs1 = np.linspace(x1_lo, x1_hi, grid_size, dtype=np.float32)
                xs2 = np.linspace(x2_lo, x2_hi, grid_size, dtype=np.float32)
                xx1, xx2 = np.meshgrid(xs1, xs2, indexing="xy")
                x_flat = torch.tensor(
                    np.stack([xx1.reshape(-1), xx2.reshape(-1)], axis=1),
                    device=self.device,
                    dtype=torch.float32,
                )
                t_flat = torch.full(
                    (x_flat.shape[0], 1), fixed_t, dtype=torch.float32, device=self.device
                )
                with torch.no_grad():
                    u_pred = self.model(torch.cat([x_flat, t_flat], dim=1))
                u_pred_np = u_pred.detach().cpu().numpy()
                if u_pred_np.ndim == 2 and u_pred_np.shape[-1] > 1:
                    u_pred_np = u_pred_np[..., 0]
                u_pred_np = u_pred_np.reshape(grid_size, grid_size)

                x_g = x_flat.detach().clone().requires_grad_(True)
                t_g = t_flat.detach().clone().requires_grad_(True)
                try:
                    residual = self.pde.compute_residual(self.model, x_g, t_g)
                    residual_np = residual.detach().cpu().numpy()
                    if residual_np.ndim == 2 and residual_np.shape[-1] > 1:
                        residual_np = residual_np[..., 0]
                    residual_np = residual_np.reshape(grid_size, grid_size)
                except Exception:
                    residual_np = np.zeros_like(u_pred_np)

                np.savez(
                    os.path.join(experiment_dir, "live_snapshot.npz"),
                    axis_x=xs1,
                    axis_y=xs2,
                    u_pred=u_pred_np,
                    residual=residual_np,
                    epoch=int(epoch),
                    dimension=2,
                    x_label="x1",
                    y_label="x2",
                    fixed_t=float(fixed_t),
                )
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.debug(f"Live snapshot skipped: {exc}")
        finally:
            self.model.train()

    def _set_precision(self) -> None:
        """Put the network in ``training.precision`` (``auto``: float64 with ``lm``, ``filter``).

        In float64 the trainer's loops run with float64 as PyTorch's default type, so the
        problem draws its points in it; the fixed boundary and initial points are redrawn.
        """
        training = self.config.training
        precision = getattr(training, "precision", "auto")
        squares = getattr(training, "optimizer", "adam") in ("lm", "filter")
        if precision == "auto":
            precision = "float64" if squares and self.device.type != "mps" else "float32"
            if squares and precision == "float32":
                self.logger.warning(
                    "MPS has no float64: the least-squares optimizers run in float32 there, "
                    "which caps their accuracy. Use device 'cpu' for float64."
                )
        self._dtype = torch.float64 if precision == "float64" else torch.float32
        if self._dtype is torch.float64:
            from pinnrl.training.least_squares import to_double

            self.model.double()
            to_double(self.pde)

    def _collect_optimizable_params(self):
        """Combine model weights with any trainable PDE parameters (inverse mode).

        In forward mode the PDE contributes nothing and the result is identical
        to ``self.model.parameters()``.
        """
        params = list(self.model.parameters())
        if hasattr(self.pde, "trainable_parameters_iter"):
            params += list(self.pde.trainable_parameters_iter())
        return params

    def _build_adam(self, params):
        """Adam over ``params``; the PDE's unknowns get no weight decay.

        Weight decay is a regularizer for the network's weights. Applied to an
        identified coefficient or to the weights of an unknown function it is a
        prior toward zero, and with Adam's normalization it drives any
        parameter with a weak data gradient to zero at the learning rate.
        """
        pde_ids = set()
        if hasattr(self.pde, "trainable_parameters_iter"):
            pde_ids = {id(p) for p in self.pde.trainable_parameters_iter()}
        groups = [{"params": [p for p in params if id(p) not in pde_ids]}]
        pde_params = [p for p in params if id(p) in pde_ids]
        if pde_params:
            groups.append({"params": pde_params, "weight_decay": 0.0})
        return optim.Adam(
            groups,
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )

    def _build_lbfgs(self, params):
        cfg = self.config.training.lbfgs
        return optim.LBFGS(
            params,
            lr=self.config.training.learning_rate,
            history_size=cfg.history_size,
            max_iter=cfg.max_iter,
            line_search_fn=cfg.line_search_fn,
            tolerance_grad=cfg.tolerance_grad,
            tolerance_change=cfg.tolerance_change,
        )

    def _build_scheduler(self, force_reduce_lr: bool = False):
        """Build the LR scheduler; ``None`` means a constant learning rate.

        ``cosine`` anneals over the planned epochs minus ``warmup_epochs`` down to ``min_lr``;
        ``reduce_lr`` is ReduceLROnPlateau. ``force_reduce_lr`` (L-BFGS) turns
        any non-constant type into ReduceLROnPlateau.
        """
        sched_cfg = self.config.training.learning_rate_scheduler
        scheduler_type = "constant" if sched_cfg is None else sched_cfg.type
        if scheduler_type == "constant":
            return None
        if force_reduce_lr or scheduler_type == "reduce_lr":
            if force_reduce_lr and scheduler_type != "reduce_lr":
                self.logger.warning(
                    "L-BFGS uses an internal line search; overriding scheduler "
                    f"'{scheduler_type}' with ReduceLROnPlateau."
                )
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=self.config.training.learning_rate_scheduler.factor,
                patience=self.config.training.learning_rate_scheduler.patience,
                min_lr=self.config.training.learning_rate_scheduler.min_lr,
            )
        if scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, self._num_epochs - self._warmup_epochs()),
                eta_min=self.config.training.learning_rate_scheduler.min_lr,
            )
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    def _initialize_optimizer_and_scheduler(self):
        """Initialize optimizer and learning rate scheduler.

        Branches on ``training.optimizer``:
          - ``adam``       : standard first-order training.
          - ``lbfgs``      : closure-based quasi-Newton training (full batch).
          - ``adam_lbfgs`` : Adam first, switch to L-BFGS after epoch
            ``int(adam_lbfgs_switch_ratio * num_epochs)`` of the planned run.

        Trainable PDE parameters (inverse mode) are added to the optimizer
        alongside the model weights. While L-BFGS runs, a non-constant
        scheduler is replaced by ReduceLROnPlateau.
        """
        optimizer_type = getattr(self.config.training, "optimizer", "adam")
        params = self._collect_optimizable_params()

        self._is_squares = optimizer_type in ("lm", "filter")  # optimizers that take the points
        if optimizer_type == "lm":
            from pinnrl.training.least_squares import LevenbergMarquardt

            cfg = self.config.training.lm
            self.optimizer = LevenbergMarquardt(
                self.pde,
                self.model,
                damping=cfg.damping,
                tries=cfg.tries,
                last_layer=cfg.last_layer,
                warm_steps=cfg.warm_steps,
            )
            self._is_lbfgs = False
        elif optimizer_type == "filter":
            from pinnrl.training.least_squares import KalmanFilter

            cfg = self.config.training.filter
            self.optimizer = KalmanFilter(
                self.pde,
                self.model,
                prior=cfg.prior,
                memory=cfg.memory,
                shortest=cfg.shortest,
                cap=cfg.cap,
            )
            self._is_lbfgs = False
        elif optimizer_type == "lbfgs":
            self.optimizer = self._build_lbfgs(params)
            self._is_lbfgs = True
        else:
            # Both "adam" and "adam_lbfgs" start with Adam.
            self.optimizer = self._build_adam(params)
            self._is_lbfgs = False

        self._optimizer_type = optimizer_type
        self._plan_epochs(self._num_epochs)

    def _plan_epochs(self, num_epochs: int) -> None:
        """Size the LR schedule and the Adam -> L-BFGS switch for a ``num_epochs`` run.

        The run starts from ``training.learning_rate``, not from wherever the
        previous run's schedule left the optimizer.
        """
        self._num_epochs = num_epochs
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] = self.config.training.learning_rate
        if self._optimizer_type == "adam_lbfgs":
            ratio = getattr(self.config.training, "adam_lbfgs_switch_ratio", 0.7)
            self._switch_epoch: int | None = max(1, int(num_epochs * ratio))
        else:
            self._switch_epoch = None
        # The least-squares optimizers set their own step: no learning rate, so no schedule.
        self.scheduler = (
            None if self._is_squares else self._build_scheduler(force_reduce_lr=self._is_lbfgs)
        )

    def _switch_to_lbfgs(self):
        """Hot-swap the optimizer to L-BFGS for the second phase of adam_lbfgs."""
        params = self._collect_optimizable_params()
        self.optimizer = self._build_lbfgs(params)
        self._is_lbfgs = True
        self.scheduler = self._build_scheduler(force_reduce_lr=True)

    #: An L-BFGS step whose loss is not finite, or exceeds the loss before the step by this
    #: factor, is rolled back (the line search can step to an unbounded loss on a rough network).
    LBFGS_BLOWUP_FACTOR = 10.0
    #: After this many rolled-back steps in a row the trainer returns to Adam.
    LBFGS_MAX_FAILURES = 3

    def _lbfgs_step(self, x_batch, t_batch):
        """One L-BFGS optimizer step using a recompute-loss closure, with a safeguard.

        The parameters are snapshotted before the step. If the loss after the
        step is not finite or more than ``LBFGS_BLOWUP_FACTOR`` times the loss
        before it, the snapshot is restored and the L-BFGS learning rate is
        halved; after ``LBFGS_MAX_FAILURES`` such steps in a row the optimizer
        falls back to Adam for the rest of the run.
        """
        captured: dict[str, torch.Tensor] = {}
        params = self._collect_optimizable_params()
        snapshot = [p.detach().clone() for p in params]
        before: list[float] = []

        def closure():
            self.optimizer.zero_grad()
            losses = self.pde.compute_loss(self.model, x_batch, t_batch)
            total = losses["total"]
            if not before:
                before.append(float(total.detach()))
            total.backward()
            captured["losses"] = losses
            return total

        self.optimizer.step(closure)
        # (the loss needs autograd for the residual's derivatives, so no ``no_grad`` here)
        after = self.pde.compute_loss(self.model, x_batch, t_batch)
        value = float(after["total"].detach())
        blew_up = not math.isfinite(value) or (
            before and math.isfinite(before[0]) and value > self.LBFGS_BLOWUP_FACTOR * before[0]
        )
        if blew_up:
            with torch.no_grad():
                for p, s in zip(params, snapshot, strict=True):
                    p.copy_(s)
            self._lbfgs_failures = getattr(self, "_lbfgs_failures", 0) + 1
            for group in self.optimizer.param_groups:
                group["lr"] = group["lr"] * 0.5
            self.logger.warning(
                "L-BFGS step rolled back (loss %s after %s); lr halved to %.3g",
                value,
                before[0] if before else "?",
                self.optimizer.param_groups[0]["lr"],
            )
            if self._lbfgs_failures >= self.LBFGS_MAX_FAILURES:
                self.logger.warning(
                    "L-BFGS failed %d times in a row: back to Adam", self._lbfgs_failures
                )
                self.optimizer = self._build_adam(params)
                self._is_lbfgs = False
                self._lbfgs_failures = 0
                self.scheduler = self._build_scheduler()
            captured["losses"] = self.pde.compute_loss(self.model, x_batch, t_batch)
            return captured["losses"]
        self._lbfgs_failures = 0
        if "losses" not in captured:
            # Defensive: torch's LBFGS.step always evaluates the closure at least once.
            captured["losses"] = self.pde.compute_loss(self.model, x_batch, t_batch)
        return captured["losses"]

    def _sample_batch(self, batch_size: int, progress: float):
        """Draw one batch of collocation points with the configured strategy.

        ``progress`` in [0, 1] is passed to the adaptive (bandit) sampler.
        """
        # Generate batch of collocation points; adaptive samplers need the model
        sampling_strategy = (
            "adaptive" if self.use_rl else self.config.training.collocation_distribution
        )
        sampling_kwargs: dict[str, Any] = {}
        if sampling_strategy in ("residual_based", "adaptive"):
            sampling_kwargs["model"] = self.model
        if sampling_strategy == "adaptive":
            sampling_kwargs["progress"] = progress
        x_batch, t_batch = self.pde.generate_collocation_points(
            batch_size, strategy=sampling_strategy, **sampling_kwargs
        )
        return x_batch.to(self.device), t_batch.to(self.device)

    def _adaptive_total(self, losses):
        """Replace ``losses["total"]`` with the adaptively weighted objective."""
        # Adaptive weighting reweights the physics components only
        # (residual / boundary / initial); the data term keeps its static
        # ``loss_weights["data"]``. In ``data_only`` mode those
        # are zero contributions to the objective, so adaptive
        # weighting is a no-op and we trust the total assembled by
        # ``PDEBase.compute_loss`` (already ``data`` only).
        training_mode = self.config.training.mode
        if training_mode == "data_only":
            return
        component_names = ["residual", "boundary", "initial"]
        assert self.adaptive_weights is not None  # only called with use_adaptive_weights
        if self.config.training.adaptive_weights.strategy == "lrw":
            # Learning-rate weighting balances the gradient norm of each component
            # (over the model parameters, not trainable PDE parameters).
            # torch.autograd.grad leaves .grad untouched, so the total backward in
            # _step() sees only its own gradient; components without a graph count as 0.
            params = [p for p in self.model.parameters() if p.requires_grad]
            grad_norms = []
            for name in component_names:
                loss = losses[name]
                grad_norm = 0.0
                if loss.requires_grad:
                    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                    grad_norm = sum(g.norm().item() ** 2 for g in grads if g is not None)
                grad_norms.append(torch.tensor(grad_norm**0.5, device=self.device))
            weights = self.adaptive_weights.update(gradients=torch.stack(grad_norms))
        else:
            # Relative error weighting balances the component values themselves.
            components = torch.stack([losses[name].detach() for name in component_names])
            weights = self.adaptive_weights.update(losses=components)

        losses["total"] = self.pde.weighted_total(losses, *weights[:3])

        self.logger.debug(
            "Adaptive weights (%s): %s",
            self.config.training.adaptive_weights.strategy,
            {name: float(weights[i]) for i, name in enumerate(component_names) if i < len(weights)},
        )

        # train() records the last weights of each epoch, so loss_weights lines
        # up with the other per-epoch series.
        if isinstance(weights, torch.Tensor):
            self._latest_loss_weights = weights.detach().cpu().numpy()
        else:
            self._latest_loss_weights = np.array(weights)

    def _step(self, x_batch, t_batch):
        """One optimizer step on a batch; returns the loss components.

        Shared by :meth:`train` and :meth:`train_steps`. Applies adaptive loss
        weighting (if enabled) and gradient clipping of the model parameters, or
        an L-BFGS closure step (no adaptive weighting, no clipping).
        """
        if getattr(self, "_is_lbfgs", False):
            return self._lbfgs_step(x_batch, t_batch)
        if getattr(self, "_is_squares", False):
            return self.optimizer.step(x_batch, t_batch)
        self.optimizer.zero_grad()
        losses = self.pde.compute_loss(self.model, x_batch, t_batch)
        if self.use_adaptive_weights:
            self._adaptive_total(losses)
        losses["total"].backward()
        if self.config.training.gradient_clipping > 0:
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.training.gradient_clipping
            )
        self.optimizer.step()
        return losses

    def train_windows(
        self,
        cutoffs: Sequence[float],
        steps_per_window: int,
        resample_every: int = 50,
        lbfgs_steps: int = 0,
    ) -> dict[str, Any]:
        """Time-marching (H04): train on ``[t0, cutoff]`` for each cutoff in turn, then on everything.

        Collocation points, observations and sensor records beyond the current
        cutoff are left out (``pde.time_cutoff``); the network, the optimizer
        and the identified unknowns carry over between windows, so each window
        starts from the solution of the previous one. The last cutoff should be
        the end of the time domain. ``lbfgs_steps`` adds an L-BFGS finish on the
        whole domain.

        Returns:
            ``{"steps", "train_time_s", "loss", "windows"}`` with the per-step loss
            concatenated over the windows.
        """
        loss_curve: list[float] = []
        train_time = 0.0
        steps = 0
        windows = []
        try:
            for cutoff in cutoffs:
                self.pde.time_cutoff = float(cutoff)
                result = self.train_steps(num_steps=steps_per_window, resample_every=resample_every)
                loss_curve += list(result["loss"])
                train_time += float(result["train_time_s"])
                steps += int(result["steps"])
                windows.append({"cutoff": float(cutoff), "final_loss": loss_curve[-1]})
        finally:
            self.pde.time_cutoff = None
        if lbfgs_steps > 0:
            self._switch_to_lbfgs()
            for group in self.optimizer.param_groups:
                group["lr"] = 1.0
            result = self.train_steps(num_steps=lbfgs_steps, resample_every=resample_every)
            loss_curve += list(result["loss"])
            train_time += float(result["train_time_s"])
            steps += int(result["steps"])
        return {"steps": steps, "train_time_s": train_time, "loss": loss_curve, "windows": windows}

    @_in_precision
    def train_steps(
        self,
        num_steps: int | None = None,
        time_budget_s: float | None = None,
        sample_fn: Callable | None = None,
        resample_every: int = 1,
        checkpoints: Sequence[float] = (),
        on_checkpoint: Callable | None = None,
    ) -> dict[str, Any]:
        """Step-based training loop for benchmarks and studies.

        Runs :meth:`_step` (the same update as :meth:`train`) until
        ``num_steps`` steps or until training time reaches ``time_budget_s``.
        Training time is the summed wall-clock of sampling plus optimizer steps;
        checkpoint callbacks are excluded. There is no validation, early
        stopping, LR warm-up or scheduling, progress bar or disk I/O.

        Args:
            num_steps: Stop after this many steps.
            time_budget_s: Stop once training time reaches this many seconds.
            sample_fn: ``sample_fn(model, progress) -> (x, t)``, where ``progress``
                in [0, 1) is the elapsed fraction of the time budget (or of
                ``num_steps`` without one); defaults to the configured
                collocation strategy with ``config.training.batch_size``.
            resample_every: Draw new points every N steps and reuse them between.
            checkpoints: Increasing training-time marks (seconds).
            on_checkpoint: Called as ``on_checkpoint(step, train_time_s, model)``
                when training time first passes each mark.

        Returns:
            ``{"steps", "train_time_s", "loss"}`` with the per-step total loss.

        Raises:
            ValueError: If neither ``num_steps`` nor ``time_budget_s`` is given.
        """
        if num_steps is None and time_budget_s is None:
            raise ValueError("Pass num_steps, time_budget_s, or both.")
        if sample_fn is None:
            batch_size = self.config.training.batch_size

            def sample_fn(_model, progress):
                return self._sample_batch(batch_size, progress)

        pending = list(checkpoints)
        loss_curve = []
        clock = 0.0
        step = 0
        x_batch = t_batch = None
        self.model.train()
        while (num_steps is None or step < num_steps) and (
            time_budget_s is None or clock < time_budget_s
        ):
            if time_budget_s is not None:
                progress = clock / time_budget_s
            else:
                assert num_steps is not None  # one of the two is given, checked above
                progress = step / num_steps
            start = time.perf_counter()
            if step % resample_every == 0:
                x_batch, t_batch = sample_fn(self.model, progress)
            losses = self._step(x_batch, t_batch)
            loss_value = float(losses["total"].item())  # syncs MPS/CUDA before the clock stops
            clock += time.perf_counter() - start
            step += 1
            loss_curve.append(loss_value)
            while pending and clock >= pending[0]:
                pending.pop(0)
                if on_checkpoint is not None:
                    on_checkpoint(step, clock, self.model)
                    self.model.train()
        return {"steps": step, "train_time_s": clock, "loss": loss_curve}

    @_in_precision
    def train(
        self,
        num_epochs: int | None = None,
        batch_size: int | None = None,
        num_points: int | None = None,
        experiment_dir: str | None = None,
        progress: bool = True,
    ):
        """Train the model.

        Each epoch takes ``max(1, num_points // batch_size)`` optimizer steps on
        freshly sampled batches (one full batch when ``optimizer`` is ``lbfgs``). Every
        ``validation_frequency`` epochs (starting at epoch 0) it validates,
        logs, checks early stopping (patience counted in epochs) and, with
        ``experiment_dir``, saves history, metadata and the live snapshot.

        Each call is planned as its own run: the learning rate restarts at
        ``training.learning_rate`` and the schedule and the Adam -> L-BFGS
        switch are sized to ``num_epochs``. Weights, optimizer moments and
        history carry over from earlier calls.

        Args:
            num_epochs: Defaults to ``config.training.num_epochs``.
            batch_size: Defaults to ``config.training.batch_size``; capped at
                ``num_points``.
            num_points: Collocation points per epoch; defaults to
                ``config.training.num_collocation_points``.
            experiment_dir: Run folder for ``experiment.log``, ``metadata.json``,
                ``metrics.json``/``history.json``, ``live_snapshot.npz``,
                ``final_model.pt`` and ``visualizations/``; ``None`` writes nothing.
            progress: Show one tqdm progress bar over epochs.

        Returns:
            The training history dict (``self.history``).
        """
        training_cfg = self.config.training
        num_epochs = training_cfg.num_epochs if num_epochs is None else num_epochs
        batch_size = training_cfg.batch_size if batch_size is None else batch_size
        num_points = training_cfg.num_collocation_points if num_points is None else num_points
        if num_points < batch_size:
            batch_size = num_points
        # Each call is its own run: the LR restarts and cosine T_max and the
        # L-BFGS switch follow num_epochs. Weights and optimizer moments carry over.
        self._plan_epochs(num_epochs)
        self.model.train()
        architecture_name: Any
        if hasattr(self.model, "architecture_name"):
            architecture_name = self.model.architecture_name
        else:
            architecture_name = self.model.__class__.__name__

        # Log PDE and architecture information
        self.logger.info("=" * 50)
        self.logger.info(f"STARTING TRAINING FOR PDE: {self.pde.__class__.__name__}")
        self.logger.info(f"NEURAL NETWORK ARCHITECTURE: {architecture_name}")
        if hasattr(self.model, "model"):
            self.logger.info(f"MODEL STRUCTURE: {self.model.model}")
        self.logger.info(f"DEVICE: {self.device}")

        # Log adaptive weights configuration if enabled
        if self.use_adaptive_weights:
            self.logger.info("ADAPTIVE WEIGHTS ENABLED")
            self.logger.info(f"  Strategy: {self.config.training.adaptive_weights.strategy}")
            self.logger.info(f"  Alpha: {self.config.training.adaptive_weights.alpha}")
            self.logger.info(f"  Epsilon: {self.config.training.adaptive_weights.eps}")
        else:
            self.logger.info("ADAPTIVE WEIGHTS DISABLED")
            # Convert loss_weights to something printable
            weights_dict = {
                k: float(v) if isinstance(v, torch.Tensor) else v
                for k, v in self.config.training.loss_weights.items()
            }
            self.logger.info(f"  Fixed weights: {weights_dict}")
        self.logger.info("=" * 50)

        # Inverse-problem warm-up: announce trainable parameters and seed history
        # buckets so the dashboard can render trajectories from epoch 0.
        trainable_pde_params = {}
        if hasattr(self.pde, "_trainable_params"):
            trainable_pde_params = dict(self.pde._trainable_params)
        if trainable_pde_params:
            self.logger.info(
                "INVERSE MODE — identifying %d PDE parameter(s): %s",
                len(trainable_pde_params),
                list(trainable_pde_params.keys()),
            )
            for name in trainable_pde_params:
                self.history.setdefault(f"param_{name}", [])

        # L-BFGS requires deterministic full-batch loss; override batch_size
        # (the L-BFGS phase of adam_lbfgs does the same when it starts).
        if getattr(self, "_is_lbfgs", False) and batch_size != num_points:
            self.logger.warning(
                "L-BFGS optimizer requires full-batch updates; "
                f"overriding batch_size {batch_size} -> {num_points}."
            )
            batch_size = num_points

        # Adaptive weights are incompatible with the L-BFGS closure (per-component
        # gradient passes are too expensive); _step skips them during L-BFGS.
        if getattr(self, "_is_lbfgs", False) and self.use_adaptive_weights:
            self.logger.warning("Adaptive loss weighting is disabled while running L-BFGS.")

        # Record start time
        start_time = datetime.now()

        # Fields shared by the initial and the final metadata.json.
        run_info = {
            "pde_type": getattr(self.pde, "pde_type", type(self.pde).__name__),
            "pde_name": getattr(self.pde.config, "name", ""),
            "architecture": getattr(self.model, "architecture_name", type(self.model).__name__),
            "training_params": {
                "num_epochs": num_epochs,
                "batch_size": batch_size,
                "num_points": num_points,
                "validation_frequency": self.validation_frequency,
            },
            "collocation_distribution": (
                "adaptive" if self.use_rl else self.config.training.collocation_distribution
            ),
            "rl_enabled": self.use_rl,
            "optimizer": self._optimizer_type,
            "mode": self.config.training.mode,
            "trainable_parameters": list(trainable_pde_params.keys()),
            "true_parameters": dict(getattr(self.pde, "_true_parameters", {})),
        }

        # Create directories for visualizations and experiment data
        if experiment_dir:
            os.makedirs(experiment_dir, exist_ok=True)

            # Setup experiment-specific logging
            self.setup_experiment_logging(experiment_dir)

            # Create visualization directory
            viz_dir = os.path.join(experiment_dir, "visualizations")
            os.makedirs(viz_dir, exist_ok=True)

            # Create .running marker file
            running_file = os.path.join(experiment_dir, ".running")
            open(running_file, "w").close()

            initial_metadata = {
                "status": "running",
                "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_epochs": num_epochs,
                "current_epoch": 0,
                **run_info,
            }
            metadata_path = os.path.join(experiment_dir, "metadata.json")
            with open(metadata_path, "w") as f:
                json.dump(initial_metadata, f, indent=2)

        self.logger.info("Starting training...")

        # Initialize points history
        self.points_history = []

        # Emit an initial live snapshot so the Monitor tab has something to show
        # before the first epoch finishes.
        if experiment_dir:
            self._save_live_snapshot(experiment_dir, epoch=0)

        # tqdm.auto renders a widget in notebooks; refresh at most twice a second.
        pbar = tqdm(total=num_epochs, desc="Training", mininterval=0.5) if progress else None
        for epoch in range(num_epochs):
            self.model.train()
            self._apply_warmup(epoch)
            epoch_losses = []
            epoch_points = []  # Store all points for this epoch
            self._latest_loss_weights = None

            for _ in range(max(1, num_points // batch_size)):
                x_batch, t_batch = self._sample_batch(batch_size, epoch / max(1, num_epochs))
                epoch_points.append(torch.cat([x_batch, t_batch], dim=1).detach().cpu().numpy())
                losses = self._step(x_batch, t_batch)
                epoch_losses.append(float(losses["total"].item()))
            # L-BFGS epochs do not weight adaptively and record nothing; they
            # come after the Adam epochs, so the recorded epochs stay a prefix.
            if self._latest_loss_weights is not None:
                self.history["loss_weights"].append(self._latest_loss_weights)
            if pbar is not None:
                pbar.set_postfix(
                    loss=f"{epoch_losses[-1]:.3e}",
                    res=f"{losses['residual'].item():.3e}",
                    refresh=False,
                )
                pbar.update()

            # End of epoch
            avg_epoch_loss = sum(epoch_losses) / len(epoch_losses)
            points_array = np.concatenate(epoch_points, axis=0)
            self.points_history.append(points_array)

            # Update learning rate (the scheduler takes over after warm-up)
            if epoch >= self._warmup_epochs():
                self._update_scheduler(avg_epoch_loss)

            # Log metrics
            current_lr = self.optimizer.param_groups[0]["lr"]

            epoch_data = {
                "epoch": epoch,
                "train_loss": avg_epoch_loss,
                "residual_loss": _as_float(losses["residual"]),
                "boundary_loss": _as_float(losses["boundary"]),
                "initial_loss": _as_float(losses["initial"]),
                "learning_rate": current_lr,
            }
            if "data" in losses:
                epoch_data["data_loss"] = _as_float(losses["data"])
                self.history.setdefault("data_loss", [])

            # Capture each trainable PDE parameter's current value so the
            # dashboard can plot its trajectory in real time.
            if trainable_pde_params:
                for name, p in trainable_pde_params.items():
                    epoch_data[f"param_{name}"] = float(p.detach().cpu().item())

            # Add weights info if using adaptive weights
            if self.use_adaptive_weights and len(self.history["loss_weights"]) > 0:
                current_weights = self.history["loss_weights"][-1]
                weights_str = ""
                component_names = ["residual", "boundary", "initial"]
                for i, name in enumerate(component_names):
                    if i < len(current_weights):
                        weights_str += f", {name}_weight={float(current_weights[i]):.4f}"

            else:
                weights_str = ""

            # Update history
            for key, value in epoch_data.items():
                if key in self.history:
                    self.history[key].append(value)

            # Validation (if applicable)
            if epoch % self.validation_frequency == 0:
                val_losses = self._compute_validation_loss()
                self.history["val_loss"].append(val_losses["total_loss"])
                self.logger.info(
                    f"Epoch {epoch + 1}/{num_epochs}, "
                    f"Train Loss: {avg_epoch_loss:.6f}, "
                    f"Val Loss: {val_losses['total_loss']:.6f}, "
                    f"LR: {current_lr:.6f}{weights_str}"
                )

                # Early stopping check
                if self.early_stopping_enabled:
                    val_loss = val_losses["total_loss"]
                    if val_loss < self.best_val_loss - self.min_delta:
                        self.best_val_loss = val_loss
                        self.patience_counter = 0
                    else:
                        # Patience is in epochs; validation runs every validation_frequency.
                        self.patience_counter += self.validation_frequency

                    if self.patience_counter >= self.patience:
                        self.logger.info(
                            f"Early stopping triggered at epoch {epoch + 1}, "
                            f"best val loss: {self.best_val_loss:.6f}"
                        )
                        warnings.warn(
                            f"training stopped early, at epoch {epoch + 1} of {num_epochs}: the "
                            f"validation loss has not fallen by {self.min_delta:g} in "
                            f"{self.patience} epochs (best {self.best_val_loss:.3g}). "
                            "early_stopping=False trains to the end.",
                            stacklevel=2,
                        )
                        break

            # Periodic save of history and metadata
            if experiment_dir and epoch % self.validation_frequency == 0:
                save_training_metrics(self.history, experiment_dir)
                metadata_path = os.path.join(experiment_dir, "metadata.json")
                try:
                    with open(metadata_path) as f:
                        partial_metadata = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError):
                    partial_metadata = {}
                partial_metadata.update(
                    {
                        "current_epoch": epoch + 1,
                        "status": "running",
                        "final_loss": float(avg_epoch_loss),
                        "best_val_loss": (
                            float(self.best_val_loss)
                            if self.best_val_loss != float("inf")
                            else None
                        ),
                        "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                if trainable_pde_params:
                    partial_metadata["current_parameters"] = {
                        name: float(p.detach().cpu().item())
                        for name, p in trainable_pde_params.items()
                    }
                with open(metadata_path, "w") as f:
                    json.dump(partial_metadata, f, indent=2)
                # Refresh the live 3D snapshot for the dashboard.
                self._save_live_snapshot(experiment_dir, epoch=epoch + 1)

            # adam_lbfgs: hot-swap the optimizer once we cross the switch boundary.
            if (
                getattr(self, "_optimizer_type", "adam") == "adam_lbfgs"
                and not self._is_lbfgs
                and self._switch_epoch is not None
                and (epoch + 1) >= self._switch_epoch
            ):
                self.logger.info(f"Switching optimizer to L-BFGS at epoch {epoch + 1}")
                self._switch_to_lbfgs()
                batch_size = num_points  # L-BFGS needs the full batch
                if self.use_adaptive_weights:
                    self.logger.warning("Adaptive loss weighting is disabled while running L-BFGS.")

        if pbar is not None:
            pbar.close()

        # End of training
        train_time = (datetime.now() - start_time).total_seconds() / 60.0
        self.logger.info(f"Training completed in {duration(60.0 * train_time)}")

        # Save final visualizations and metrics
        if experiment_dir:
            # Create metadata with training information
            metadata = {
                **run_info,
                "status": "completed",
                "training_time_minutes": train_time,
                "total_epochs": num_epochs,
                "final_loss": (
                    float(self.history["train_loss"][-1]) if self.history["train_loss"] else None
                ),
                "best_val_loss": (
                    float(self.best_val_loss) if self.best_val_loss != float("inf") else None
                ),
                "early_stopping_triggered": (
                    self.patience_counter >= self.patience if self.early_stopping_enabled else False
                ),
                "current_epoch": len(self.history["train_loss"]),
                "start_time": start_time.strftime("%Y-%m-%d %H:%M:%S"),
                "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "domain": self.pde.domain,
                "time_domain": self.pde.time_domain,
                "boundary_conditions": self.pde.config.boundary_conditions,
                "initial_condition": self.pde.config.initial_condition,
                "pde_parameters": self.pde.config.parameters,
                "identified_parameters": (
                    self.pde.get_trainable_parameter_values() if trainable_pde_params else {}
                ),
            }

            # Save training history as metrics.json and history.json
            self.logger.info("Saving training metrics...")
            save_training_metrics(self.history, experiment_dir, metadata=metadata)

            # Final live snapshot reflects the trained model.
            self._save_live_snapshot(experiment_dir, epoch=len(self.history.get("train_loss", [])))

            # Remove .running marker
            running_file = os.path.join(experiment_dir, ".running")
            if os.path.exists(running_file):
                try:
                    os.remove(running_file)
                except OSError:
                    pass

            # Save the model directly in the experiment directory
            self.logger.info("Saving model...")
            model_path = os.path.join(experiment_dir, "final_model.pt")
            torch.save(self.model.state_dict(), model_path)
            # Field-valued unknowns (CustomPDE.unknown_functions) have weights of their own.
            if getattr(self.pde, "unknown_functions", None):
                torch.save(
                    cast("CustomPDE", self.pde).unknown_state_dict(),
                    os.path.join(experiment_dir, "unknown_functions.pt"),
                )

            # Save all plots using the save_plots method
            self.logger.info("Generating and saving all plots...")
            self.save_plots(viz_dir)

        return self.history

    def save_plots(self, save_dir):  # pragma: no cover
        """Write the post-training figures to ``save_dir``."""
        plots.save_training_plots(self, save_dir)
