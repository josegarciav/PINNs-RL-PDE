"""Neural network architectures for Physics-Informed Neural Networks (PINNs)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pinnrl.config import Config

import math

import torch

from .attention import AttentionNetwork, SelfAttention
from .autoencoder import AutoEncoder
from .base_network import BaseNetwork, ExactLayerNorm, InputType, NetworkConfig, OutputType
from .feedforward import FeedForwardNetwork
from .fno import FNOBlock, FNONetwork, SpectralConv1d
from .fourier import FourierFeatures, FourierNetwork
from .resnet import ResNet, ResNetBlock
from .siren import SIREN, SIRENLayer

__all__ = [
    "BaseNetwork",
    "ExactLayerNorm",
    "InputType",
    "OutputType",
    "NetworkConfig",
    "FeedForwardNetwork",
    "ResNet",
    "ResNetBlock",
    "SIREN",
    "SIRENLayer",
    "FourierNetwork",
    "FourierFeatures",
    "FNONetwork",
    "FNOBlock",
    "SpectralConv1d",
    "AutoEncoder",
    "AttentionNetwork",
    "SelfAttention",
    "PINNModel",
]


def _inside_function_transform() -> bool:
    """Whether a ``torch.func`` transform (``jvp``, ``vmap``, ``grad``) is active."""
    try:
        return torch._C._functorch.maybe_current_level() is not None
    except AttributeError:  # an older or newer torch without the hook: let the kernel decide
        return False


class PINNModel(BaseNetwork):
    """Physics-Informed Neural Network model factory.

    Builds the network named by ``config.model.architecture`` (``fourier``,
    ``resnet``, ``siren``, ``attention``, ``autoencoder``, ``fno``; anything
    else gives ``feedforward``) and stores it as ``self.model``.
    """

    def __init__(self, config: "Config", device=None, **kwargs):
        """Initialize the PINN model.

        Args:
            config: Configuration object with ``model`` and ``device``;
                ``config.model.device`` is set to the chosen device.
            device: Optional device to override config device
            **kwargs: Ignored.
        """
        # Store configuration
        self.config = config

        # Use provided device or get from config
        self.device = device if device is not None else config.device

        # Override device in config with the determined device
        config_with_device = config.model
        config_with_device.device = self.device

        # BaseNetwork reads the ModelConfig through its dict-like .get
        super().__init__(config_with_device)

        # Store architecture type
        self.architecture = config.model.architecture
        self.architecture_name = config.model.architecture  # More accessible name for metadata

        # Periodic inputs: a column the output is periodic in enters the inner network as the
        # cosine and the sine of its angle, so the periodicity holds whatever the weights are.
        periodic = config.model.get("periodic") or None
        outer_inputs = int(config.model.input_dim)
        if periodic is not None:
            rows = torch.as_tensor(periodic, dtype=torch.float64).reshape(-1, 3)
            columns = [int(c) for c in rows[:, 0].tolist()]
            if len(set(columns)) != len(columns) or not all(0 <= c < outer_inputs for c in columns):
                raise ValueError(
                    f"periodic names input columns {columns}; they must differ and lie in "
                    f"0..{outer_inputs - 1}"
                )
            if not bool((rows[:, 2] > rows[:, 1]).all()):
                raise ValueError(
                    f"periodic needs lo < hi in every [column, lo, hi]; got {periodic}"
                )
            config.model.input_dim = outer_inputs + len(columns)  # the inner network's inputs
        try:
            self.model: BaseNetwork = self._inner(config, config_with_device)
        finally:
            config.model.input_dim = outer_inputs
        #: ``[column, lo, hi]`` per input column the output is periodic in, or ``None``.
        self.periodic = None
        if periodic is not None:
            self.periodic = [[float(v) for v in row] for row in rows.tolist()]
            self._per_columns = columns
            self._per_kept = [c for c in range(outer_inputs) if c not in columns]
            # lo and 2 pi / (hi - lo), made at each precision asked for: in float64 the
            # period is the domain's to 1e-16, not a float32 value carried over.
            self._per_constants: dict = {}

        # Non-dimensionalization: an affine map of the inputs to [-1, 1] and of the
        # outputs to their physical scale, kept as buffers so a checkpoint carries them.
        bounds = config.model.get("input_bounds")
        scale = config.model.get("output_scale")
        offset = config.model.get("output_offset")
        self.scaled = bounds is not None or scale is not None or offset is not None
        if bounds is not None:
            b = torch.as_tensor(bounds, dtype=torch.float32)
            if b.shape != (config.model.input_dim, 2):
                raise ValueError(
                    f"input_bounds needs one (lo, hi) pair per input, {config.model.input_dim}; got {b.shape}"
                )
            self.register_buffer("_in_lo", b[:, 0])
            self.register_buffer("_in_span", (b[:, 1] - b[:, 0]).clamp_min(1e-12))
        else:
            self._in_lo = None
        k = config.model.output_dim
        self.register_buffer(
            "_out_scale",
            torch.as_tensor(scale if scale is not None else [1.0] * k, dtype=torch.float32).reshape(
                1, k
            ),
        )
        self.register_buffer(
            "_out_offset",
            torch.as_tensor(
                offset if offset is not None else [0.0] * k, dtype=torch.float32
            ).reshape(1, k),
        )

        # Explicitly move the model to the specified device
        self.model = self.model.to(self.device)
        self.to(self.device)
        #: Evaluate inputs that do not require grad through the compiled kernel
        #: (:mod:`pinnrl.native`) when it applies; set by ``build_trainer`` unless
        #: ``derivatives="autograd"``.
        self.native_values = False
        #: ``conditions(x, out) -> u``: the initial and boundary data built into the output,
        #: set by :meth:`pinnrl.pdes.pde_base.PDEBase.build_in`. ``built_in`` says which.
        self.conditions = None
        self.built_in = None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Weights saved before v0.6.0 have no output scaling: an unscaled network's is the identity.

        Without this a run folder of v0.4 or v0.5 does not reload (``Missing key(s) in
        state_dict: "_out_scale", "_out_offset"``). A network built with a scaling still
        needs both keys.
        """
        if not self.scaled:
            for name in ("_out_scale", "_out_offset"):
                state_dict.setdefault(prefix + name, getattr(self, name).detach().clone())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _inner(self, config: "Config", config_with_device) -> BaseNetwork:
        """The network named by ``config.model.architecture``."""
        if self.architecture == "fourier":
            return FourierNetwork(config_with_device)
        elif self.architecture == "resnet":
            # Create a specific configuration dictionary for ResNet
            resnet_config = {
                "input_dim": config.model.input_dim,
                "hidden_dim": config.model.hidden_dim,
                "output_dim": config.model.output_dim,
                "activation": config.model.activation,
                "dropout": config.model.dropout,
                "device": self.device,
            }

            # Make sure num_blocks is defined, using num_layers as fallback
            if hasattr(config.model, "num_blocks") and config.model.num_blocks is not None:
                resnet_config["num_blocks"] = config.model.num_blocks
            else:
                resnet_config["num_blocks"] = config.model.num_layers

            # Add hidden_dims if defined
            if hasattr(config.model, "hidden_dims") and config.model.hidden_dims is not None:
                resnet_config["hidden_dims"] = config.model.hidden_dims

            return ResNet(resnet_config)
        elif self.architecture == "siren":
            return SIREN(config_with_device)
        elif self.architecture == "attention":
            return AttentionNetwork(config_with_device)
        elif self.architecture == "autoencoder":
            return AutoEncoder(config_with_device)
        elif self.architecture == "fno":
            fno_config = {
                "input_dim": config.model.input_dim,
                "hidden_dim": config.model.hidden_dim,
                "output_dim": config.model.output_dim,
                "num_blocks": getattr(config.model, "num_blocks", None) or config.model.num_layers,
                "modes": config.model.get("modes", 16),
                "activation": config.model.activation,
                "device": self.device,
            }
            return FNONetwork(fno_config)
        else:  # Default to feedforward
            return FeedForwardNetwork(config_with_device)

    def embed(self, x, z):
        """The inner network's inputs at the points ``x``.

        ``z``: the points after the map of ``input_bounds`` (``x`` itself without one). Without
        periodic columns this is ``z``. With them, the other columns of ``z`` come first, then
        the cosines and then the sines of ``2 pi (x - lo) / (hi - lo)``, one per periodic
        column.
        """
        if self.periodic is None:
            return z
        key = (x.dtype, x.device)
        constants = self._per_constants.get(key)
        if constants is None:
            rows = torch.tensor(self.periodic, dtype=torch.float64)
            rate = 2.0 * math.pi / (rows[:, 2] - rows[:, 1])
            constants = (rows[:, 1].to(x.device, x.dtype), rate.to(x.device, x.dtype))
            self._per_constants[key] = constants
        lo, rate = constants
        angle = (x[:, self._per_columns] - lo) * rate
        return torch.cat([z[:, self._per_kept], torch.cos(angle), torch.sin(angle)], dim=1)

    def forward(self, x):
        """Forward pass of the model.

        With ``input_bounds`` the inputs are mapped to ``[-1, 1]`` first; with
        ``periodic`` each periodic column is replaced by the cosine and the sine of
        its angle (:meth:`embed`); with ``output_scale`` / ``output_offset`` the
        network's output is returned as ``offset + scale * net(x)``. Without them
        this is ``self.model(x)``.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        if (
            self.native_values
            and isinstance(x, torch.Tensor)
            and not x.requires_grad
            and x.dim() == 2
        ):
            got = self.jets(x)  # the compiled kernel, for points nothing is differentiated at
            if got is not None:
                return got[0]
        if (
            isinstance(x, torch.Tensor)
            and x.dtype != self._out_scale.dtype
            and x.is_floating_point()
        ):
            x = x.to(self._out_scale.dtype)  # the network's precision, whatever the points' is
        if not self.scaled and self.periodic is None:
            out = self.model(x)
        else:
            z = x if self._in_lo is None else 2.0 * (x - self._in_lo) / self._in_span - 1.0
            out = self._out_offset + self._out_scale * self.model(self.embed(x, z))
        if self.conditions is not None:
            out = self.conditions(x, out)  # u = g + d N: the data hold exactly
        return out

    def jets(self, x, derivatives=()):
        """Value and derivatives by the compiled kernel, or ``None`` when it does not apply.

        ``(u, du)`` with ``du[columns]`` the derivative of every output with
        respect to the input columns in the tuple ``columns`` (``(0,)`` for
        the first derivative along column 0, ``(0, 0)`` for the second,
        ``(0, 1)`` for the mixed one, ``(0, 0, 0)`` for the third, any order),
        for the requested ``derivatives`` and the lower ones they are built
        from, each ``(N, output_dim)`` and differentiable with respect to the
        weights (a gradient that is itself differentiated is taken by autograd
        on the same function). The non-dimensionalization of the inputs and outputs is
        applied. The kernel covers a feed-forward stack of ``Linear`` and
        ``tanh``, with or without layer normalization, in float32 on the CPU
        (:mod:`pinnrl.native`); for any other network, on another device, or
        where the kernel cannot be built, this returns ``None`` and the caller
        differentiates by autograd.
        """
        from pinnrl import native

        layers = getattr(self.model, "layers", None)
        if not isinstance(self.model, FeedForwardNetwork) or layers is None:
            return None
        if self.conditions is not None:  # u = g + d N is not the stack the kernel compiles
            return None
        if self.periodic is not None:  # nor is a network behind cosines and sines
            return None
        if x.device.type != "cpu" or x.dtype != torch.float32 or not native.available():
            return None
        if _inside_function_transform():  # torch.func (jvp, vmap, grad): autograd's business
            return None
        stack = native.supported_stack(list(layers))
        if stack is None or stack[0][0].weight.dtype != torch.float32:
            return None
        linears, norms = stack
        z, slope = x, None
        if self.scaled and self._in_lo is not None:
            z = 2.0 * (x - self._in_lo) / self._in_span - 1.0
            slope = 2.0 / self._in_span  # dz/dx per input column
        u, du = native.mlp_jets(linears, z, derivatives, norms)
        if self.scaled:
            u = self._out_offset + self._out_scale * u
            du = {c: self._out_scale * g for c, g in du.items()}
        if slope is not None:
            du = {c: g * math.prod(float(slope[k]) for k in c) for c, g in du.items()}
        return u, du
