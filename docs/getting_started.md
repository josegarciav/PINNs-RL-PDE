# Getting started

This page takes a new user from installation to a first trained PINN, in Python and on the command line.

## Install

```bash
pip install pinnrl            # or: uv add pinnrl
```

- **Python**: 3.10 or newer.
- **PyTorch**: installed as a dependency. It runs on CPU, Apple GPU (`mps`) or CUDA.
- **Compiled engine**: the default training step is compiled C++ and needs a C++ compiler at first use. Without one, everything runs on PyTorch autograd. See [The native engine](engine.md).

| Extra (`pip install 'pinnrl[name]'`) | Adds |
|---|---|
| `pinnrl[well]` | Loaders for [The Well](datasets.md) benchmark datasets |
| `pinnrl[notebooks]` | Jupyter, for the tutorial notebooks in the repository |
| `pinnrl[onnx]` | Writing a trained network as an [ONNX](export.md#onnx) graph, and ONNX Runtime to run it |
| `pinnrl[docs]`, `pinnrl[dev]` | Building these docs; tests and linters |

## A first result in Python

Write the equation as text. Here it is the heat equation with diffusivity $\alpha = 0.1$ and a known exact solution $u^*$:

$$
u_t - \alpha\, u_{xx} = 0, \qquad u(x, 0) = \sin(2\pi x), \qquad u^*(x, t) = e^{-4\alpha\pi^2 t}\sin(2\pi x)
$$

- **`CustomPDE`**: builds the problem from the text.
- **`build_trainer`**: builds a trainer with the packaged defaults. With `optimizer="lm"` (Levenberg–Marquardt) they are a 3 × 32 network and 2,000 points.
- **`train_steps`**: takes that many steps, drawing new points every `resample_every`.

```python
from pinnrl import CustomPDE

pde = CustomPDE("u_t - alpha*u_xx", domain={"x": (0, 1), "t": (0, 1)}, parameters={"alpha": 0.1},
                initial_condition="sin(2*pi*x)", boundary_conditions={"periodic": {}},
                exact_solution="exp(-4*alpha*pi^2*t)*sin(2*pi*x)")
trainer = pde.build_trainer(optimizer="lm")
trainer.train_steps(num_steps=100, resample_every=5)
print(f"relative L2 error: {pde.validate(trainer.model)['l2_error']:.2e}")   # 1e-04 to 3e-04, by the seed
```

`validate` returns four metrics:

- **`l2_error`**: the relative L2 error $\lVert u - u^* \rVert / \lVert u^* \rVert$ of the network $u$ against the exact solution $u^*$.
- **`mse`, `max_error`, `mean_error`**: the mean squared, maximum and mean errors.

The error can also be measured from the equation alone, for a problem without an exact solution:

```python
from pinnrl.analysis import error_fit

fit = error_fit(pde, trainer.model)
print(f"measured: {fit.relative_error:.2e}, trusted: {fit.trusted}")
```

- **`error_fit`**: solves the equation for the network's error, by least squares. See [Training](training.md#measuring-the-error-without-the-exact-solution).
- **`trusted`**: whether the measurement passed its own checks. When it is `False`, do not use the number.

Adam on the packaged Fourier-feature network is the other route: `pde.build_trainer(num_epochs=3000)` and `trainer.train()`. It reports each epoch, validates, stops early and writes checkpoints. On this problem it is slower and less accurate: one run (seed 0) stopped early at epoch 611 with an error of 5 %. [Training](training.md) compares the optimizers.

See [Custom equations](custom_equations.md) for systems, ODEs, callables and the YAML form.

### One way through, and the others

The example above is the way to start. The package has other ways for three of its four steps; each has one use, and none is needed before it:

| Step | Start with | The others, and their use |
|---|---|---|
| The problem | `CustomPDE("u_t - alpha*u_xx", ...)`: your equation as text | `from_catalog("kdv_soliton")`: one of 43 ready problems, 29 with an exact solution ([the catalogue](custom_equations.md#the-catalogue)). The ten [shipped equations](equations.md) of `config.yaml`: what `pinnrl-train --pde` and the dashboard run |
| The trainer | `pde.build_trainer(optimizer="lm")` | `PDETrainer(model, pde, config)` on pieces built by hand ([below](#the-pieces-underneath)) |
| Training | `trainer.train_steps(num_steps=100, resample_every=5)`: the steps and nothing else | `trainer.train()`: epochs with validation, early stopping, checkpoints and a run folder, for long Adam runs and the dashboard. `trainer.train_windows(...)`: the time domain in growing windows ([Time-marching](training.md#time-marching)) |
| The grade | `pde.validate(model)` with an exact solution, `error_fit(pde, model)` without one | [`error_map`](training.md#measuring-the-error-without-the-exact-solution): the same measurement by a coarse classical solve, for equations of first order in time in one space dimension |

## From the command line

```bash
pinnrl-train --pde burgers --optimizer lm --epochs 100
```

- **`--pde`**: a key (`heat`, `heat_2d`, `wave`, `burgers`, `convection`, `kdv`, `allen_cahn`, `cahn_hilliard`, `black_scholes`, `pendulum`) or the display name (`"Burgers Equation"`).
- **`--optimizer lm`**: Levenberg–Marquardt on a 3 × 32 network. It ends with the error against the exact solution: 3e-04 to 7e-04 on this problem (three runs).
- **`--arch`**: the network architecture. Without it: `feedforward` with `lm` or `filter`, otherwise the problem's own (`resnet` for Burgers).
- **`--device`**: `cpu`, `mps` or `cuda`. One that is not available falls back to CPU.
- **Other settings**: they come from the packaged `config.yaml`. Override them with flags (see [Training](training.md)), or pass `--config my.yaml`.
- **Engine**: `--derivatives auto` (the default) uses the compiled engine where it applies. `--derivatives autograd` switches it off.

Each run writes a folder under `./runs/` in the current directory:

| File | Contents |
|---|---|
| `config.yaml` | The exact configuration used |
| `metadata.json` | Run info and status, final and best validation loss, true and identified parameters (inverse mode) |
| `history.json` (and an identical `metrics.json`) | Per-epoch losses, learning rate and, in inverse mode, parameter values |
| `final_model.pt` | Model weights (reload with `pinnrl.training.train.load_run`) |
| `experiment.log`, `live_snapshot.npz` | The training log; the prediction and residual grid the dashboard plots |
| `visualizations/final_training_history.html`, `final_solution_comparison.html`, `collocation_evolution.png` | Plots: the losses, the solution against the exact one (when the problem has one), and where the points were placed. The first two are interactive pages; with the `kaleido` package installed each also gets a `.png` copy |

- **Inverse mode**: training that also identifies parameters of the equation from measurements.

## Dashboard

```bash
pinnrl-dashboard                 # opens http://127.0.0.1:8050/
pinnrl-dashboard --port 8051 --no-browser
```

The [dashboard](dashboard.md) configures and launches runs, shows the solution and residual surfaces as training proceeds, and compares finished runs.

## The pieces underneath

`build_trainer` puts three pieces together: a problem, a network and a trainer. To set each one yourself, here with a shipped PDE class (`HeatEquation`) and its `PDEConfig`, a `PINNModel` and a `PDETrainer`:

```python
import torch

from pinnrl.config import Config, ModelConfig, TrainingConfig
from pinnrl.neural_networks import PINNModel
from pinnrl.pdes import HeatEquation, PDEConfig
from pinnrl.training import PDETrainer

device = torch.device("cpu")
training = TrainingConfig.from_dict({
    "num_epochs": 200,
    "batch_size": 500,
    "num_collocation_points": 500,
    "num_boundary_points": 100,
    "num_initial_points": 100,
    "optimizer_config": {"learning_rate": 5e-3, "weight_decay": 0.0},
    "scheduler_type": "constant",
    "early_stopping": {"enabled": False},
})

# u_t = alpha * u_xx on [0, 1] x [0, 1], periodic in x, u(x, 0) = sin(2 pi x)
pde = HeatEquation(PDEConfig(
    name="Heat Equation",
    domain=[[0.0, 1.0]],
    time_domain=[0.0, 1.0],
    parameters={"alpha": 0.1},
    boundary_conditions={"periodic": {}},
    initial_condition={"type": "sine", "amplitude": 1.0, "frequency": 1.0},
    exact_solution={"type": "sin_exp_decay", "amplitude": 1.0, "frequency": 1.0},
    dimension=1,
    device=device,
    training=training,
))

config = Config()
config.device, config.training = device, training
config.model = ModelConfig.from_architecture(
    "fourier",
    {"hidden_dims": [64, 64, 64], "mapping_size": 32, "scale": 4.0, "activation": "tanh"},
    input_dim=2,
    output_dim=1,
)
model = PINNModel(config, device=device)

PDETrainer(model, pde, config=config, device=device).train(progress=False)
metrics = pde.validate(model)
print(f"relative L2 error: {metrics['l2_error']:.2e}")
```

## Next

- [Concepts](concepts.md) explains the loss, sampling and architecture choices behind these settings.
- [When to use a PINN](when_to_use.md) says which problems suit the method.
- The [tutorial notebooks](https://github.com/josegarciav/PINNs-RL-PDE/tree/main/notebooks) cover a first PINN, an architecture comparison, the RL sampler, The Well, inverse problems, and (06–08) the identification-baseline, conditioning, and stability-and-uncertainty experiments, reviewed from their raw results.
