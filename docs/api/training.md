# Training

::: training.trainer.PDETrainer

::: training.trainer.save_training_metrics

::: training.restarts.train_with_restarts

::: training.restarts.RestartResult

::: training.march.march

::: training.march.Marched

::: training.march.Spline

::: training.adaptive_weights.AdaptiveLossWeights

## The loss as a sum of squares

The rows of a problem's loss and their Jacobian, for any equation, and the optimizers built on them (`optimizer: "lm"` and `"filter"`; see [Training](../training.md)).

::: training.least_squares.Linearization

::: training.least_squares.Linearized

::: training.least_squares.LevenbergMarquardt

::: training.least_squares.KalmanFilter

::: training.least_squares.default_dtype

::: training.train.build_model

::: training.train.load_run

## Runs from a configuration

What `pinnrl-train` does after parsing its flags: the configuration dictionary, the problem, the run's name and the run itself. The command-line entry points are on the [CLI page](cli.md).

::: training.train.build_config_dict

::: training.train.create_pde

::: training.train.run_training

::: training.train.run_name

::: training.train.parse_run_name
