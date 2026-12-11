"""D11, inverse, route A: one network over the whole domain, the records in the loss.

    min over (weights, a, b):  w_r |residual(a, b)|^2 + w_d |(V(x_s, t_j) - y_sj) / 100 mV|^2

- One network of 3 x 32 on 6 cm x 4.5 ms, ``a`` and ``b`` trained with it from (0.7, 1.3).
- ``w_r = 15``, ``w_d = 10``: the package's defaults. ``DATA=w`` on the command line changes ``w_d``.

usage: python inverse_single.py DESIGN clean|seedN STEPS [EVERY] [DATA=w] [NET=seed] [FROM=t]

``FROM=1.0`` is the case of an unknown start: the domain and the records begin at ``t`` and
the problem has no initial condition at all (DESIGN ``lm``; nothing to build in).

DESIGN is ``lm@built_in`` (the start built into the network), ``lm`` (the start in the loss)
or ``adam``. Prints, every EVERY steps, ``a``, ``b``, the misfit at the sensors (rms, mV)
and the error of each field against the reference at the truth. Writes
``results/inverse/single_DESIGN_RECORDS[_wW].json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import inverse  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)


def main():
    design, which, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rest = sys.argv[4:]
    every = next((int(a) for a in rest if a.isdigit()), max(steps // 20, 1))
    weight = next((float(a[5:]) for a in rest if a.startswith("DATA=")), 10.0)
    net_seed = next((int(a[4:]) for a in rest if a.startswith("NET=")), 0)
    first = next((float(a[5:]) for a in rest if a.startswith("FROM=")), None)
    optimizer, _, conditions = design.partition("@")
    torch.manual_seed(net_seed)
    y = inverse.records(inverse.seed_of(which))
    if first is None:
        pde, span, keep = inverse.cable(), None, slice(None)
    else:
        span, keep = (first, inverse.HH["t"][1]), inverse.TIMES >= first - 1e-9
        pde = inverse.cable(t=span, start_known=False)
    options: dict = dict(
        model={"hidden_dims": [32, 32, 32], "layer_norm": False},
        normalize=True,
        conditions=conditions or "loss",
        early_stopping={"enabled": False},
        batch_size=2000,
        num_collocation_points=2000,
        num_boundary_points=500,
        num_initial_points=500,
        loss_weights={"data": weight},
    )
    if optimizer == "lm":
        options.update(optimizer="lm")
    else:
        options.update(precision="float64", weight_decay=0.0, gradient_clipping=0.0)
    trainer = pde.build_trainer("feedforward", **options)
    rows = inverse.attach(pde, y, after=None if first is None else first - 1e-6)
    if trainer._dtype is torch.float64:  # the unknowns with the network
        for p in pde.trainable_parameters_iter():
            p.data = p.data.double()
    print(f"route A {design} {which}: {rows} records, data weight {weight}, mode {pde._training_option('mode')}", flush=True)  # fmt: skip
    curve, done, start = [], 0, time.perf_counter()
    while done < steps:
        chunk = min(every, steps - done)
        out = trainer.train_steps(num_steps=chunk, **({"resample_every": 5} if optimizer == "lm" else {}))  # fmt: skip
        done += chunk
        trainer.model.native_values = False
        values = pde.get_trainable_parameter_values()
        misfit = float(np.sqrt(((inverse.at_sensors(trainer.model) - y)[:, keep] ** 2).mean()))
        errors = inverse.field_errors(trainer.model, span)
        curve.append(dict(step=done, seconds=time.perf_counter() - start, loss=float(out["loss"][-1]), a=values["a"], b=values["b"], misfit_mV=misfit, errors=errors))  # fmt: skip
        print(f"step {done:6d} {curve[-1]['seconds']:7.0f}s loss {curve[-1]['loss']:.2e} a {values['a']:.4f} b {values['b']:.4f} "
              f"misfit {misfit:6.2f} mV error " + " ".join(f"{v:.2e}" for v in errors), flush=True)  # fmt: skip
    name = f"single_{design.replace('@', '_')}_{which}" + ("" if weight == 10.0 else f"_w{weight:g}") + ("" if net_seed == 0 else f"_net{net_seed}") + ("" if first is None else f"_from{first:g}")  # fmt: skip
    record = dict(first=first, design=design, records=which, steps=steps, data_weight=weight, net_seed=net_seed, start=list(inverse.START), curve=curve)  # fmt: skip
    (inverse.OUT / f"{name}.json").write_text(json.dumps(record))


if __name__ == "__main__":
    main()
