"""D11, inverse, route B: marching in windows, the factors ``a`` and ``b`` shared by the windows.

Two modes.

``carry``: each window is trained on the residual and on its own records, with ``a`` and
``b`` trained with the network; their values at the end of a window start the next one.

    window k:  min over (N_k, a, b)  15 |residual(a, b)|^2 + w_d |(V(x_s, t_j) - y_sj) / 100 mV|^2,
               t_j in (t_k, t_{k+1}],   u_k = u_{k-1}(x, t_k) + tau N_k

- One march, the cost of a forward solution by the network. The estimate is ``(a, b)``
  after the last window.
- Its weak point, known before the run: the windows before ``t_k`` were solved with the
  values the factors had then, and nothing goes back to correct them.
- ``WINDOWS=n``: ``n`` windows in place of nine (STEPS is per window). With three, each
  window holds the upstroke at one sensor, so its records say something about the factors.
- ``PASSES=n`` repeats the march, each pass from the estimate of the one before (not run).
- ``GUARD=g``: the factors are trained only in a window whose records leave rest (-65 mV)
  by more than ``g`` mV; in the others they are held (not run).

``forward``: the march at fixed ``(a, b)`` with no records, as a forward model
``(a, b) -> V at the sensors``, compared with the method of lines at the same ``(a, b)``
(what an outer Gauss-Newton loop on the two factors would call; not run).

usage: python inverse_march.py carry clean|seedN STEPS [WINDOWS=n] [PASSES=n] [GUARD=g] [DATA=w] [NET=seed]
       python inverse_march.py forward A B STEPS [NET=seed]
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
from march import Marched, Spline, at_time  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

WINDOWS = 9


def informative(y, lo: float, hi: float, guard: float | None) -> bool:
    """Whether the records of the window ``(lo, hi]`` leave rest by more than ``guard`` mV."""
    if guard is None:
        return True
    keep = (inverse.TIMES > lo + 1e-9) & (inverse.TIMES <= hi + 1e-9)
    return bool(np.abs(y[:, keep] - inverse.HH["rest"]).max() > guard)


def march(values, steps: int, y=None, weight: float = 10.0, say=print, label: str = "", guard: float | None = None, windows: int = WINDOWS):  # fmt: skip
    """One march over the windows. Returns ``(Marched, rows, values at the end)``.

    With records ``y`` the factors are trained in every window and carried on; without,
    they stay at ``values``.
    """
    edges = torch.linspace(*inverse.HH["t"], windows + 1, dtype=torch.float64).tolist()
    initial, rows, models, start = None, [], [], time.perf_counter()
    values = tuple(float(v) for v in values)
    for k in range(windows):
        free = y is not None and informative(y, edges[k], edges[k + 1], guard)
        pde = inverse.cable(t=(edges[k], edges[k + 1]), initial=initial, values=values, trainable=free)  # fmt: skip
        trainer = pde.build_trainer(
            "feedforward",
            model={"hidden_dims": [32, 32, 32], "layer_norm": False},
            normalize=True,
            conditions="built_in",
            optimizer="lm",
            batch_size=2000,
            num_collocation_points=2000,
            num_boundary_points=500,
            num_initial_points=500,
            early_stopping={"enabled": False},
            loss_weights={"data": weight},
            **({} if free else {"mode": "forward"}),
        )
        records = inverse.attach(pde, y, after=edges[k], until=edges[k + 1]) if free else 0
        out = trainer.train_steps(num_steps=steps, resample_every=5)
        trainer.model.native_values = False
        if free:
            got = pde.get_trainable_parameter_values()
            values = (got["a"], got["b"])
        row = dict(
            window=k,
            t=(edges[k], edges[k + 1]),
            seconds=time.perf_counter() - start,
            loss=float(out["loss"][-1]),
            records=records,
            a=values[0],
            b=values[1],
            error_against_truth=inverse.field_errors(trainer.model, (edges[k], edges[k + 1]), 2048),
        )
        say(f"{label} window {k} t {edges[k]:.1f}-{edges[k + 1]:.1f} {row['seconds']:6.0f}s loss {row['loss']:.2e} records {records:3d} "
            f"a {values[0]:.4f} b {values[1]:.4f} error against the truth " + " ".join(f"{v:.1e}" for v in row["error_against_truth"]), flush=True)  # fmt: skip
        rows.append(row)
        models.append(trainer.model)
        initial = Spline(at_time(trainer.model, edges[k + 1]), *pde.domain[0])
    return Marched(edges, models), rows, values


def carry():
    which, steps = sys.argv[2], int(sys.argv[3])
    rest = sys.argv[4:]
    passes = next((int(a[7:]) for a in rest if a.startswith("PASSES=")), 1)
    weight = next((float(a[5:]) for a in rest if a.startswith("DATA=")), 10.0)
    net_seed = next((int(a[4:]) for a in rest if a.startswith("NET=")), 0)
    guard = next((float(a[6:]) for a in rest if a.startswith("GUARD=")), None)
    windows = next((int(a[8:]) for a in rest if a.startswith("WINDOWS=")), WINDOWS)
    name = f"march_carry_{which}_{steps}" + ("" if windows == WINDOWS else f"_windows{windows}") + ("" if guard is None else f"_guard{guard:g}") + ("" if weight == 10.0 else f"_w{weight:g}") + ("" if net_seed == 0 else f"_net{net_seed}")  # fmt: skip
    y = inverse.records(inverse.seed_of(which))
    torch.manual_seed(net_seed)
    values, record = inverse.START, dict(records=which, steps=steps, data_weight=weight, net_seed=net_seed, start=list(inverse.START), passes=[])  # fmt: skip
    for p in range(passes):
        solution, rows, values = march(
            values, steps, y, weight, label=f"{which} pass {p}", guard=guard, windows=windows
        )
        misfit = float(np.sqrt(((inverse.at_sensors(solution) - y) ** 2).mean()))
        errors = inverse.field_errors(solution)
        print(f"{which} pass {p}: a {values[0]:.4f} b {values[1]:.4f} error % {100 * (values[0] - 1):+.2f} {100 * (values[1] - 1):+.2f} "
              f"misfit {misfit:.2f} mV error against the truth " + " ".join(f"{v:.1e}" for v in errors), flush=True)  # fmt: skip
        record["passes"].append(dict(rows=rows, estimate=list(values), misfit_mV=misfit, errors=errors, lm_steps=steps * windows))  # fmt: skip
        (inverse.OUT / f"{name}.json").write_text(json.dumps(record))


def forward():
    a, b, steps = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    net_seed = next((int(v[4:]) for v in sys.argv[5:] if v.startswith("NET=")), 0)
    torch.manual_seed(net_seed)
    solution, rows, _ = march((a, b), steps, label=f"forward {a:g} {b:g}")
    V = inverse.at_sensors(solution)
    lines = inverse.Lines(1201)(a, b)
    gap = float(np.sqrt(((V - lines) ** 2).mean()))
    print(f"forward a {a:g} b {b:g}: march against the method of lines at the sensors, rms {gap:.3f} mV, max {np.abs(V - lines).max():.3f} mV", flush=True)  # fmt: skip
    name = f"march_forward_{a:g}_{b:g}_{steps}" + ("" if net_seed == 0 else f"_net{net_seed}")
    (inverse.OUT / f"{name}.json").write_text(json.dumps(dict(a=a, b=b, steps=steps, rows=rows, V=V.tolist(), lines=lines.tolist(), rms_mV=gap, lm_steps=steps * WINDOWS)))  # fmt: skip


if __name__ == "__main__":
    {"carry": carry, "forward": forward}[sys.argv[1]]()
