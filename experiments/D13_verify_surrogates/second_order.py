"""D13: a check ``error_fit`` does not make, tried on its false trusts.

usage: python second_order.py [--float64] STATES [STEP ...]

``--float64`` measures a float64 copy of each state. The control is a linear equation
(heat), where ``left_nonlinear`` must equal ``left``: if it does not in float32, the
difference is rounding of ``c`` in the float32 head, not physics.

``left`` is the share of the rows the correction leaves in the *linearized* problem,

    left = |r(0) + J(0) c| / |r(0)|

so it says how well the linear error equation was solved, not whether linearizing was
allowed at this size of error. The corrected model ``u_theta + sum_k c_k phi_k`` can be put
back into the problem itself, at the same fresh points:

    left_nonlinear = |r(c)| / |r(0)|

- ``r(c)``: the rows of the loss at the corrected model (the head set to ``c``).
- ``r(c) - (r(0) + J(0) c)``: what the linearization dropped, exactly.

For a linear equation the two are the same number. This script prints both for every kept
state of STATES, next to the truth, to see whether ``left_nonlinear`` separates the rows
that are trusted and wrong from those that are trusted and right. It changes nothing in
``pinnrl``: it reads the fit's private ``_corrected`` and ``_coefficients``.

Writes ``results/extra_second_order_<STATES>.json``.
"""

from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path

import torch

torch.set_num_threads(1)

from common import MLP, bounds_of, rms, save  # noqa: E402
from problems import PROBLEMS  # noqa: E402
from run import truth_of  # noqa: E402

from pinnrl.analysis import error_fit  # noqa: E402

module = importlib.import_module("pinnrl.analysis.error_fit")


def both_lefts(pde, fit) -> tuple[float, float]:
    """``left`` again, and ``left_nonlinear``, on the fresh points of the kept fit (draw 2)."""
    corrected, coefficients = fit._corrected, fit._coefficients
    rows = 2 * fit.points.shape[0] if fit.output_features else fit.points.shape[0]
    r0, J0 = module._rows(pde, corrected, rows, draw=2)  # the head is zero: the model itself
    c = coefficients.reshape(-1).double()
    linear = float((r0 + J0 @ c).norm() / r0.norm())
    head = corrected.head.weight
    try:
        with torch.no_grad():
            head.copy_(coefficients.to(head.dtype))
        rc, _ = module._rows(pde, corrected, rows, draw=2)  # the same points: the same seed
    finally:
        with torch.no_grad():
            head.zero_()
    return linear, float(rc.norm() / r0.norm())


def main() -> None:
    arguments = [v for v in sys.argv[1:] if v != "--float64"]
    double = "--float64" in sys.argv
    path = Path(arguments[0])
    steps = {int(v) for v in arguments[1:]}
    kept = torch.load(path, weights_only=False)
    name, meta = kept["problem"], kept["meta"]
    truth = truth_of(name)
    model = MLP(bounds_of(PROBLEMS[name]()), seed=meta["seed"], **kept["network"])
    out = []
    for stop in kept["kept"]:
        if steps and stop["step"] not in steps:
            continue
        model.load_state_dict(stop["state"])
        measured = copy.deepcopy(model).double() if double else model
        fit = error_fit(PROBLEMS[name](), measured)
        exact = truth(fit.points).reshape(fit.solution.shape)
        true = fit.solution.double() - exact
        true_relative = rms(true) / rms(exact)
        linear, nonlinear = both_lefts(PROBLEMS[name](), fit)
        record = dict(
            label=meta["label"], seed=meta["seed"], step=stop["step"], problem=name,
            true=true_relative, measured=fit.relative_error, ratio=fit.relative_error / true_relative,
            field=rms(fit.error.double() - true) / rms(true), left=fit.left, left_again=linear,
            left_nonlinear=nonlinear, moved=fit.moved, trusted=bool(fit.trusted),
            fit="second" if fit.output_features else "first", scale=fit.scale,
            dtype="float64 copy" if double else "as handed over",
        )  # fmt: skip
        out.append(record)
        print(
            f"{meta['label']:28s} s{meta['seed']} {'f64' if double else 'f32'} step {stop['step']:6d} true {true_relative:.2e} ratio {record['ratio']:6.3f} "
            f"field {record['field']:6.3f} left {fit.left:.1e} (again {linear:.1e}) left_nonlinear {nonlinear:.1e} "
            f"{'trusted' if fit.trusted else 'NOT trusted'} {record['fit']}@{fit.scale:g}",
            flush=True,
        )
    save(f"extra_second_order_{path.stem}{'_float64' if double else ''}", dict(rows=out))


if __name__ == "__main__":
    main()
