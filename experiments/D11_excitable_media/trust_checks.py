"""D11, trust check: ``error_fit`` and every candidate check on one cached network.

usage: python trust_checks.py TAG [TAG ...]
       python trust_checks.py match PATTERN [PART OF]     tags containing PATTERN, every OF-th from PART

The fit is ``pinnrl.analysis.error_fit`` step for step (same features, rows, solves), kept
open so the checks can use its system. Writes ``results/trust/rows/TAG.json``; a tag that
has a row is skipped.

Truth, on the fit's sample (never used by a check):

    true    = rms(e_true) / rms(u_exact)          measured = rms(e) / rms(u - e)
    field   = |e - e_true| / |e_true|             ratio    = measured / true

Checks (``e`` the measured error, ``A = J / column norms``, ``b = -r``):

    left, moved         as error_fit
    curve               the solve at truncation 1e-13 .. 1e-3: moved_k, left_k (fresh rows)
    left_nl, nonlin     the full residual of u - e on fresh rows, over |r'|; its gap to r' + J'c
    quad                the gap on the fit's rows, sent through the solve: |Phi A+ q| / |e|
    round2              a fit of u - e with other features on other rows: |e2| / |e|
    plant_*             u + delta refitted (x0) or solved with the same system (cheap):
                        |(e_p - e) - delta| / |delta|, rms(delta) = rms(e);
                        delta = translation along x0, x1, t; amplitude; a smooth random field
    gains               |Phi A+| in the 2-norm and on average against |e| / |r|; noise share
    agree_*             other features and rows; the other scales; the two halves of the features
    reweight            the rows of the conditions times 3 and times 1/3
"""

from __future__ import annotations

import importlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import trust_build as build  # noqa: E402

from pinnrl.training.least_squares import Linearization  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

fit_module = importlib.import_module("pinnrl.analysis.error_fit")
_Corrected, _solve, _EPOCH = fit_module._Corrected, fit_module._solve, fit_module._EPOCH

ROWS = HERE / "results" / "trust" / "rows"
LEVELS = [10.0**k for k in range(-13, -2)]


def norm(v: torch.Tensor) -> float:
    return float(v.double().norm())


def rows(pde, module, n_rows: int, draw: int, width: int | None = None):
    """``r``, ``J`` and the size of each row's loss term, on points of draw ``draw``."""
    pde._points_epoch = _EPOCH + draw
    getattr(pde, "_fixed_points", {}).clear()
    torch.manual_seed(_EPOCH + draw)
    x, t = pde.generate_collocation_points(n_rows)
    state = Linearization(pde, module).linearize(x, t)
    J = state.jacobian.detach()
    if width is not None:
        J = J[:, :width]
    return state.residual.detach().to("cpu", torch.float64), J.to("cpu", torch.float64), state.term_sizes  # fmt: skip


class _Plain(torch.nn.Module):
    """A fixed function plus one constant per field: its rows cost one pass of the loss."""

    def __init__(self, fn, outputs: int, dtype):
        super().__init__()
        object.__setattr__(self, "_fn", fn)
        self.a = torch.nn.Parameter(torch.zeros(outputs, dtype=dtype))
        self.built_in = getattr(fn, "built_in", None)

    def forward(self, z):
        return self._fn(z) + self.a


def residual_only(pde, fn, outputs: int, dtype, n_rows: int, draw: int) -> torch.Tensor:
    return rows(pde, _Plain(fn, outputs, dtype), n_rows, draw)[0]


class Frozen:
    """``u_theta + sum_k c_k phi_k`` as a fixed function: the network with its error taken off."""

    def __init__(self, corrected, coefficients: torch.Tensor):
        self.corrected, self.coefficients = corrected, coefficients
        self.conditions = getattr(corrected._base, "conditions", None)
        self.built_in = getattr(corrected._base, "built_in", None)

    def __call__(self, z):
        return self.corrected._base(z) + self.corrected.correction(z, self.coefficients.to(z.dtype))  # fmt: skip


class Planted:
    """``u_theta + delta``: a known error added. ``delta = d raw`` where data are built in."""

    def __init__(self, base, raw, amplitude: float = 1.0):
        self.base, self.raw, self.amplitude = base, raw, amplitude
        self.conditions = getattr(base, "conditions", None)
        self.built_in = getattr(base, "built_in", None)

    def delta(self, z):
        raw = self.amplitude * self.raw(z)
        if self.conditions is None:
            return raw
        return self.conditions(z, raw) - self.conditions(z, torch.zeros_like(raw))

    def __call__(self, z):
        return self.base(z) + self.delta(z)


def error_of(corrected, sample, c: torch.Tensor) -> torch.Tensor:
    C = c.reshape(corrected.head.weight.shape).to(sample.dtype)
    with torch.no_grad():
        return -corrected.correction(sample, C).double()


def timed(clock: dict, name: str, start: float) -> None:
    clock[name] = round(time.perf_counter() - start, 2)


def measure(tag: str, features: int = 800, scales=(1.0, 2.0, 4.0), n_points: int = 3000, tolerance: float = 0.1, seed: int = 0) -> dict:  # fmt: skip
    pde, model, truth, record = build.load(tag)
    dtype = next(model.parameters()).dtype
    bounds = [*pde.domain, tuple(float(v) for v in pde.time_domain)]
    low = torch.tensor([float(lo) for lo, _ in bounds], dtype=dtype)
    high = torch.tensor([float(hi) for _, hi in bounds], dtype=dtype)
    span = torch.where(high > low, high - low, torch.ones_like(low))
    model.eval()
    torch.manual_seed(_EPOCH)
    x, t = pde.generate_collocation_points(n_points)
    sample = torch.cat([x, t], dim=1).to(dtype)
    with torch.no_grad():
        solution = model(sample)
    lowest, highest = solution.min(0).values, solution.max(0).values
    own = (lowest, torch.where(highest > lowest, highest - lowest, torch.ones_like(lowest)))
    outputs = solution.shape[1]
    exact = truth(x.double(), t.double()).reshape(solution.shape).double()
    e_true = solution.double() - exact
    true = float(e_true.pow(2).mean().sqrt() / exact.pow(2).mean().sqrt())
    clock: dict[str, float] = {}

    def against_truth(e):
        return norm(e - e_true) / norm(e_true)

    def relative(e):
        return float(e.pow(2).mean().sqrt()) / (float((solution.double() - e).pow(2).mean().sqrt()) + 1e-300)  # fmt: skip

    # ------------------------------------------------------------- the fit, as error_fit makes it
    start = time.perf_counter()
    best, tried = None, []
    for second in (False, True):
        if second and best["left"] < tolerance:
            break
        n_rows, count = (2 * n_points, 3 * features // 2) if second else (n_points, features)
        for index, scale in enumerate(scales):
            corrected = _Corrected(model, low, span, outputs, count, scale, seed + index, own if second else None)  # fmt: skip
            width = corrected.head.weight.numel()
            r, J, sizes = rows(pde, corrected, n_rows, 1, width)
            c = _solve(r, J, rcond=1e-10)
            r2, J2, _ = rows(pde, corrected, n_rows, 2, width)
            left = float((r2 + J2 @ c).norm() / r2.norm().clamp_min(1e-300))
            e_s = error_of(corrected, sample, c)
            tried.append(dict(second=second, scale=scale, left=left, field=against_truth(e_s), ratio=relative(e_s) / true, e=e_s))  # fmt: skip
            if best is None or left < best["left"]:
                best = dict(left=left, scale=scale, index=index, second=second, corrected=corrected, c=c, r=r, J=J, r2=r2, J2=J2, sizes=sizes, n_rows=n_rows, count=count)  # fmt: skip
            del r, J, r2, J2
        timed(clock, "second" if second else "first", start)
    K, c, r, J, r2, J2 = (best[k] for k in ("corrected", "c", "r", "J", "r2", "J2"))
    left, second, scale, index, n_rows, count = (best[k] for k in ("left", "second", "scale", "index", "n_rows", "count"))  # fmt: skip
    e = error_of(K, sample, c)
    size = norm(e)
    moved = norm(e - error_of(K, sample, _solve(r, J, rcond=1e-9))) / max(size, 1e-300)
    timed(clock, "fit", start)
    row: dict = dict(
        tag=tag, kind=record["kind"], key=record["key"], seed=record["seed"], steps=record["steps"],
        window=record.get("window"), true=true, measured=relative(e), ratio=relative(e) / true,
        field=against_truth(e), left=left, moved=moved, trusted=bool(left < tolerance and moved < tolerance),
        scale=scale, second=second, rows=int(J.shape[0]), columns=int(J.shape[1]),
        tried=[{k: v for k, v in one.items() if k != "e"} for one in tried],
    )  # fmt: skip
    own_of = (lambda base: None) if not second else (lambda base: _own(base, sample))
    P = J.shape[1]

    # ------------------------------------------------------------- agreement with the other scales
    same = [one for one in tried if one["second"] == second and one["scale"] != scale]
    same.sort(key=lambda one: one["left"])
    row["agree_scales"] = [dict(scale=one["scale"], left=one["left"], gap=norm(one["e"] - e) / size) for one in same]  # fmt: skip
    other = [one for one in tried if one["second"] != second]
    if other:
        nearest = min(other, key=lambda one: one["left"])
        row["agree_kind"] = dict(left=nearest["left"], gap=norm(nearest["e"] - e) / size)

    # ------------------------------------------------------------- planted errors
    start = time.perf_counter()
    axes = {"x0": 0}
    if pde.dimension >= 2:
        axes["x1"] = 1
    if float(high[-1]) > float(low[-1]):
        axes["t"] = len(bounds) - 1
    step = 1e-4 if dtype == torch.float64 else 1e-2

    def shift(axis):
        h = torch.zeros(len(bounds), dtype=dtype)
        h[axis] = step * float(span[axis])
        return lambda z: model(z + h) - model(z)

    generator = torch.Generator().manual_seed(12345)
    w = 2.0 * (2.0 * torch.rand(40, len(bounds), generator=generator) - 1.0).to(dtype)
    b0 = 2.0 * (2.0 * torch.rand(40, generator=generator) - 1.0).to(dtype)
    mix = torch.randn(40, outputs, generator=generator).to(dtype) * own[1]

    def smooth(z):
        return torch.tanh((2.0 * (z - low) / span - 1.0) @ w.T + b0) @ mix

    raws = {name: shift(axis) for name, axis in axes.items()}
    raws["amp"] = lambda z: model(z)
    raws["rand"] = smooth
    plants, deltas = {}, {}
    for name, raw in raws.items():
        planted = Planted(model, raw)
        with torch.no_grad():
            unit = planted.delta(sample).double()
        if norm(unit) == 0.0 or size == 0.0:
            continue
        planted.amplitude = size / norm(unit)
        plants[name], deltas[name] = planted, unit * planted.amplitude
    right = {}  # right-hand sides of the same system: name -> change of the rows
    try:  # the translation along x0, refitted
        planted = plants["x0"]
        K_p = _Corrected(planted, low, span, outputs, count, scale, seed + index, own_of(planted))
        r_p, J_p, _ = rows(pde, K_p, n_rows, 1, P)
        e_p = error_of(K_p, sample, _solve(r_p, J_p, rcond=1e-10))
        row["plant_x0"] = norm(e_p - e - deltas["x0"]) / size
        row["plant_x0_size"] = norm(e_p - e) / size
        right["x0"] = r_p - r
        del J_p
    except Exception as problem:  # noqa: BLE001
        row["plant_x0_failed"] = repr(problem)[:200]
    timed(clock, "plant_refit", start)
    start = time.perf_counter()
    for name, planted in plants.items():
        if name in right:
            continue
        try:
            right[name] = residual_only(pde, planted, outputs, dtype, n_rows, 1) - r
        except Exception as problem:  # noqa: BLE001
            row[f"plant_{name}_failed"] = repr(problem)[:200]
    frozen = Frozen(K, c.reshape(K.head.weight.shape))
    try:
        r_nl1 = residual_only(pde, frozen, outputs, dtype, n_rows, 1)
        right["quad"] = r_nl1 - (r + J @ c)
        r_nl2 = residual_only(pde, frozen, outputs, dtype, n_rows, 2)
        row["left_nl"] = norm(r_nl2) / norm(r2)
        row["nonlin"] = norm(r_nl2 - (r2 + J2 @ c)) / norm(r2)
        row["left_nl_fit_rows"] = norm(r_nl1) / norm(r)
    except Exception as problem:  # noqa: BLE001
        row["nonlinear_failed"] = repr(problem)[:200]
    timed(clock, "residuals", start)

    # ------------------------------------------------------------- the system: QR, then the SVD of R
    start = time.perf_counter()
    norms = J.norm(dim=0).clamp_min(1e-300)
    names = list(right)
    B = torch.stack([-r] + [right[name] for name in names], dim=1)
    R = torch.linalg.qr(torch.cat([J / norms, B], dim=1), mode="r").R
    QtB, tail = R[:P, P:], R[P:, P:]
    U, S, Vh = torch.linalg.svd(R[:P, :P], full_matrices=False)
    beta = U.T @ QtB  # (P, 1 + plants)
    R_A = R[:P, :P].clone()
    del R, U
    with torch.no_grad():
        basis = K.basis(sample).double()
        ones = torch.ones(len(sample), outputs, dtype=dtype)
        conditions = getattr(model, "conditions", None)
        d = (conditions(sample, ones) - conditions(sample, torch.zeros_like(ones))).double() if conditions is not None else ones.double()  # fmt: skip
    F = basis.shape[1]

    def to_error(X):  # coefficients (P, k) -> minus the correction on the sample, (outputs N, k)
        X = X.reshape(outputs, F, -1)
        return -torch.cat([d[:, o : o + 1] * (basis @ X[o]) for o in range(outputs)], dim=0)

    def flat(field):  # (N, outputs) -> the order of to_error
        return field.T.reshape(-1)

    def solve_at(level, columns=slice(0, 1)):
        keep = S > level * S[0]
        return (Vh.T[:, keep] @ (beta[keep][:, columns] / S[keep, None])) / norms[:, None], int(keep.sum())  # fmt: skip

    e_flat, true_flat = flat(e), flat(e_true)
    curve = []
    for level in LEVELS:
        c_k, rank = solve_at(level)
        e_k = to_error(c_k)[:, 0]
        curve.append(dict(
            level=level, rank=rank, moved=norm(e_k - e_flat) / size, size=norm(e_k) / size,
            left=norm(r2 + J2 @ c_k[:, 0]) / norm(r2), left_fit=norm(r + J @ c_k[:, 0]) / norm(r),
            field=norm(e_k - true_flat) / norm(true_flat), ratio=norm(e_k) / norm(true_flat),
        ))  # fmt: skip
    row["curve"] = curve
    row["svd_check"] = curve[LEVELS.index(1e-10)]["moved"]  # the QR route against gelsd: about 0
    row["singular"] = [float(S[min(int(q * (P - 1)), P - 1)] / S[0]) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)]  # fmt: skip
    # the planted errors and the quadratic gap through the same solve
    X, rank = solve_at(1e-10, slice(1, None))
    moves = -to_error(X)  # the change of e for each right-hand side
    for j, name in enumerate(names):
        if name == "quad":
            row["quad"] = norm(moves[:, j]) / size
        else:
            row[f"plant_{name}_cheap"] = norm(moves[:, j] - flat(deltas[name])) / size
    # gains: error per unit of the rows, along the kept directions
    keep = S > 1e-10 * S[0]
    G = to_error(Vh.T[:, keep] / norms[:, None]) / S[keep]
    v = torch.ones(G.shape[1], dtype=torch.float64) / math.sqrt(G.shape[1])
    for _ in range(40):
        u = G @ v
        v = G.T @ u
        top = float(v.norm())
        v = v / max(top, 1e-300)
    gain_2 = math.sqrt(top)
    gain_rms = float(G.norm()) / math.sqrt(G.shape[1])
    gain_actual = size / norm(r)
    m_rows = J.shape[0]
    nu = float(tail[0, 0].abs()) / math.sqrt(max(m_rows - rank, 1))  # what the fit leaves, per row
    weak = beta[keep, 0].abs() < 3.0 * nu
    noise_part = G[:, weak] @ beta[keep, 0][weak]
    row.update(
        rank=rank, gain_actual=gain_actual, gain_rms=gain_rms, gain_2=gain_2,
        amp_rms=left * gain_rms / gain_actual, amp_2=left * gain_2 / gain_actual,
        noise_error=nu * float(G.norm()) / size, noise_share=norm(noise_part) / size,
        left_fit=float(tail[0, 0].abs()) / norm(r),
    )  # fmt: skip
    del G
    # the weakest direction in the space of errors, the truncation of the solve left aside:
    # min |A d| / |Phi d| over the d the features hold (Phi's singular values above 1e-8, 1e-6)
    try:
        _, S_f, Vh_f = torch.linalg.svd(to_error(torch.diag(1.0 / norms)), full_matrices=False)
        for cutoff, label in ((1e-8, "null_fn"), (1e-6, "null_fn6")):
            held = S_f > cutoff * S_f[0]
            values = torch.linalg.svdvals(R_A @ (Vh_f[held].T / S_f[held]))
            row[label] = float(1.0 / values[-1].clamp_min(1e-300)) / gain_actual
            row[label + "_rank"] = int(held.sum())
        del Vh_f
    except Exception as problem:  # noqa: BLE001
        row["null_fn_failed"] = repr(problem)[:200]
    # how well the features could hold the true error at all (uses the truth: not a check)
    try:
        missed = 0.0
        for o in range(outputs):
            target = e_true[:, o : o + 1]
            held = torch.linalg.lstsq(d[:, o : o + 1] * basis, target, rcond=1e-10, driver="gelsd").solution  # fmt: skip
            missed += float((d[:, o : o + 1] * basis @ held - target).pow(2).sum())
        row["unheld"] = math.sqrt(missed) / norm(e_true)
    except Exception as problem:  # noqa: BLE001
        row["unheld_failed"] = repr(problem)[:200]
    timed(clock, "system", start)

    # ------------------------------------------------------------- halves of the features, row weights
    start = time.perf_counter()
    order = torch.randperm(F, generator=torch.Generator().manual_seed(7))
    halves = []
    for part in (order[: F // 2], order[F // 2 :]):
        columns = torch.cat([o * F + part for o in range(outputs)])
        c_h = torch.zeros(P, dtype=torch.float64)
        c_h[columns] = _solve(r, J[:, columns], rcond=1e-10)
        halves.append((error_of(K, sample, c_h), norm(r2 + J2 @ c_h) / norm(r2)))
    row["half_moved"] = max(norm(h - e) for h, _ in halves) / size
    row["half_gap"] = norm(halves[0][0] - halves[1][0]) / size
    row["half_left"] = max(left for _, left in halves)
    sizes = best["sizes"]
    blocks = (sizes != sizes[0]).to(torch.float64)  # 0 on the first term (the equation), 1 after
    row["blocks"] = int(len(torch.unique_consecutive(sizes)))
    if bool(blocks.any()):
        gaps = []
        for factor in (3.0, 1.0 / 3.0):
            weight = 1.0 + (factor - 1.0) * blocks
            gaps.append(norm(error_of(K, sample, _solve(weight * r, weight[:, None] * J, rcond=1e-10)) - e) / size)  # fmt: skip
        row["reweight"] = max(gaps)
        row["share_conditions"] = float((blocks * r2).norm() / r2.norm())
        row["left_conditions"] = float((blocks * (r2 + J2 @ c)).norm() / (blocks * r2).norm().clamp_min(1e-300))  # fmt: skip
        row["left_equation"] = float(((1 - blocks) * (r2 + J2 @ c)).norm() / ((1 - blocks) * r2).norm().clamp_min(1e-300))  # fmt: skip
    timed(clock, "halves", start)
    del J, J2

    # ------------------------------------------------------------- other features on other rows
    start = time.perf_counter()
    try:
        K_a = _Corrected(model, low, span, outputs, count, scale, seed + 100 + index, own if second else None)  # fmt: skip
        r_a, J_a, _ = rows(pde, K_a, n_rows, 3, P)
        e_a = error_of(K_a, sample, _solve(r_a, J_a, rcond=1e-10))
        row["agree_alt"] = norm(e_a - e) / size
        del J_a
    except Exception as problem:  # noqa: BLE001
        row["agree_alt_failed"] = repr(problem)[:200]
    timed(clock, "alt", start)

    # ------------------------------------------------------------- second round: the error of u - e
    start = time.perf_counter()
    try:
        K_2 = _Corrected(frozen, low, span, outputs, count, scale, seed + 50 + index, own_of(frozen))  # fmt: skip
        r_b, J_b, _ = rows(pde, K_2, n_rows, 3, P)
        e_2 = error_of(K_2, sample, _solve(r_b, J_b, rcond=1e-10))
        row["round2"] = norm(e_2) / size
        row["round2_field"] = against_truth(e + e_2)  # with the truth: does the second round help
        row["round2_rows"] = norm(r_b) / norm(r)
        del J_b
    except Exception as problem:  # noqa: BLE001
        row["round2_failed"] = repr(problem)[:200]
    timed(clock, "round2", start)
    row["seconds"] = clock
    return row


def _own(base, sample):
    with torch.no_grad():
        values = base(sample)
    lowest, highest = values.min(0).values, values.max(0).values
    return lowest, torch.where(highest > lowest, highest - lowest, torch.ones_like(lowest))


def main():
    ROWS.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "match":
        tags = [tag for tag in build.tags() if sys.argv[2] in tag]
        if len(sys.argv) > 4:
            tags = tags[int(sys.argv[3]) :: int(sys.argv[4])]
    else:
        tags = sys.argv[1:]
    for tag in tags:
        out = ROWS / f"{tag}.json"
        if out.exists():
            continue
        start = time.perf_counter()
        try:
            row = measure(tag)
        except Exception as problem:  # noqa: BLE001
            print(f"{tag} FAILED {problem!r}", flush=True)
            continue
        out.write_text(json.dumps(row))
        print(
            f"{tag} true {row['true']:.2e} ratio {row['ratio']:.2f} field {row['field']:.2f} left {row['left']:.3f} moved {row['moved']:.3f} "
            f"round2 {row.get('round2', float('nan')):.3f} plant {row.get('plant_x0', float('nan')):.3f} second {row['second']} {time.perf_counter() - start:.0f}s",
            flush=True,
        )  # fmt: skip


if __name__ == "__main__":
    main()
