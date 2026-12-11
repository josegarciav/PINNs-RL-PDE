"""D11, inverse: the conductances gNa and gK of the Hodgkin-Huxley cable from V at three places.

    C V_t = D C V_xx - a gNa m^3 h (V - ENa) - b gK n^4 (V - EK) - gL (V - EL),   gates as before

- ``a``, ``b``: the unknowns, the two maximal conductances in units of their true values
  (120 and 36 mS/cm^2), so the truth is ``a = b = 1``. Every estimator starts at
  ``START = (0.7, 1.3)``, 30 % off.
- Records: ``V`` at x = 1.5, 3.0 and 4.5 cm every 0.05 ms over 4.5 ms (3 x 91 numbers), from
  the method of lines on 2,401 points, with Gaussian noise of 1 mV (seeds 0, 1, 2) or none.
- This file: the records, the classical estimator (method of lines on 601 points inside
  ``scipy.optimize.least_squares``) and the identifiability of the pair. The network routes
  are in ``inverse_single.py`` (one network) and ``inverse_march.py`` (windows).

usage: python inverse.py classical | identifiability | landscape

Writes ``results/inverse/classical.json``, ``identifiability.json``, ``landscape.json``.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import problems  # noqa: E402
from problems import HH, _lines, _rates, hh_rest  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

OUT = Path(__file__).parent / "results" / "inverse"
TRUE = (HH["gNa"], HH["gK"])
SENSORS = (1.5, 3.0, 4.5)  # cm
TIMES = np.arange(91) * 0.05  # ms
START = (0.7, 1.3)  # of the true values
SIGMA = 1.0  # mV
SEEDS = (0, 1, 2)


# ------------------------------------------------------------------- the forward solver
class Lines:
    """The cable by the method of lines with the two conductances as arguments.

    ``Lines(nx)(a, b)`` returns ``V`` at the sensors, ``(3, len(times))``; ``solves`` counts
    the calls. ``fields(a, b)`` returns every field on the grid, ``(4, nx, nt)``.
    """

    def __init__(self, nx: int = 601, times=TIMES, rtol: float = 1e-8, atol: float = 1e-10, initial=None):  # fmt: skip
        self.nx, self.times, self.rtol, self.atol = nx, np.asarray(times), rtol, atol
        self.x = np.linspace(*HH["x"], nx)
        self.at = [int(round(s / HH["x"][1] * (nx - 1))) for s in SENSORS]
        assert np.allclose(self.x[self.at], SENSORS), "the sensors must be nodes of the grid"
        if initial is None:
            rest = hh_rest()
            V0 = HH["rest"] + HH["kick"] * np.exp(-((self.x / HH["width"]) ** 2))
            initial = np.stack([V0] + [np.full(nx, rest[g]) for g in "mhn"])
        self.initial = initial
        self.solves = 0

    def fields(self, a: float, b: float, initial=None) -> np.ndarray:
        p, gNa, gK = HH, a * TRUE[0], b * TRUE[1]
        self.solves += 1

        def reaction(y):
            V, m, h, n = y
            r = _rates(V)
            ionic = gNa * m**3 * h * (V - p["ENa"]) + gK * n**4 * (V - p["EK"]) + p["gL"] * (V - p["EL"])  # fmt: skip
            return np.stack([-ionic / p["C"], r["am"] * (1 - m) - r["bm"] * m, r["ah"] * (1 - h) - r["bh"] * h, r["an"] * (1 - n) - r["bn"] * n])  # fmt: skip

        start = self.initial if initial is None else initial
        return _lines(reaction, (p["D"], 0.0, 0.0, 0.0), self.x, self.times, start, self.rtol, self.atol)  # fmt: skip

    def __call__(self, a: float, b: float) -> np.ndarray:
        return self.fields(a, b)[0][self.at]


# ----------------------------------------------------------------------------- records
def clean_records() -> np.ndarray:
    """``V`` at the sensors without noise, ``(3, 91)``, from 2,401 points (kept on disk)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "records_clean.npy"
    if not path.exists():
        np.save(path, Lines(2401, rtol=1e-9, atol=1e-11)(1.0, 1.0))
    return np.load(path)


def records(seed: int | None, sigma: float = SIGMA) -> np.ndarray:
    """The records, ``(3, 91)`` in mV: ``seed=None`` is the control without noise."""
    clean = clean_records()
    if seed is None:
        return clean
    return clean + sigma * np.random.default_rng(1000 + seed).standard_normal(clean.shape)


def tag(seed: int | None) -> str:
    return "clean" if seed is None else f"seed{seed}"


def seed_of(text: str) -> int | None:
    return None if text == "clean" else int(text.removeprefix("seed"))


# ------------------------------------------------------- the problem for the networks
def cable(t=None, initial=None, values=START, trainable: bool = True, start_known: bool = True):
    """The cable as a ``CustomPDE`` with the factors ``a`` (on gNa) and ``b`` (on gK).

    - ``trainable``: ``a`` and ``b`` are trained with the network from ``values``; else
      they are fixed at ``values``.
    - ``t``, ``initial``: a window of time and the fields at its start (``march.py``).
    - ``start_known=False``: no initial condition at all (the state at the first instant
      is not known; ``inverse_unknown_start.py``).
    - The reference it carries is the solution at the truth, ``a = b = 1``.
    """
    from pinnrl import CustomPDE

    p, rest = HH, hh_rest()
    am, bm = "0.1*(V + 40)/(1 - exp(-(V + 40)/10))", "4*exp(-(V + 65)/18)"
    ah, bh = "0.07*exp(-(V + 65)/20)", "1/(1 + exp(-(V + 35)/10))"
    an, bn = "0.01*(V + 55)/(1 - exp(-(V + 55)/10))", "0.125*exp(-(V + 65)/80)"
    names = ("C", "gNa", "gK", "gL", "ENa", "EK", "EL", "D", "rest", "kick", "width")
    factors = {"a": 1.0, "b": 1.0} if trainable else {"a": float(values[0]), "b": float(values[1])}
    return CustomPDE(
        [
            "V_t - D*V_xx + (a*gNa*m^3*h*(V - ENa) + b*gK*n^4*(V - EK) + gL*(V - EL))/C",
            f"m_t - ({am})*(1 - m) + ({bm})*m",
            f"h_t - ({ah})*(1 - h) + ({bh})*h",
            f"n_t - ({an})*(1 - n) + ({bn})*n",
        ],
        fields=["V", "m", "h", "n"],
        domain={"x": p["x"], "t": t or p["t"]},
        parameters={**{k: p[k] for k in names}, **factors},
        initial_condition=None
        if not start_known
        else initial
        or {
            "V": "rest + kick*exp(-(x/width)^2)",
            "m": f"{rest['m']!r} + 0*x",
            "h": f"{rest['h']!r} + 0*x",
            "n": f"{rest['n']!r} + 0*x",
        },
        boundary_conditions={"V": {"neumann": {"value": 0.0}}},
        exact_solution=problems.hodgkin_huxley_reference(),
        scales={"V": (-65.0, 100.0)},
        trainable_parameters=["a", "b"] if trainable else [],
        parameter_initial_guesses={"a": float(values[0]), "b": float(values[1])}
        if trainable
        else None,  # fmt: skip
        name="Hodgkin-Huxley cable, conductances unknown",
    )


def attach(pde, y: np.ndarray, after: float | None = None, until: float | None = None) -> int:
    """Put the records ``y`` ``(3, 91)`` in the data term of ``pde``; returns how many.

    Only those with ``after < t <= until`` when given (a window: its first instant is held
    by the built-in start, so a record there says nothing).
    """
    x = np.repeat(np.asarray(SENSORS)[:, None], len(TIMES), axis=1)
    t = np.repeat(TIMES[None, :], len(SENSORS), axis=0)
    keep = np.ones_like(t, dtype=bool)
    if after is not None:
        keep &= t > after + 1e-9
    if until is not None:
        keep &= t <= until + 1e-9
    column = lambda v: torch.as_tensor(v[keep], dtype=torch.float64)[:, None]  # noqa: E731
    pde.observation_data = {"x": column(x), "t": column(t), "u": column(y)} if keep.any() else None
    return int(keep.sum())


def at_sensors(model, times=TIMES) -> np.ndarray:
    """``V`` of a network (or of ``march.Marched``) at the sensors, ``(3, len(times))``, mV."""
    x = np.repeat(np.asarray(SENSORS)[:, None], len(times), axis=1).ravel()
    t = np.repeat(np.asarray(times)[None, :], len(SENSORS), axis=0).ravel()
    z = torch.as_tensor(np.stack([x, t], axis=1), dtype=torch.float64)
    with torch.no_grad():
        return model(z)[:, 0].double().numpy().reshape(len(SENSORS), len(times))


def field_errors(model, t_range=None, n: int = 4096) -> list[float]:
    """Per field, the error against the reference at the truth over its departure from rest."""
    generator = torch.Generator().manual_seed(11)
    (x_lo, x_hi), (t_lo, t_hi) = HH["x"], t_range or HH["t"]
    x = x_lo + (x_hi - x_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    t = t_lo + (t_hi - t_lo) * torch.rand(n, 1, generator=generator, dtype=torch.float64)
    with torch.no_grad():
        u = model(torch.cat([x, t], dim=1)).double()
    reference = problems.hodgkin_huxley_reference()(x, t).double()
    rest = torch.tensor([HH["rest"], *hh_rest().values()], dtype=torch.float64)
    size = (reference - rest).pow(2).mean(0).sqrt()
    return ((u - reference).pow(2).mean(0).sqrt() / size).tolist()


# ------------------------------------------------------------------ the classical route
def classical_fit(y: np.ndarray, start=START, nx: int = 601) -> dict:
    """``least_squares`` (trust region, forward differences) on the misfit at the sensors."""
    model = Lines(nx)
    path = []

    def misfit(theta):
        r = ((model(*theta) - y) / SIGMA).ravel()
        path.append((float(theta[0]), float(theta[1]), float(r @ r)))
        return r

    fit = least_squares(misfit, start, method="trf", diff_step=1e-3, xtol=1e-8, ftol=1e-10)
    J = fit.jac
    covariance = np.linalg.inv(J.T @ J)  # the residual is in units of the noise
    return dict(
        start=list(start),
        estimate=fit.x.tolist(),
        error_percent=(100 * (fit.x - 1)).tolist(),
        std_percent=(100 * np.sqrt(np.diag(covariance))).tolist(),
        solves=model.solves,
        iterations=int(fit.nfev),
        chi2=float(2 * fit.cost),
        rows=int(y.size),
        status=int(fit.status),
        path=path,
    )


def run_classical():
    out = {}
    for seed in (None, *SEEDS):
        out[tag(seed)] = fit = classical_fit(records(seed))
        print(f"classical {tag(seed):6s} a {fit['estimate'][0]:.4f} b {fit['estimate'][1]:.4f} error % "
              f"{fit['error_percent'][0]:+.2f} {fit['error_percent'][1]:+.2f} solves {fit['solves']} chi2 {fit['chi2']:.1f} / {fit['rows']}", flush=True)  # fmt: skip
    # the other three corners of the 30 % box, on seed 0: does the start matter?
    for start in ((1.3, 0.7), (0.7, 0.7), (1.3, 1.3)):
        out[f"seed0_start_{start[0]}_{start[1]}"] = fit = classical_fit(records(0), start)
        print(f"classical seed0 from {start}: a {fit['estimate'][0]:.4f} b {fit['estimate'][1]:.4f} solves {fit['solves']} chi2 {fit['chi2']:.1f}", flush=True)  # fmt: skip
    (OUT / "classical.json").write_text(json.dumps(out))


def sensitivity(a: float = 1.0, b: float = 1.0, nx: int = 1201, step: float = 1e-3, model=None) -> np.ndarray:  # fmt: skip
    """``dV / d ln(a, b)`` at the sensors by central differences, ``(273, 2)``, mV."""
    model = model or Lines(nx, rtol=1e-10, atol=1e-12)
    columns = []
    for k in range(2):
        up, down = [a, b], [a, b]
        up[k] *= 1 + step
        down[k] *= 1 - step
        columns.append(((model(*up) - model(*down)) / (2 * step)).ravel())
    return np.stack(columns, axis=1)


def run_identifiability():
    """Singular values of the sensitivity matrix, and the bound they give at 1 mV."""
    S = sensitivity()
    U, s, Vt = np.linalg.svd(S / SIGMA, full_matrices=False)
    covariance = np.linalg.inv(S.T @ S) * SIGMA**2
    std = np.sqrt(np.diag(covariance))
    out = dict(
        singular_values=s.tolist(),
        condition=float(s[0] / s[1]),
        directions=Vt.tolist(),
        bound_std_percent=(100 * std).tolist(),
        correlation=float(covariance[0, 1] / (std[0] * std[1])),
        rms_sensitivity_mV_per_percent=(np.sqrt((S**2).mean(0)) / 100).tolist(),
        per_sensor=[],
    )
    for k, place in enumerate(SENSORS):  # each sensor alone
        part = S.reshape(3, -1, 2)[k]
        sk = np.linalg.svd(part / SIGMA, compute_uv=False)
        std_k = np.sqrt(np.diag(np.linalg.inv(part.T @ part))) * SIGMA
        out["per_sensor"].append(dict(x=place, singular_values=sk.tolist(), bound_std_percent=(100 * std_k).tolist()))  # fmt: skip
    print(json.dumps(out, indent=1))
    # the scatter of the estimate over 20 more noise seeds, started at the truth
    estimates = []
    for seed in range(100, 120):
        estimates.append(classical_fit(records(seed), (1.0, 1.0))["estimate"])
    e = np.array(estimates)
    out["scatter_20_seeds"] = dict(mean=e.mean(0).tolist(), std_percent=(100 * e.std(0, ddof=1)).tolist(), worst_percent=(100 * np.abs(e - 1).max(0)).tolist())  # fmt: skip
    print("20 seeds:", out["scatter_20_seeds"])
    (OUT / "identifiability.json").write_text(json.dumps(out))


def run_landscape(n: int = 17):
    """The misfit without noise on a grid of ``(a, b)``: where a descent from 30 % off can go."""
    y = records(None)
    model = Lines(301, rtol=1e-6, atol=1e-8)
    grid = np.linspace(0.6, 1.4, n)
    chi2 = np.array([[float((((model(a, b) - y) / SIGMA) ** 2).sum()) for b in grid] for a in grid])
    (OUT / "landscape.json").write_text(json.dumps(dict(a=grid.tolist(), b=grid.tolist(), chi2=chi2.tolist())))  # fmt: skip
    print("rms misfit, mV (rows a = gNa factor, columns b = gK factor)")
    print("       " + " ".join(f"{b:5.2f}" for b in grid))
    for a, row in zip(grid, chi2, strict=True):
        print(f"{a:5.2f}  " + " ".join(f"{np.sqrt(v / y.size):5.1f}" for v in row))


if __name__ == "__main__":
    start = time.perf_counter()
    {"classical": run_classical, "identifiability": run_identifiability, "landscape": run_landscape}[sys.argv[1]]()  # fmt: skip
    print(f"{time.perf_counter() - start:.0f} s (machine shared)")
