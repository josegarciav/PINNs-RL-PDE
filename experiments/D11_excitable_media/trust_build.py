"""D11, trust check: train the test networks once and cache them.

usage:
    python trust_build.py catalog SEED [KEY ...]     the 29 catalog problems with an exact solution
    python trust_build.py nagumo SEED                one network, lm@built_in (as run.py)
    python trust_build.py march PROBLEM SEED         windows 0 and 1 (as march.py)
    python trust_build.py adam SEED                  heat by Adam in float32

Each network is written to ``results/trust/nets/TAG.pt``: the state dict and what
``load(tag)`` needs to build the problem and the network again. A tag that exists is skipped.

- catalog: 3 x 32, ``lm``, 2,000 + 500 + 500 points, snapshots at 15 and 50 steps.
- nagumo: snapshots at 100, 200 and 400 steps.
- march: window 0 at 40, 80 and 150 steps; window 1, started from window 0 at 150 steps,
  at 40, 80 and 150 steps. Window 0 at 40 steps is the first window of ``march.py`` at 40.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import problems  # noqa: E402
from march import Spline, at_time  # noqa: E402

from pinnrl.pdes.catalog import CATALOG, from_catalog  # noqa: E402

warnings.simplefilter("ignore")
torch.set_num_threads(1)

NETS = HERE / "results" / "trust" / "nets"
SMALL = {"hidden_dims": [32, 32, 32], "layer_norm": False}
POINTS = dict(batch_size=2000, num_collocation_points=2000, num_boundary_points=500, num_initial_points=500)  # fmt: skip
CATALOG_OPTIONS = dict(model=SMALL, optimizer="lm", **POINTS)
D11_OPTIONS = dict(model=SMALL, normalize=True, conditions="built_in", optimizer="lm", early_stopping={"enabled": False}, **POINTS)  # fmt: skip
ADAM_OPTIONS = dict(model=SMALL, optimizer="adam", **POINTS)
KEYS = [key for key, spec in CATALOG.items() if "exact_solution" in spec]
WINDOWS = {"fitzhugh_nagumo": 15, "hodgkin_huxley": 9, "nagumo": 10}


# ------------------------------------------------------------------ the truth of a window
class WindowTruth:
    """The solution of a window's own problem: method of lines from the window's start.

    A window after the first starts from the spline the window before handed over, so its
    exact solution is not the reference of the whole problem. Cubic in ``x`` and ``t``.
    """

    def __init__(self, name: str, t: tuple[float, float], initial, nx: int, nt: int = 201):
        p = {"fitzhugh_nagumo": problems.FHN, "hodgkin_huxley": problems.HH}[name]
        x = np.linspace(*p["x"], nx)
        times = np.linspace(t[0], t[1], nt)
        if initial is None:
            if name == "fitzhugh_nagumo":
                start = np.stack([np.exp(-((x / p["width"]) ** 2)), np.zeros(nx)])
            else:
                rest = problems.hh_rest()
                V0 = p["rest"] + p["kick"] * np.exp(-((x / p["width"]) ** 2))
                start = np.stack([V0] + [np.full(nx, rest[g]) for g in "mhn"])
        else:
            start = initial(torch.as_tensor(x, dtype=torch.float64)[:, None]).detach().numpy().T
        if name == "fitzhugh_nagumo":

            def reaction(y):
                v, w = y
                return np.stack([v * (v - p["a"]) * (1 - v) - w, p["eps"] * (v - p["gamma"] * w)])

            diffusion = (1.0, 0.0)
        else:

            def reaction(y):
                V, m, h, n = y
                r = problems._rates(V)
                ionic = p["gNa"] * m**3 * h * (V - p["ENa"]) + p["gK"] * n**4 * (V - p["EK"]) + p["gL"] * (V - p["EL"])  # fmt: skip
                return np.stack([-ionic / p["C"], r["am"] * (1 - m) - r["bm"] * m, r["ah"] * (1 - h) - r["bh"] * h, r["an"] * (1 - n) - r["bn"] * n])  # fmt: skip

            diffusion = (p["D"], 0.0, 0.0, 0.0)
        u = problems._lines(reaction, diffusion, x, times, start)
        self.splines = [RectBivariateSpline(x, times, field, kx=3, ky=3) for field in u]

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xs, ts = x.detach().numpy().ravel(), t.detach().numpy().ravel()
        return torch.as_tensor(np.stack([s.ev(xs, ts) for s in self.splines], axis=1), dtype=torch.float64)  # fmt: skip


TRUTH_NX = {"fitzhugh_nagumo": 12001, "hodgkin_huxley": 2401}


# ------------------------------------------------------------------ cache
def _spline_record(spline: Spline | None):
    return None if spline is None else dict(lo=spline.lo, h=spline.h, last=spline.last, c=spline.c)


def _spline(record) -> Spline | None:
    if record is None:
        return None
    spline = Spline.__new__(Spline)
    spline.lo, spline.h, spline.last, spline.c = record["lo"], record["h"], record["last"], record["c"]  # fmt: skip
    return spline


def save(tag: str, model, **record) -> None:
    NETS.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch.save(dict(tag=tag, state=state, **record), NETS / f"{tag}.pt")


def load(tag: str):
    """``(pde, model, truth, record)``: ``truth(x, t)`` is the exact solution of the problem."""
    record = torch.load(NETS / f"{tag}.pt", weights_only=False)
    kind = record["kind"]
    torch.manual_seed(0)
    if kind in ("catalog", "adam"):
        pde = from_catalog(record["key"])
        options = CATALOG_OPTIONS if kind == "catalog" else ADAM_OPTIONS
        truth = pde.exact_solution
    elif kind == "nagumo":
        pde = problems.nagumo()
        options, truth = D11_OPTIONS, pde.exact_solution
    else:
        initial = _spline(record["initial"])
        pde = problems.PROBLEMS[record["key"]](t=tuple(record["t"]), initial=initial)
        options = D11_OPTIONS
        truth = WindowTruth(record["key"], tuple(record["t"]), initial, TRUTH_NX[record["key"]])
    trainer = pde.build_trainer("feedforward", **options)
    trainer.model.load_state_dict(record["state"])
    trainer.model.native_values = False
    return pde, trainer.model, truth, record


def tags() -> list[str]:
    return sorted(p.stem for p in NETS.glob("*.pt"))


# ------------------------------------------------------------------ training
def _staged(trainer, stages, done=0):
    """Train to each stage in turn (multiples of the 5 steps a batch is kept), yielding it."""
    for stage in stages:
        if stage > done:
            trainer.train_steps(num_steps=stage - done, resample_every=5)
            done = stage
        yield stage


def catalog(seed: int, keys: list[str]) -> None:
    for key in keys:
        if (NETS / f"cat_{key}_s{seed}_50.pt").exists():
            continue
        start = time.perf_counter()
        torch.manual_seed(seed)
        pde = from_catalog(key)
        trainer = pde.build_trainer("feedforward", **CATALOG_OPTIONS)
        for stage in _staged(trainer, (15, 50)):
            error = float(pde.validate(trainer.model)["l2_error"])
            save(f"cat_{key}_s{seed}_{stage}", trainer.model, kind="catalog", key=key, seed=seed, steps=stage, l2=error)  # fmt: skip
            print(f"catalog {key} seed {seed} step {stage} error {error:.2e} {time.perf_counter() - start:.0f}s", flush=True)  # fmt: skip


def adam(seed: int) -> None:
    torch.manual_seed(seed)
    pde = from_catalog("heat")
    trainer = pde.build_trainer("feedforward", **ADAM_OPTIONS)
    done = 0
    for stage in (1000, 4000):
        trainer.train_steps(num_steps=stage - done)
        done = stage
        error = float(pde.validate(trainer.model)["l2_error"])
        save(f"adam_heat_s{seed}_{stage}", trainer.model, kind="adam", key="heat", seed=seed, steps=stage, l2=error)  # fmt: skip
        print(f"adam heat seed {seed} step {stage} error {error:.2e}", flush=True)


def nagumo(seed: int) -> None:
    torch.manual_seed(seed)
    pde = problems.nagumo()
    trainer = pde.build_trainer("feedforward", **D11_OPTIONS)
    start = time.perf_counter()
    for stage in _staged(trainer, (100, 200, 400)):
        error = float(pde.validate(trainer.model)["l2_error"])
        save(f"nagumo_s{seed}_{stage}", trainer.model, kind="nagumo", key="nagumo", seed=seed, steps=stage, l2=error)  # fmt: skip
        print(f"nagumo seed {seed} step {stage} error {error:.2e} {time.perf_counter() - start:.0f}s", flush=True)  # fmt: skip


def march(name: str, seed: int, stages=(40, 80, 150)) -> None:
    t_lo, t_hi = problems.PROBLEMS[name]().time_domain
    edges = torch.linspace(t_lo, t_hi, WINDOWS[name] + 1).tolist()
    torch.manual_seed(seed)
    initial, start = None, time.perf_counter()
    for k in (0, 1):
        t = (edges[k], edges[k + 1])
        pde = problems.PROBLEMS[name](t=t, initial=initial)
        trainer = pde.build_trainer("feedforward", **D11_OPTIONS)
        for stage in _staged(trainer, stages):
            save(f"march_{name}_w{k}_s{seed}_{stage}", trainer.model, kind="march", key=name, seed=seed, steps=stage, window=k, t=t, initial=_spline_record(initial))  # fmt: skip
            print(f"march {name} window {k} seed {seed} step {stage} {time.perf_counter() - start:.0f}s", flush=True)  # fmt: skip
        initial = Spline(at_time(trainer.model, edges[k + 1]), *pde.domain[0])


def main():
    what = sys.argv[1]
    if what == "catalog":
        catalog(int(sys.argv[2]), sys.argv[3:] or KEYS)
    elif what == "adam":
        adam(int(sys.argv[2]))
    elif what == "nagumo":
        nagumo(int(sys.argv[2]))
    elif what == "march":
        march(sys.argv[2], int(sys.argv[3]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
