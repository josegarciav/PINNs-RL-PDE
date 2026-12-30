#!/usr/bin/env bash
# Roadmap T4: run folders written by a released version, for tests/unit_tests/test_compatibility.py.
#
# Usage: scripts/make_release_fixture.sh TAG      (e.g. v0.9.0; python 3.12)
#
# Builds pinnrl from a clean archive of TAG, installs the wheel into a fresh venv outside
# the repo and, from an empty folder, trains tiny runs with that release's own pinnrl-train:
#   forward  heat, a feed-forward network                       (every release)
#   inverse  heat, alpha identified from synthetic measurements  (every release)
#   equation the Fisher-KPP specification of the docs, --pde-file (from v0.5.0)
#   twin     the evaporator's network form, its inputs and an unknown fouling R_f(t),
#            --pde-file --normalize (from v0.6.0)
# Each run folder is kept without its plots and logs, under tests/fixtures/runs/TAG/<name>/,
# with expected.json: what that release's load_run gives from the folder (the network at
# fixed points, and the identified function of the twin).
set -euo pipefail

TAG="$1"
ROOT="$(git rev-parse --show-toplevel)"
OUT="$ROOT/tests/fixtures/runs/$TAG"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
unset VIRTUAL_ENV

mkdir -p "$WORK/src" "$WORK/run"
git -C "$ROOT" archive "$TAG" | tar -x -C "$WORK/src"
(cd "$WORK/src" && uv build -q --wheel --out-dir "$WORK/dist")
uv venv -q --python 3.12 "$WORK/venv"
BIN="$WORK/venv/bin"
uv pip install -q --python "$BIN/python" "$WORK"/dist/*.whl
cd "$WORK/run"

# The release's own configuration with a 2 x 16 feed-forward network, so a fixture is small.
"$BIN/python" - "$WORK/src/pinnrl/config/config.yaml" small.yaml <<'EOF'
import sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
config["architectures"]["feedforward"]["hidden_dims"] = [16, 16]
config["device"] = "cpu"
yaml.safe_dump(config, open(sys.argv[2], "w"))
EOF
cat > fisher_kpp.yaml <<'EOF'
name: Fisher-KPP
equations: "u_t - D*u_xx - r*u*(1 - u)"
domain:
  x: [-10, 10]
  t: [0, 4]
parameters: {D: 1.0, r: 1.0}
initial_condition: "1/(1 + exp(x))"
boundary_conditions:
  dirichlet: {left: 1.0, right: 0.0}
EOF

small=(--config small.yaml --arch feedforward --epochs 2 --device cpu --collocation-points 64
       --batch-size 64 --boundary-points 16 --initial-points 16)
has() { "$BIN/pinnrl-train" --help | grep -q -- "$1"; }

train() {  # train NAME ARGS...: one run, its folder moved to $WORK/kept/NAME
  local name="$1"; shift
  local before; before=$(ls runs 2>/dev/null || true)
  "$BIN/pinnrl-train" "$@" "${small[@]}" > "$WORK/$name.log" 2>&1 || { tail -20 "$WORK/$name.log"; exit 1; }
  local made; made=$(comm -13 <(echo "$before") <(ls runs))
  mkdir -p "$WORK/kept" && mv "runs/$made" "$WORK/kept/$name"
  echo "ok    $name"
}

train forward --pde heat
train inverse --pde heat --mode inverse --identify alpha --initial-guess alpha=0.5 --obs-points 50
if has --pde-file; then
  train equation --pde-file fisher_kpp.yaml
fi
if has --normalize; then
  "$BIN/python" - <<'EOF'
import yaml
from pinnrl.process import FallingFilmEvaporator
unit = FallingFilmEvaporator()
twin = unit.custom_pde(t_max=60.0, unknown_fouling={"bounds": [0.0, 5e-4], "positive": False})
yaml.safe_dump(twin.to_dict(), open("twin.yaml", "w"))
EOF
  train twin --pde-file twin.yaml --normalize
fi

# What this release's load_run gives from each folder.
"$BIN/python" - "$WORK/kept" "$TAG" <<'EOF'
import importlib.metadata, json, sys, warnings
from pathlib import Path
import torch
from pinnrl.training.train import load_run

warnings.simplefilter("ignore")
kept, tag = Path(sys.argv[1]), sys.argv[2]
for run in sorted(kept.iterdir()):
    pde, model, _ = load_run(run)
    lo = torch.tensor([float(a) for a, _ in pde.domain] + [float(pde.time_domain[0])])
    hi = torch.tensor([float(b) for _, b in pde.domain] + [float(pde.time_domain[1])])
    k = torch.arange(16, dtype=torch.float32)
    unit = torch.stack([0.05 + 0.9 * ((k * 0.618 * (j + 1)) % 1.0) for j in range(lo.numel())], dim=1)
    points = lo + (hi - lo) * unit  # 16 fixed points spread over the domain
    with torch.no_grad():
        values = model(points.to(next(model.parameters()).dtype))
    expected = {
        "version": importlib.metadata.version("pinnrl"),
        "tag": tag,
        "points": points.tolist(),
        "values": values.double().tolist(),
    }
    if getattr(pde, "unknown_functions", None):
        name = next(iter(pde.unknown_functions))
        x, t = points[:, :-1], points[:, -1:]
        try:
            with torch.no_grad():
                expected["unknown"] = {name: pde.evaluate_unknown(name, x, t).double().tolist()}
        except Exception as problem:  # an early form of the API: the test then checks less
            print(f"      no unknown values for {run.name}: {problem}")
    (run / "expected.json").write_text(json.dumps(expected, indent=1))
    print(f"ok    expected values of {run.name}")
EOF

rm -rf "$OUT" && mkdir -p "$OUT"
for run in "$WORK"/kept/*; do
  name=$(basename "$run")
  mkdir -p "$OUT/$name"
  for file in config.yaml metadata.json history.json final_model.pt live_snapshot.npz unknown_functions.pt expected.json; do
    [[ -f "$run/$file" ]] && cp "$run/$file" "$OUT/$name/"
  done
done
du -sh "$OUT"
